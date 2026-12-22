//! Computes one stack from the files to the finished TIFF.

use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;

use rayon::prelude::*;

use crate::align::{Outline, align};
use crate::config::Config;
use crate::denoise::denoise;
use crate::engine::{Engine, Fusion};
use crate::filter::gaussian;
use crate::image::{CHANNELS, Image, MAX_VALUE};
use crate::input::{Frame, read_frame};
use crate::layers::LayerFile;
use crate::metadata::Metadata;
use crate::output::write_tiff16;
use crate::plan::StackJob;
use crate::timing::Times;
use crate::transform::Transform;
use crate::{Error, Result};

#[derive(Debug, Default)]
pub struct Report {
    /// Frames in the result, including the reference.
    pub used: usize,
    /// Frames that could not be read or aligned, with the reason.
    pub skipped: Vec<(PathBuf, String)>,
    /// Why the CPU computed the stack although a graphics card was chosen.
    pub gpu_refused: Option<String>,
    /// Frames in the file with layers, if one was written, and how many there should be.
    pub layers: Option<(usize, usize)>,
    /// Seconds for every step. Reading runs beside the other steps, so the sum exceeds the
    /// total time.
    pub times: Vec<(&'static str, f64)>,
}

/// Name of the file with layers next to the result.
fn layer_path(output: &Path) -> PathBuf {
    let mut name = output.file_stem().unwrap_or_default().to_owned();
    name.push("-layers.tif");
    output.with_file_name(name)
}

const FUSE: &str = "Verschmelzen";

/// Called after every frame.
#[derive(Debug)]
pub struct Progress<'a> {
    pub done: usize,
    pub total: usize,
    pub file: &'a PathBuf,
    pub notes: Vec<String>,
}

/// If the graphics card fails, the CPU computes the stack from the start.
pub fn run(
    job: &StackJob,
    config: &Config,
    engine: &Engine,
    progress: &mut dyn FnMut(Progress),
) -> Result<Report> {
    match run_on(job, config, engine, progress) {
        Err(Error::Gpu(reason)) => {
            let mut report = run_on(job, config, &Engine::Cpu, progress)?;
            report.gpu_refused = Some(reason);
            Ok(report)
        }
        result => result,
    }
}

fn run_on(
    job: &StackJob,
    config: &Config,
    engine: &Engine,
    progress: &mut dyn FnMut(Progress),
) -> Result<Report> {
    if let Some(directory) = job.output.parent() {
        std::fs::create_dir_all(directory).map_err(|e| Error::io(directory, e))?;
    }
    // From the reference outwards, so that every frame has an aligned neighbour.
    let order: Vec<usize> = (job.reference..job.frames.len())
        .chain((0..job.reference).rev())
        .collect();

    let two_passes = Fusion::needs_measuring(config);
    let total = order.len() * if two_passes { 2 } else { 1 };
    let mut stack: Option<Stack> = None;
    let mut report = Report::default();
    let times = Times::default();
    let mut done = 0;
    let mut advance = |file, notes| {
        done += 1;
        progress(Progress {
            done,
            total,
            file,
            notes,
        });
    };
    // Frames in the result and how they map to the reference.
    let mut placed: Vec<(usize, Option<Transform>)> = Vec::new();

    read_ahead(job, &order, config, &times, |index, frame| {
        let file = &job.frames[index];
        let mut notes = Vec::new();
        match (&mut stack, frame) {
            // The next readable frame takes the place of a damaged reference.
            (None, Err(error)) => report.skipped.push((file.clone(), error.to_string())),
            (None, Ok(frame)) => {
                if index != job.reference {
                    notes.push("ersetzt die unlesbare Referenz".into());
                }
                let layers = match config.layers.enabled {
                    true => Some(LayerFile::create(layer_path(&job.output))?),
                    false => None,
                };
                let mut new = times.measure(FUSE, || {
                    Stack::new(engine, index, &frame, order.len(), config, layers)
                })?;
                if !two_passes {
                    new.add(job, index, frame.image, None, config, &times)?;
                }
                stack = Some(new);
                placed.push((index, None));
            }
            (Some(stack), Ok(frame)) => {
                stack.check_size(file, &frame.image)?;
                match stack.locate(index, &frame.image, config, &times) {
                    Ok((transform, warnings)) => {
                        notes = warnings;
                        placed.push((index, transform));
                        let transform = transform.as_ref();
                        if two_passes {
                            times.measure(FUSE, || {
                                stack.fusion.measure(frame.image, transform, false);
                            });
                        } else {
                            stack.add(job, index, frame.image, transform, config, &times)?;
                        }
                    }
                    Err(reason) if config.align.abort_abnormal => {
                        return Err(Error::Stack(format!("{}: {reason}", file.display())));
                    }
                    Err(reason) => report.skipped.push((file.clone(), reason)),
                }
            }
            (Some(_), Err(error)) => report.skipped.push((file.clone(), error.to_string())),
        }
        advance(file, notes);
        Ok(())
    })?;
    let Some(mut stack) = stack else {
        let reason = report.skipped.swap_remove(0).1;
        return Err(Error::Stack(format!("kein Bild ist lesbar: {reason}")));
    };

    if two_passes {
        let mut transforms = placed.iter();
        let order: Vec<usize> = placed.iter().map(|(index, _)| *index).collect();
        read_ahead(job, &order, config, &times, |index, frame| {
            let (_, transform) = transforms.next().expect("one entry for every frame");
            // The weights already contain this frame, so it cannot be left out any more.
            let image = frame?.image;
            stack.check_size(&job.frames[index], &image)?;
            stack.add(job, index, image, transform.as_ref(), config, &times)?;
            advance(&job.frames[index], Vec::new());
            Ok(())
        })?;
    }

    report.used = placed.len();
    let mut image = times.measure(FUSE, || stack.fusion.finish())?;
    if config.stack.denoise_amount > 0.0 {
        image = times.measure("Entrauschen", || {
            denoise(&image, config.stack.denoise_amount)
        });
    }
    times.measure("Schärfen", || sharpen(&mut image, config));
    if let Some(layers) = stack.layers {
        let count = times.measure("Ebenen schreiben", || {
            layers.finish(&image, &stack.metadata)
        })?;
        report.layers = Some(count);
    }
    // Last, because a later run takes the stack for finished if this file exists.
    times.measure("TIFF schreiben", || {
        write_tiff16(&job.output, &image, &stack.metadata)
    })?;
    report.times = times.steps();
    Ok(report)
}

/// Calls `work` for the frames in the given order. Meanwhile several threads read the next
/// frames, because much of the work on raw files uses only one core. Each thread holds at most
/// one finished frame, which limits the memory.
fn read_ahead(
    job: &StackJob,
    order: &[usize],
    config: &Config,
    times: &Times,
    mut work: impl FnMut(usize, Result<Frame>) -> Result<()>,
) -> Result<()> {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let readers = (cores / 4).clamp(2, MOST_READERS).min(order.len()).max(1);
    std::thread::scope(|scope| {
        // Dropped before the scope waits for the readers, also in case of an error.
        let receivers: Vec<_> = (0..readers)
            .map(|reader| {
                let (sender, receiver) = sync_channel(0);
                scope.spawn(move || {
                    for &index in order.iter().skip(reader).step_by(readers) {
                        let frame = read_frame(&job.frames[index], &config.raw, times);
                        if sender.send(frame).is_err() {
                            return;
                        }
                    }
                });
                receiver
            })
            .collect();
        for (position, &index) in order.iter().enumerate() {
            let frame = times
                .measure("Auf Bilder warten", || receivers[position % readers].recv())
                .map_err(|_| Error::Stack("unerwarteter Fehler beim Lesen".into()))?;
            work(index, frame)?;
        }
        Ok(())
    })
}

/// While it is developed, a frame of 20 megapixels needs about one gigabyte.
const MOST_READERS: usize = 4;

struct Stack<'a> {
    width: usize,
    height: usize,
    reference_index: usize,
    reference: Outline,
    /// The last aligned frame of the current direction: its position, its outline and how it
    /// maps to the reference.
    neighbour: Option<(usize, Outline, Transform)>,
    fusion: Fusion<'a>,
    metadata: Metadata,
    layers: Option<LayerFile>,
}

impl<'a> Stack<'a> {
    fn new(
        engine: &'a Engine,
        index: usize,
        frame: &Frame,
        frames: usize,
        config: &Config,
        layers: Option<LayerFile>,
    ) -> Result<Self> {
        let image = &frame.image;
        let (width, height) = (image.width(), image.height());
        if let Engine::Gpu(gpu) = engine
            && let Some(reason) = gpu.refuses(width, height, frames, config)
        {
            return Err(Error::Gpu(format!("{}: {reason}", gpu.name())));
        }
        let mut stack = Self {
            width,
            height,
            reference_index: index,
            reference: Outline::new(image),
            neighbour: None,
            fusion: Fusion::new(engine, image, frames, config)?,
            metadata: frame.metadata.clone(),
            layers,
        };
        if Fusion::needs_measuring(config) {
            stack.fusion.measure(image.clone(), None, true);
        }
        Ok(stack)
    }

    /// Fuses a frame and stores it as a layer. The reference keeps its brightness.
    fn add(
        &mut self,
        job: &StackJob,
        index: usize,
        mut image: Image,
        transform: Option<&Transform>,
        config: &Config,
        times: &Times,
    ) -> Result<()> {
        let is_reference = index == self.reference_index;
        let Some(layers) = &mut self.layers else {
            return times.measure(FUSE, || match is_reference {
                true => self.fusion.add_reference(index as u32, image),
                false => self.fusion.add(index as u32, image, transform),
            });
        };
        if !is_reference {
            image = times.measure(FUSE, || self.fusion.prepare(image, transform));
        }
        if index.is_multiple_of(config.layers.every as usize) {
            let name = job.frames[index].file_stem().unwrap_or_default();
            times.measure("Ebenen packen", || {
                layers.add(
                    index,
                    &name.to_string_lossy(),
                    &image,
                    self.metadata.orientation,
                )
            })?;
        }
        times.measure(FUSE, || self.fusion.add_reference(index as u32, image))
    }

    fn check_size(&self, file: &Path, image: &Image) -> Result<()> {
        let (w, h) = (image.width(), image.height());
        if (w, h) == (self.width, self.height) {
            return Ok(());
        }
        Err(Error::Stack(format!(
            "{}: Bildgröße {w} x {h} statt {} x {}",
            file.display(),
            self.width,
            self.height
        )))
    }

    /// How the frame maps to the reference, with warnings. None if alignment is off.
    fn locate(
        &mut self,
        index: usize,
        image: &Image,
        config: &Config,
        times: &Times,
    ) -> std::result::Result<(Option<Transform>, Vec<String>), String> {
        if !config.align.enabled {
            return Ok((None, Vec::new()));
        }
        let mut outline = Outline::new(image);
        // A neighbour on the other side of the reference belongs to the first direction.
        let same_side =
            |other: &usize| (*other > self.reference_index) == (index > self.reference_index);
        let previous = self
            .neighbour
            .as_mut()
            .filter(|(other, ..)| config.input.step_process && same_side(other));
        let (target, onwards) = match previous {
            Some((_, outline, transform)) => (outline, *transform),
            None => (&mut self.reference, Transform::IDENTITY),
        };
        let found = align(&mut outline, target, &config.align, times)?;
        let transform = found.transform.then(&onwards);
        self.neighbour = Some((index, outline, transform));
        Ok((Some(transform), found.warnings))
    }
}

/// Unsharp mask. The threshold uses the 8-bit scale as in shinestacker.
fn sharpen(image: &mut Image, config: &Config) {
    let amount = config.stack.sharpen_amount_percent as f32 / 100.0;
    if amount == 0.0 {
        return;
    }
    let threshold = config.stack.sharpen_threshold as f32 * 257.0;
    let (w, h) = (image.width(), image.height());
    let blurred = gaussian::<CHANNELS, _>(image.data(), w, h, config.stack.sharpen_radius);
    image
        .data_mut()
        .par_iter_mut()
        .zip(blurred)
        .with_min_len(4096)
        .for_each(|(value, blurred)| {
            let detail = *value - blurred;
            if detail.abs() >= threshold {
                *value = (*value + amount * detail).clamp(0.0, MAX_VALUE);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{FloatType, Stacker};
    use crate::metrics::{psnr, ssim};
    use crate::output::write_png16;
    use crate::synth::{SynthConfig, SynthStack, generate};

    fn write_stack(directory: &Path, stack: &SynthStack) -> StackJob {
        let frames: Vec<PathBuf> = (0..stack.frames.len())
            .map(|i| directory.join(format!("{i}.png")))
            .collect();
        for (path, frame) in frames.iter().zip(&stack.frames) {
            write_png16(path, frame).unwrap();
        }
        StackJob {
            name: "stapel".into(),
            directory: directory.into(),
            reference: frames.len() / 2,
            frames,
            output: directory.join("stapel.tif"),
        }
    }

    fn read_tiff(path: &Path) -> Image {
        let file = std::fs::File::open(path).unwrap();
        let mut decoder = tiff::decoder::Decoder::new(std::io::BufReader::new(file)).unwrap();
        let (w, h) = decoder.dimensions().unwrap();
        let tiff::decoder::DecodingResult::U16(data) = decoder.read_image().unwrap() else {
            panic!("not 16 bit")
        };
        let data = data.into_iter().map(f32::from).collect();
        Image::from_data(w as usize, h as usize, data)
    }

    #[test]
    fn a_moving_stack_becomes_one_sharp_image() {
        let stack = generate(&SynthConfig::default());
        let directory = tempfile::tempdir().unwrap();
        let mut job = write_stack(directory.path(), &stack);
        let single = stack
            .frames
            .iter()
            .map(|frame| psnr(frame, &stack.sharp, 16))
            .fold(0.0, f64::max);

        let mut steps = 0;
        let report = run(&job, &Config::default(), &Engine::Cpu, &mut |_| steps += 1).unwrap();
        assert_eq!((report.used, steps), (9, 9));
        let result = read_tiff(&job.output);
        let quality = psnr(&result, &stack.sharp, 16);
        let similarity = ssim(&result, &stack.sharp, 16);
        println!("{quality:.2} dB, SSIM {similarity:.4}, bestes Einzelbild {single:.2} dB");
        assert!(quality > single + 6.0 && similarity > 0.97);

        // Without alignment the same frames give a clearly worse result.
        let mut config = Config::default();
        config.align.enabled = false;
        job.output = directory.path().join("ohne.tif");
        run(&job, &config, &Engine::Cpu, &mut |_| ()).unwrap();
        let without = psnr(&read_tiff(&job.output), &stack.sharp, 16);
        println!("ohne Ausrichtung {without:.2} dB");
        assert!(quality > without + 6.0);
    }

    #[test]
    fn unusable_frames_are_skipped_and_reported() {
        let mut stack = generate(&SynthConfig {
            width: 320,
            height: 240,
            ..Default::default()
        });
        stack.frames[6] = Image::from_data(320, 240, vec![5000.0; 320 * 240 * 3]);
        let directory = tempfile::tempdir().unwrap();
        let job = write_stack(directory.path(), &stack);
        std::fs::write(&job.frames[1], b"kein Bild").unwrap();
        let report = run(&job, &Config::default(), &Engine::Cpu, &mut |_| ()).unwrap();
        assert_eq!(report.used, 7);
        let mut skipped: Vec<_> = report.skipped.iter().map(|(path, _)| path).collect();
        skipped.sort();
        assert_eq!(skipped, [&job.frames[1], &job.frames[6]]);
        let quality = psnr(&read_tiff(&job.output), &stack.sharp, 16);
        let reference = psnr(&stack.frames[4], &stack.sharp, 16);
        assert!(quality > reference + 3.0, "{quality} {reference}");

        // A damaged reference is replaced by its neighbour, also with two passes.
        std::fs::write(&job.frames[job.reference], b"kein Bild").unwrap();
        let mut config = Config::default();
        for stacker in [Stacker::Pyramid, Stacker::DepthMap] {
            config.stack.stacker = stacker;
            let report = run(&job, &config, &Engine::Cpu, &mut |_| ()).unwrap();
            assert_eq!((report.used, report.skipped.len()), (6, 3));
        }

        let mut strict = Config::default();
        strict.align.abort_abnormal = true;
        assert!(run(&job, &strict, &Engine::Cpu, &mut |_| ()).is_err());
    }

    #[test]
    fn the_cpu_takes_over_if_the_card_cannot() {
        let adapters = crate::gpu::select::adapters(&Default::default(), true);
        let Some(adapter) = adapters.first() else {
            return;
        };
        let engine = Engine::Gpu(Box::new(crate::gpu::Gpu::open(adapter).unwrap()));
        let stack = generate(&SynthConfig {
            width: 320,
            height: 240,
            frames: 3,
            ..Default::default()
        });
        let directory = tempfile::tempdir().unwrap();
        let job = write_stack(directory.path(), &stack);
        let mut config = Config::default();
        let report = run(&job, &config, &engine, &mut |_| ()).unwrap();
        assert_eq!((report.used, report.gpu_refused), (3, None));
        config.gpu.memory_limit = Some(0.001);
        let report = run(&job, &config, &engine, &mut |_| ()).unwrap();
        assert_eq!(report.used, 3);
        assert!(report.gpu_refused.unwrap().contains("memory_limit"));
    }

    #[test]
    fn different_sizes_are_an_error() {
        let small = SynthConfig {
            width: 64,
            height: 48,
            frames: 3,
            ..Default::default()
        };
        let mut stack = generate(&small);
        stack.frames[0] = Image::new(48, 64);
        let directory = tempfile::tempdir().unwrap();
        let mut config = Config::default();
        config.align.enabled = false;
        let error = run(
            &write_stack(directory.path(), &stack),
            &config,
            &Engine::Cpu,
            &mut |_| (),
        )
        .unwrap_err();
        assert!(error.to_string().contains("48 x 64"), "{error}");
        assert!(!directory.path().join("stapel.tif").exists());
    }

    #[test]
    fn the_remaining_options_work_together() {
        let stack = generate(&SynthConfig {
            width: 480,
            height: 320,
            ..Default::default()
        });
        let directory = tempfile::tempdir().unwrap();
        let mut job = write_stack(directory.path(), &stack);
        // A frame that is left out must not confuse the second pass.
        std::fs::write(&job.frames[1], b"kein Bild").unwrap();
        let single = psnr(&stack.frames[4], &stack.sharp, 16);
        let mut check = |name: &str, change: &dyn Fn(&mut Config)| {
            let mut config = Config::default();
            change(&mut config);
            job.output = directory.path().join(format!("{name}.tif"));
            let mut steps = Vec::new();
            let report = run(&job, &config, &Engine::Cpu, &mut |p| {
                steps.push((p.done, p.total));
            })
            .unwrap();
            assert_eq!((report.used, report.skipped.len()), (8, 1));
            let quality = psnr(&read_tiff(&job.output), &stack.sharp, 16);
            println!("{name}: {quality:.2} dB, Referenzbild {single:.2} dB");
            assert!(quality > single + 3.0, "{name}: {quality} {single}");
            steps.len()
        };
        let steps = check("Tiefenkarte", &|c| {
            c.stack.stacker = Stacker::DepthMap;
            c.layers.enabled = true;
            c.stack.depth_map.energy_gauss_sigma = 2.0;
        });
        assert_eq!(steps, 9 + 8);
        assert!(directory.path().join("Tiefenkarte-layers.tif").exists());
        let steps = check("float-64 mit Entrauschen", &|c| {
            c.stack.pyramid.float_type = FloatType::Float64;
            c.stack.denoise_amount = 1.0;
        });
        assert_eq!(steps, 9);
    }
}
