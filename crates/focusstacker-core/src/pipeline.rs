//! Computes one stack from the files to the finished TIFF.

use std::path::PathBuf;
use std::sync::mpsc::sync_channel;

use rayon::prelude::*;

use crate::align::{Outline, align};
use crate::config::{Config, FloatType, Stacker};
use crate::engine::{Engine, Fusion};
use crate::filter::gaussian;
use crate::image::{CHANNELS, Image, MAX_VALUE};
use crate::input::{Frame, read_frame};
use crate::output::write_tiff16;
use crate::plan::StackJob;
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
}

/// Called after every frame.
#[derive(Debug)]
pub struct Progress<'a> {
    pub done: usize,
    pub total: usize,
    pub file: &'a PathBuf,
    pub notes: Vec<String>,
}

/// Options that the configuration knows but this version cannot carry out yet.
pub fn check_supported(config: &Config) -> Result<()> {
    let mut missing = Vec::new();
    let mut check = |used: bool, name: &str| {
        if used {
            missing.push(format!("{name}: noch nicht eingebaut"));
        }
    };
    check(
        config.align.phase_corr_fallback,
        "align.phase_corr_fallback",
    );
    check(
        config.stack.stacker == Stacker::DepthMap,
        "stack.stacker = \"depth_map\"",
    );
    check(
        config.stack.pyramid.float_type == FloatType::Float64,
        "stack.pyramid.float_type = \"float-64\"",
    );
    check(config.stack.denoise_amount > 0.0, "stack.denoise_amount");
    if missing.is_empty() {
        Ok(())
    } else {
        Err(Error::ConfigInvalid(missing))
    }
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
    check_supported(config)?;
    if let Some(directory) = job.output.parent() {
        std::fs::create_dir_all(directory).map_err(|e| Error::io(directory, e))?;
    }
    // From the reference outwards, so that every frame has an aligned neighbour.
    let order: Vec<usize> = (job.reference..job.frames.len())
        .chain((0..job.reference).rev())
        .collect();

    // Reading ahead by one frame keeps the processor busy without filling the memory.
    let (sender, receiver) = sync_channel(1);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // Moved in, so that the receiver notices the end.
            let sender = sender;
            for &index in &order {
                let frame = read_frame(&job.frames[index], &config.raw);
                if sender.send((index, frame)).is_err() {
                    return;
                }
            }
        });
        // Dropped before the scope waits for the reader, also in case of an error.
        let frames = receiver;
        let mut stack: Option<Stack> = None;
        let mut report = Report::default();
        for (done, (index, frame)) in frames.iter().enumerate() {
            let file = &job.frames[index];
            let mut notes = Vec::new();
            match (&mut stack, frame) {
                (None, frame) => {
                    stack = Some(Stack::new(engine, index, frame?, order.len(), config)?);
                }
                (Some(stack), Ok(frame)) => {
                    let size = (stack.width, stack.height);
                    if (frame.image.width(), frame.image.height()) != size {
                        return Err(Error::Stack(format!(
                            "{}: Bildgröße {} x {} statt {} x {}",
                            file.display(),
                            frame.image.width(),
                            frame.image.height(),
                            size.0,
                            size.1
                        )));
                    }
                    match stack.locate(index, &frame.image, config) {
                        Ok((transform, warnings)) => {
                            notes = warnings;
                            stack
                                .fusion
                                .add(index as u32, frame.image, transform.as_ref())?;
                        }
                        Err(reason) if config.align.abort_abnormal => {
                            return Err(Error::Stack(format!("{}: {reason}", file.display())));
                        }
                        Err(reason) => report.skipped.push((file.clone(), reason)),
                    }
                }
                (Some(_), Err(error)) => report.skipped.push((file.clone(), error.to_string())),
            }
            progress(Progress {
                done: done + 1,
                total: order.len(),
                file,
                notes,
            });
        }
        let stack = stack.expect("a stack has at least one frame");
        report.used = order.len() - report.skipped.len();
        let mut image = stack.fusion.finish()?;
        sharpen(&mut image, config);
        write_tiff16(
            &job.output,
            &image,
            stack.icc_profile.as_deref(),
            stack.orientation,
        )?;
        Ok(report)
    })
}

struct Stack<'a> {
    width: usize,
    height: usize,
    reference_index: usize,
    reference: Outline,
    /// The last aligned frame of the current direction: its position, its outline and how it
    /// maps to the reference.
    neighbour: Option<(usize, Outline, Transform)>,
    fusion: Fusion<'a>,
    icc_profile: Option<Vec<u8>>,
    orientation: u16,
}

impl<'a> Stack<'a> {
    fn new(
        engine: &'a Engine,
        index: usize,
        frame: Frame,
        frames: usize,
        config: &Config,
    ) -> Result<Self> {
        let image = frame.image;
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
            reference: Outline::new(&image),
            neighbour: None,
            fusion: Fusion::new(engine, &image, frames, config)?,
            icc_profile: frame.icc_profile,
            orientation: frame.orientation,
        };
        stack.fusion.add_reference(index as u32, image)?;
        Ok(stack)
    }

    /// How the frame maps to the reference, with warnings. None if alignment is off.
    fn locate(
        &mut self,
        index: usize,
        image: &Image,
        config: &Config,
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
        let found = align(&mut outline, target, &config.align)?;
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
    let blurred = gaussian::<CHANNELS>(image.data(), w, h, config.stack.sharpen_radius);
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
    use std::path::Path;

    use super::*;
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
    fn missing_features_are_named() {
        let mut config = Config::default();
        config.stack.stacker = Stacker::DepthMap;
        config.stack.denoise_amount = 1.0;
        let error = check_supported(&config).unwrap_err().to_string();
        assert!(error.contains("depth_map") && error.contains("denoise"));
    }
}
