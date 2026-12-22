//! The per-frame work on the graphics card: warp, brightness and pyramid fusion.
//!
//! The steps are the same as on the CPU, see `transform`, `balance` and `pyramid`. Only the
//! smallest pyramid level is fused on the CPU, because it is tiny and needs a histogram.

pub mod select;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use wgpu::util::DeviceExt;
use wgpu::{BufferUsages, PollType};

use crate::balance::{Balance, Curve, Small, shrink_factor};
use crate::config::{BalanceChannel, BorderMode, Config, Interpolation};
use crate::filter::gaussian_kernel;
use crate::image::{CHANNELS, Image, MAX_VALUE};
use crate::pyramid::{Base, guided, kernel, level_sizes};
use crate::transform::Transform;
use crate::{Error, Result};

const ENTRY_POINTS: [&str; 11] = [
    "warp",
    "blur_outside",
    "shrink",
    "curves",
    "reduce_color",
    "reduce_gray",
    "add_expanded",
    "energy_rows",
    "rows",
    "columns",
    "keep_best",
];

/// An opened graphics card.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
    /// The first error that no call reported directly, such as a lack of memory.
    failure: Arc<Mutex<Option<String>>>,
    limits: wgpu::Limits,
    name: String,
}

impl Gpu {
    pub fn open(adapter: &wgpu::Adapter) -> Result<Self> {
        let info = adapter.get_info();
        let name = format!("{} ({})", info.name, info.backend);
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: None,
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| Error::Gpu(format!("{name}: {e}")))?;
        let failure = Arc::new(Mutex::new(None));
        let sink = failure.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            sink.lock()
                .unwrap()
                .get_or_insert_with(|| error.to_string());
        }));
        let module = device.create_shader_module(wgpu::include_wgsl!("shaders.wgsl"));
        let pipelines = ENTRY_POINTS
            .into_iter()
            .map(|entry_point| {
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (entry_point, pipeline)
            })
            .collect();
        let gpu = Self {
            device,
            queue,
            pipelines,
            failure,
            limits,
            name,
        };
        gpu.check()?;
        Ok(gpu)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    fn check(&self) -> Result<()> {
        match self.failure.lock().unwrap().take() {
            Some(message) => Err(Error::Gpu(format!("{}: {message}", self.name))),
            None => Ok(()),
        }
    }

    fn wait(&self) -> Result<()> {
        self.device
            .poll(PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("{}: {e}", self.name)))?;
        self.check()
    }

    /// Room for `values` numbers of 32 bits, filled with zeros.
    fn buffer(&self, values: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4 * values as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn buffer_with(&self, values: &[f32]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(values),
                usage: BufferUsages::STORAGE,
            })
    }

    fn read(&self, buffer: &wgpu::Buffer, values: usize) -> Result<Vec<f32>> {
        let size = 4 * values as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        let mapped = Arc::new(Mutex::new(None));
        let sink = mapped.clone();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                *sink.lock().unwrap() = Some(result);
            });
        self.wait()?;
        match mapped.lock().unwrap().take() {
            Some(Ok(())) => {}
            _ => {
                return Err(Error::Gpu(format!("{}: Ergebnis nicht lesbar", self.name)));
            }
        }
        let view = staging
            .slice(..)
            .get_mapped_range()
            .map_err(|e| Error::Gpu(format!("{}: {e}", self.name)))?;
        Ok(bytemuck::cast_slice(&view).to_vec())
    }

    /// Why a stack of this size cannot be computed on this card, if that is known in advance.
    pub fn refuses(
        &self,
        width: usize,
        height: usize,
        frames: usize,
        config: &Config,
    ) -> Option<String> {
        if config.balance.enabled
            && !matches!(
                config.balance.channel,
                BalanceChannel::Lumi | BalanceChannel::Rgb
            )
        {
            return Some("balance.channel: HSV, HLS und LAB rechnen nur auf der CPU".into());
        }
        let sizes = level_sizes(width, height, &config.stack.pyramid);
        let (w, h) = sizes[sizes.len() - 1];
        let largest = 12 * (width * height).max(w * h * frames) as u64;
        let allowed = self
            .limits
            .max_buffer_size
            .min(self.limits.max_storage_buffer_binding_size);
        if largest > allowed {
            return Some(format!(
                "das Bild braucht {} MiB am Stück, erlaubt sind {} MiB",
                largest >> 20,
                allowed >> 20
            ));
        }
        let gib = memory(width, height) as f64 / f64::from(1 << 30);
        match config.gpu.memory_limit {
            Some(limit) if gib > limit => Some(format!(
                "etwa {gib:.1} GiB nötig, gpu.memory_limit erlaubt {limit} GiB"
            )),
            _ => None,
        }
    }
}

/// Estimated graphics memory for a stack in bytes: source, moved image, upload and two
/// intermediate results, and for all levels together the current and the best values.
fn memory(width: usize, height: usize) -> u64 {
    (width * height) as u64 * (3 * 12 + 2 * 4 + (12 + 12 + 4 + 4) * 4 / 3)
}

/// Must have the layout of `Params` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: [u32; 2],
    other: [u32; 2],
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    kernel: [f32; 4],
    m0: [f32; 4],
    m1: [f32; 4],
    m2: [f32; 4],
    v: [f32; 4],
}

fn pair((w, h): (usize, usize)) -> [u32; 2] {
    [w as u32, h as u32]
}

struct Level {
    size: (usize, usize),
    current: wgpu::Buffer,
    /// Score, frame and value of the winner. None at the base.
    winner: Option<[wgpu::Buffer; 3]>,
    support: Option<wgpu::Buffer>,
}

pub struct GpuFusion<'a> {
    gpu: &'a Gpu,
    config: Config,
    levels: Vec<Level>,
    base: Base,
    source: wgpu::Buffer,
    moved: wgpu::Buffer,
    rows: wgpu::Buffer,
    score: wgpu::Buffer,
    pyramid_kernel: wgpu::Buffer,
    halo_kernel: wgpu::Buffer,
    border_kernel: wgpu::Buffer,
    /// The base level and its support for every frame in order of arrival.
    bases: wgpu::Buffer,
    base_supports: wgpu::Buffer,
    arrived: Vec<u32>,
}

/// Bindings of a step after the parameters: number and buffer.
type Bindings<'b> = &'b [(u32, &'b wgpu::Buffer)];

impl<'a> GpuFusion<'a> {
    pub fn new(
        gpu: &'a Gpu,
        width: usize,
        height: usize,
        frames: usize,
        config: &Config,
    ) -> Result<Self> {
        // A failure of the previous stack does not concern this one.
        let _ = gpu.check();
        let pyramid = &config.stack.pyramid;
        let sizes = level_sizes(width, height, pyramid);
        let last = sizes.len() - 1;
        let pixels = width * height;
        let (w, h) = sizes[last];
        let base = Base::new(sizes[last], last, pyramid);
        let halo_sigma = pyramid.halo_smoothing.max(1e-3);
        let border_sigma = config.align.border_blur.max(1e-3);
        let fusion = Self {
            levels: sizes
                .iter()
                .enumerate()
                .map(|(i, &size)| {
                    let n = size.0 * size.1;
                    Level {
                        size,
                        current: gpu.buffer(CHANNELS * n),
                        winner: (i < last)
                            .then(|| [gpu.buffer(n), gpu.buffer(n), gpu.buffer(CHANNELS * n)]),
                        support: pyramid.halo_reduction.then(|| gpu.buffer(n)),
                    }
                })
                .collect(),
            source: gpu.buffer(CHANNELS * pixels),
            moved: gpu.buffer(CHANNELS * pixels),
            rows: gpu.buffer(pixels),
            score: gpu.buffer(pixels),
            pyramid_kernel: gpu.buffer_with(&kernel(pyramid)),
            halo_kernel: gpu.buffer_with(&gaussian_kernel(
                halo_sigma,
                (4.0 * halo_sigma).ceil() as usize,
            )),
            border_kernel: gpu.buffer_with(&gaussian_kernel(border_sigma, 10)),
            bases: gpu.buffer(CHANNELS * w * h * frames),
            base_supports: gpu.buffer(if base.needs_support() {
                w * h * frames
            } else {
                1
            }),
            arrived: Vec::with_capacity(frames),
            base,
            config: config.clone(),
            gpu,
        };
        gpu.check()?;
        Ok(fusion)
    }

    /// Adds a frame after moving it by `transform` and matching its brightness.
    pub fn add(
        &mut self,
        frame: u32,
        image: &Image,
        transform: Option<&Transform>,
        balance: Option<&Balance>,
    ) -> Result<()> {
        // The previous frame must be done, or uploads would pile up in memory.
        self.gpu.wait()?;
        let target = if transform.is_some() {
            &self.source
        } else {
            &self.levels[0].current
        };
        self.gpu
            .queue
            .write_buffer(target, 0, bytemuck::cast_slice(image.data()));
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        if let Some(transform) = transform {
            self.warp(&mut encoder, transform);
        }
        if let Some(balance) = balance {
            let (small, buffer) = self.shrink(&mut encoder);
            self.gpu.queue.submit([encoder.finish()]);
            let data = self.gpu.read(&buffer, CHANNELS * small.0 * small.1)?;
            let curves = balance.curves(&Small {
                data,
                width: small.0,
                height: small.1,
            });
            encoder = self.gpu.device.create_command_encoder(&Default::default());
            self.correct(&mut encoder, &curves);
        }
        self.fuse(&mut encoder, frame);
        self.gpu.queue.submit([encoder.finish()]);
        self.arrived.push(frame);
        self.gpu.check()
    }

    fn step(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        entry_point: &'static str,
        params: Params,
        buffers: Bindings,
    ) {
        let gpu = self.gpu;
        let uniform = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&params),
                usage: BufferUsages::UNIFORM,
            });
        let pipeline = &gpu.pipelines[entry_point];
        let entries: Vec<wgpu::BindGroupEntry> = std::iter::once((0, &uniform))
            .chain(buffers.iter().copied())
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry_point),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(params.size[0].div_ceil(8), params.size[1].div_ceil(8), 1);
    }

    fn warp(&self, encoder: &mut wgpu::CommandEncoder, transform: &Transform) {
        let align = &self.config.align;
        let m = transform.inverse().0;
        let row = |a: f64, b: f64, c: f64| [a as f32, b as f32, c as f32, 0.0];
        let params = Params {
            size: pair(self.levels[0].size),
            a: match align.interpolation {
                Interpolation::Linear => 2,
                Interpolation::Cubic => 4,
                Interpolation::Lanczos4 => 8,
            },
            b: u32::from(align.border_mode == BorderMode::BorderConstant),
            m0: row(m[0] - 1.0, m[1], m[2]),
            m1: row(m[3], m[4] - 1.0, m[5]),
            m2: row(m[6], m[7], 0.0),
            v: align.border_value.map(|v| v as f32),
            ..Default::default()
        };
        let result = &self.levels[0].current;
        if align.border_mode == BorderMode::BorderReplicateBlur && align.border_blur > 0.0 {
            self.step(
                encoder,
                "warp",
                params,
                &[(1, &self.source), (2, &self.moved)],
            );
            let buffers = [(1, &self.moved), (2, result), (3, &self.border_kernel)];
            self.step(encoder, "blur_outside", params, &buffers);
        } else {
            self.step(encoder, "warp", params, &[(1, &self.source), (2, result)]);
        }
    }

    fn shrink(&self, encoder: &mut wgpu::CommandEncoder) -> ((usize, usize), wgpu::Buffer) {
        let (w, h) = self.levels[0].size;
        let step = shrink_factor(w, h, &self.config.balance);
        let small = ((w / step).max(1), (h / step).max(1));
        let buffer = self.gpu.buffer(CHANNELS * small.0 * small.1);
        let params = Params {
            size: pair(small),
            other: pair((w, h)),
            a: step as u32,
            b: u32::from(self.config.balance.fast_subsampling),
            ..Default::default()
        };
        self.step(
            encoder,
            "shrink",
            params,
            &[(1, &self.levels[0].current), (2, &buffer)],
        );
        (small, buffer)
    }

    /// One curve for all channels, or one for each.
    fn correct(&self, encoder: &mut wgpu::CommandEncoder, curves: &[Curve]) {
        let curve = |channel: usize| &curves[channel.min(curves.len() - 1)];
        let mut table = vec![0.0; 1];
        let mut value = [0.0; 4];
        let mut kind = 1;
        for (channel, value) in value.iter_mut().take(CHANNELS).enumerate() {
            match curve(channel) {
                Curve::Factor(factor) => *value = *factor,
                Curve::Power(exponent) => {
                    kind = 2;
                    *value = *exponent;
                }
                Curve::Table(_) => kind = 3,
            }
        }
        if kind == 3 {
            table.clear();
            for channel in 0..CHANNELS {
                match curve(channel) {
                    Curve::Table(values) => table.extend_from_slice(values),
                    other => table.extend((0..=MAX_VALUE as u32).map(|v| other.apply(v as f32))),
                }
            }
        }
        let params = Params {
            size: pair(self.levels[0].size),
            a: kind,
            v: value,
            ..Default::default()
        };
        let table = self.gpu.buffer_with(&table);
        self.step(
            encoder,
            "curves",
            params,
            &[(2, &self.levels[0].current), (3, &table)],
        );
    }

    fn params(&self, level: usize) -> Params {
        let [outer, inner, centre, ..] = kernel(&self.config.stack.pyramid);
        Params {
            size: pair(self.levels[level].size),
            kernel: [outer, inner, centre, 0.0],
            ..Default::default()
        }
    }

    fn fuse(&self, encoder: &mut wgpu::CommandEncoder, frame: u32) {
        let pyramid = &self.config.stack.pyramid;
        let last = self.levels.len() - 1;
        for (i, level) in self.levels[..last].iter().enumerate() {
            let next = &self.levels[i + 1];
            let params = self.params(i);
            let shrinking = Params {
                other: params.size,
                ..self.params(i + 1)
            };
            self.step(
                encoder,
                "reduce_color",
                shrinking,
                &[(1, &level.current), (2, &next.current)],
            );
            let subtract = Params {
                other: shrinking.size,
                v: [-1.0, 0.0, 0.0, 0.0],
                ..params
            };
            self.step(
                encoder,
                "add_expanded",
                subtract,
                &[(1, &next.current), (2, &level.current)],
            );

            let needs_energy = !guided(pyramid, i);
            let score = if needs_energy {
                self.energy(encoder, i, false, &self.score);
                &self.score
            } else {
                level.support.as_ref().unwrap()
            };
            if let Some(support) = &level.support {
                if i == 0 {
                    self.energy(encoder, 0, true, support);
                }
                self.step(
                    encoder,
                    "reduce_gray",
                    shrinking,
                    &[(1, support), (2, next.support.as_ref().unwrap())],
                );
            }
            let score = if needs_energy || i == 0 {
                score
            } else {
                self.smooth(encoder, i, score)
            };
            let [best, owner, value] = level.winner.as_ref().unwrap();
            self.step(
                encoder,
                "keep_best",
                Params { a: frame, ..params },
                &[
                    (1, score),
                    (2, value),
                    (3, &level.current),
                    (4, best),
                    (5, owner),
                ],
            );
        }

        let base = &self.levels[last];
        let slot = self.arrived.len() as u64;
        let bytes = 4 * (base.size.0 * base.size.1) as u64;
        let colors = 3 * bytes;
        encoder.copy_buffer_to_buffer(&base.current, 0, &self.bases, slot * colors, colors);
        if self.base.needs_support() {
            let score = self.smooth(encoder, last, base.support.as_ref().unwrap());
            encoder.copy_buffer_to_buffer(score, 0, &self.base_supports, slot * bytes, bytes);
        }
    }

    /// Local energy of the detail at a level, or its square root.
    fn energy(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        level: usize,
        root: bool,
        result: &wgpu::Buffer,
    ) {
        let params = Params {
            a: 2,
            b: u32::from(root),
            ..self.params(level)
        };
        let current = &self.levels[level].current;
        self.step(
            encoder,
            "energy_rows",
            params,
            &[(1, current), (2, &self.rows)],
        );
        let buffers = [(1, &self.rows), (2, result), (3, &self.pyramid_kernel)];
        self.step(encoder, "columns", params, &buffers);
    }

    /// Smooths a support map for the halo reduction. The result lies in `score`.
    fn smooth(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        level: usize,
        support: &wgpu::Buffer,
    ) -> &wgpu::Buffer {
        let sigma = self.config.stack.pyramid.halo_smoothing.max(1e-3);
        let params = Params {
            a: (4.0 * sigma).ceil() as u32,
            ..self.params(level)
        };
        let kernel = &self.halo_kernel;
        let first = [(1, support), (2, &self.rows), (3, kernel)];
        self.step(encoder, "rows", params, &first);
        let second = [(1, &self.rows), (2, &self.score), (3, kernel)];
        self.step(encoder, "columns", params, &second);
        &self.score
    }

    pub fn finish(mut self) -> Result<Image> {
        let last = self.levels.len() - 1;
        let (w, h) = self.levels[last].size;
        let count = self.arrived.len();
        let bases = self.gpu.read(&self.bases, CHANNELS * w * h * count)?;
        let supports = if self.base.needs_support() {
            self.gpu.read(&self.base_supports, w * h * count)?
        } else {
            Vec::new()
        };
        let mut supports = supports.chunks(w * h);
        for (frame, value) in self.arrived.iter().zip(bases.chunks(CHANNELS * w * h)) {
            self.base
                .update(*frame, value, supports.next().unwrap_or_default());
        }
        let base = std::mem::replace(
            &mut self.base,
            Base::new((1, 1), 0, &self.config.stack.pyramid),
        )
        .finish();

        let mut below = &self.levels[last].current;
        self.gpu
            .queue
            .write_buffer(below, 0, bytemuck::cast_slice(&base));
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        for i in (0..last).rev() {
            let [_, _, value] = self.levels[i].winner.as_ref().unwrap();
            let params = Params {
                other: pair(self.levels[i + 1].size),
                v: [1.0, 0.0, 0.0, 0.0],
                ..self.params(i)
            };
            self.step(
                &mut encoder,
                "add_expanded",
                params,
                &[(1, below), (2, value)],
            );
            below = value;
        }
        self.gpu.queue.submit([encoder.finish()]);
        let (w, h) = self.levels[0].size;
        let mut data = self.gpu.read(below, CHANNELS * w * h)?;
        for value in &mut data {
            *value = value.clamp(0.0, MAX_VALUE);
        }
        Ok(Image::from_data(w, h, data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{BalanceConfig, CorrectionMap};
    use crate::engine::{Engine, Fusion};
    use crate::synth::{SynthConfig, SynthStack, generate};

    fn compute(engine: &Engine, stack: &SynthStack, config: &Config) -> Image {
        let reference = stack.frames.len() / 2;
        let mut fusion =
            Fusion::new(engine, &stack.frames[reference], stack.frames.len(), config).unwrap();
        for (i, frame) in stack.frames.iter().enumerate() {
            let transform = Transform::from(stack.transforms[i]).inverse();
            if i == reference {
                fusion.add_reference(i as u32, frame.clone()).unwrap();
            } else {
                let transform = config.align.enabled.then_some(&transform);
                fusion.add(i as u32, frame.clone(), transform).unwrap();
            }
        }
        fusion.finish().unwrap()
    }

    /// Includes software adapters, whose arithmetic is the same. Does nothing on machines
    /// without any adapter.
    #[test]
    fn every_adapter_agrees_with_the_cpu() {
        let adapters = select::adapters(&Default::default(), true);
        if adapters.is_empty() {
            println!("keine Grafikkarte, Vergleich entfällt");
        }
        let engines: Vec<Engine> = adapters
            .iter()
            .map(|adapter| Engine::Gpu(Box::new(Gpu::open(adapter).unwrap())))
            .collect();
        let stack = generate(&SynthConfig {
            width: 401,
            height: 300,
            frames: 5,
            ..Default::default()
        });
        let mut variants = vec![("Standard", Config::default())];
        let mut add = |name, change: &dyn Fn(&mut Config)| {
            let mut config = Config::default();
            change(&mut config);
            variants.push((name, config));
        };
        add("Halo", &|c| c.stack.pyramid.halo_reduction = true);
        add("Halo ab 3", &|c| {
            c.stack.pyramid.halo_reduction = true;
            c.stack.pyramid.halo_min_level = 3;
        });
        add("ohne Ausrichtung", &|c| c.align.enabled = false);
        add("Lanczos, fester Rand", &|c| {
            c.align.interpolation = Interpolation::Lanczos4;
            c.align.border_mode = BorderMode::BorderConstant;
        });
        add("linear, Rand wiederholt", &|c| {
            c.align.interpolation = Interpolation::Linear;
            c.align.border_mode = BorderMode::BorderReplicate;
        });
        add("Gamma, RGB", &|c| {
            c.balance = BalanceConfig {
                corr_map: CorrectionMap::Gamma,
                channel: BalanceChannel::Rgb,
                ..Default::default()
            };
        });
        add("Histogramm", &|c| {
            c.balance.corr_map = CorrectionMap::MatchHist;
        });
        for (name, config) in variants {
            let expected = compute(&Engine::Cpu, &stack, &config);
            for engine in &engines {
                let result = compute(engine, &stack, &config);
                let difference = select::difference(&result, &expected);
                println!("{}, {name}: {:.4} %", engine.name(), 100.0 * difference);
                assert!(
                    difference <= select::TOLERATED,
                    "{}, {name}: {difference}",
                    engine.name()
                );
            }
        }
    }

    #[test]
    fn limits_are_known_in_advance() {
        for adapter in select::adapters(&Default::default(), true) {
            let gpu = Gpu::open(&adapter).unwrap();
            let mut config = Config::default();
            assert_eq!(gpu.refuses(640, 480, 9, &config), None);
            config.gpu.memory_limit = Some(0.001);
            assert!(gpu.refuses(640, 480, 9, &config).is_some());
            config = Config::default();
            config.balance.channel = BalanceChannel::Lab;
            assert!(gpu.refuses(640, 480, 9, &config).is_some());
        }
    }
}
