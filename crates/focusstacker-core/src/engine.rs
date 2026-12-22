//! Fuses the frames of a stack on the CPU or on the graphics card.

use crate::Result;
use crate::balance::Balance;
use crate::config::{Config, FloatType, Stacker};
use crate::depth_map::DepthMapFusion;
use crate::filter::Real;
use crate::gpu::{Gpu, GpuFusion};
use crate::image::Image;
use crate::pyramid::PyramidFusion;
use crate::transform::{Transform, warp};

/// What computes. Opening a graphics card takes time, so one engine serves all stacks.
pub enum Engine {
    Cpu,
    Gpu(Box<Gpu>),
}

impl Engine {
    pub fn name(&self) -> &str {
        match self {
            Engine::Cpu => "CPU",
            Engine::Gpu(gpu) => gpu.name(),
        }
    }
}

pub struct Fusion<'a> {
    config: Config,
    balance: Option<Balance>,
    worker: Worker<'a>,
}

enum Worker<'a> {
    Cpu(Box<dyn CpuFusion>),
    Gpu(Box<GpuFusion<'a>>),
}

/// A method on the CPU. Frames are already aligned.
trait CpuFusion {
    /// First pass over all frames, only for methods that need two.
    fn measure(&mut self, _image: &Image) {}
    fn add(&mut self, index: u32, image: Image);
    fn finish(self: Box<Self>) -> Image;
}

impl<T: Real> CpuFusion for PyramidFusion<T> {
    fn add(&mut self, index: u32, image: Image) {
        PyramidFusion::add(self, index, image);
    }

    fn finish(self: Box<Self>) -> Image {
        PyramidFusion::finish(*self)
    }
}

impl<T: Real> CpuFusion for DepthMapFusion<T> {
    fn measure(&mut self, image: &Image) {
        DepthMapFusion::measure(self, image);
    }

    fn add(&mut self, _index: u32, image: Image) {
        self.blend(&image);
    }

    fn finish(self: Box<Self>) -> Image {
        DepthMapFusion::finish(*self)
    }
}

fn cpu_fusion(w: usize, h: usize, config: &Config) -> Box<dyn CpuFusion> {
    let (pyramid, depth_map) = (&config.stack.pyramid, &config.stack.depth_map);
    match config.stack.stacker {
        Stacker::Pyramid => match pyramid.float_type {
            FloatType::Float32 => Box::new(PyramidFusion::<f32>::new(w, h, pyramid)),
            FloatType::Float64 => Box::new(PyramidFusion::<f64>::new(w, h, pyramid)),
        },
        Stacker::DepthMap => match depth_map.float_type {
            FloatType::Float32 => Box::new(DepthMapFusion::<f32>::new(w, h, depth_map)),
            FloatType::Float64 => Box::new(DepthMapFusion::<f64>::new(w, h, depth_map)),
        },
    }
}

impl<'a> Fusion<'a> {
    pub fn new(
        engine: &'a Engine,
        reference: &Image,
        frames: usize,
        config: &Config,
    ) -> Result<Self> {
        let (w, h) = (reference.width(), reference.height());
        Ok(Self {
            balance: config
                .balance
                .enabled
                .then(|| Balance::new(reference, &config.balance)),
            worker: match engine {
                Engine::Cpu => Worker::Cpu(cpu_fusion(w, h, config)),
                Engine::Gpu(gpu) => {
                    Worker::Gpu(Box::new(GpuFusion::new(gpu, w, h, frames, config)?))
                }
            },
            config: config.clone(),
        })
    }

    /// Whether every frame must pass `measure` before the first one is added.
    pub fn needs_measuring(config: &Config) -> bool {
        config.stack.stacker == Stacker::DepthMap
    }

    /// First pass, with the same image and transform as later for `add`. The reference has no
    /// transform and keeps its brightness.
    pub fn measure(&mut self, mut image: Image, transform: Option<&Transform>, reference: bool) {
        if !reference {
            image = self.prepare(image, transform);
        }
        if let Worker::Cpu(fusion) = &mut self.worker {
            fusion.measure(&image);
        }
    }

    /// Moves the image by `transform` and matches its brightness. The result can be added like
    /// a reference.
    pub fn prepare(&self, mut image: Image, transform: Option<&Transform>) -> Image {
        if let Some(transform) = transform {
            image = warp(&image, transform, &self.config.align);
        }
        if let Some(balance) = &self.balance {
            balance.apply(&mut image);
        }
        image
    }

    /// Adds the reference frame as it is.
    pub fn add_reference(&mut self, index: u32, image: Image) -> Result<()> {
        match &mut self.worker {
            Worker::Cpu(fusion) => {
                fusion.add(index, image);
                Ok(())
            }
            Worker::Gpu(fusion) => fusion.add(index, &image, None, None),
        }
    }

    /// Adds a frame after moving it by `transform` and matching its brightness.
    pub fn add(&mut self, index: u32, image: Image, transform: Option<&Transform>) -> Result<()> {
        if let Worker::Gpu(fusion) = &mut self.worker {
            return fusion.add(index, &image, transform, self.balance.as_ref());
        }
        let image = self.prepare(image, transform);
        if let Worker::Cpu(fusion) = &mut self.worker {
            fusion.add(index, image);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<Image> {
        match self.worker {
            Worker::Cpu(fusion) => Ok(fusion.finish()),
            Worker::Gpu(fusion) => fusion.finish(),
        }
    }
}
