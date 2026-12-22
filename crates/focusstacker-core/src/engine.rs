//! Fuses the frames of a stack on the CPU or on the graphics card.

use crate::Result;
use crate::balance::Balance;
use crate::config::Config;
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
    Cpu(Box<PyramidFusion>),
    Gpu(Box<GpuFusion<'a>>),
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
                Engine::Cpu => {
                    Worker::Cpu(Box::new(PyramidFusion::new(w, h, &config.stack.pyramid)))
                }
                Engine::Gpu(gpu) => {
                    Worker::Gpu(Box::new(GpuFusion::new(gpu, w, h, frames, config)?))
                }
            },
            config: config.clone(),
        })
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
    pub fn add(
        &mut self,
        index: u32,
        mut image: Image,
        transform: Option<&Transform>,
    ) -> Result<()> {
        match &mut self.worker {
            Worker::Cpu(fusion) => {
                if let Some(transform) = transform {
                    image = warp(&image, transform, &self.config.align);
                }
                if let Some(balance) = &self.balance {
                    balance.apply(&mut image);
                }
                fusion.add(index, image);
                Ok(())
            }
            Worker::Gpu(fusion) => fusion.add(index, &image, transform, self.balance.as_ref()),
        }
    }

    pub fn finish(self) -> Result<Image> {
        match self.worker {
            Worker::Cpu(fusion) => Ok(fusion.finish()),
            Worker::Gpu(fusion) => fusion.finish(),
        }
    }
}
