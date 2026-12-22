//! Laplacian pyramid fusion, one frame at a time.
//!
//! Every level keeps the coefficient with the highest local energy so far, so the memory does
//! not depend on the number of frames. The method follows `PyramidStack` of shinestacker.

use rayon::prelude::*;

use crate::config::PyramidConfig;
use crate::filter::{convolve, expand, gaussian, reduce};
use crate::image::{CHANNELS, Image, MAX_VALUE, luminance};

pub struct PyramidFusion {
    config: PyramidConfig,
    kernel: [f32; 5],
    /// Width and height of every level, the last one is the base.
    sizes: Vec<(usize, usize)>,
    details: Vec<Winner>,
    base: Base,
}

pub(crate) enum Base {
    /// Mean of the two frames with the highest entropy and the highest deviation.
    Statistics {
        entropy: Winner,
        deviation: Winner,
        size: (usize, usize),
        window: usize,
    },
    /// The frame that is in focus at the finest level.
    Support(Winner),
}

/// The best value of every pixel so far.
pub(crate) struct Winner {
    score: Vec<f32>,
    /// Frame that supplied the value. It decides ties, which makes the result independent of
    /// the order in which frames arrive.
    frame: Vec<u32>,
    value: Vec<f32>,
}

impl Winner {
    fn new((w, h): (usize, usize)) -> Self {
        Self {
            score: vec![f32::NEG_INFINITY; w * h],
            frame: vec![u32::MAX; w * h],
            value: vec![0.0; w * h * CHANNELS],
        }
    }

    fn update(&mut self, frame: u32, score: &[f32], value: &[f32]) {
        const BLOCK: usize = 4096;
        self.score
            .par_chunks_mut(BLOCK)
            .zip(self.frame.par_chunks_mut(BLOCK))
            .zip(self.value.par_chunks_mut(BLOCK * CHANNELS))
            .zip(score.par_chunks(BLOCK))
            .zip(value.par_chunks(BLOCK * CHANNELS))
            .for_each(|((((best, owner), kept), score), value)| {
                let kept = kept.as_chunks_mut::<CHANNELS>().0;
                let value = value.as_chunks::<CHANNELS>().0;
                for i in 0..score.len() {
                    if score[i] > best[i] || (score[i] == best[i] && frame < owner[i]) {
                        best[i] = score[i];
                        owner[i] = frame;
                        kept[i] = value[i];
                    }
                }
            });
    }
}

/// Width and height of every level, the last one is the base.
pub(crate) fn level_sizes(
    width: usize,
    height: usize,
    config: &PyramidConfig,
) -> Vec<(usize, usize)> {
    let wanted = (width.min(height) as f64 / f64::from(config.min_size))
        .log2()
        .max(0.0) as usize;
    let mut sizes = vec![(width, height)];
    for _ in 0..wanted {
        let (w, h) = sizes[sizes.len() - 1];
        let next = (w.div_ceil(2), h.div_ceil(2));
        if next.0.min(next.1) < 4 {
            break;
        }
        sizes.push(next);
    }
    sizes
}

pub(crate) fn kernel(config: &PyramidConfig) -> [f32; 5] {
    let g = config.gen_kernel as f32;
    let outer = 0.25 - g / 2.0;
    [outer, 0.25, g, 0.25, outer]
}

impl Base {
    pub(crate) fn new(size: (usize, usize), level: usize, config: &PyramidConfig) -> Self {
        // Without a finer level there is nothing to derive the support from.
        if level > 0 && guided(config, level) {
            Base::Support(Winner::new(size))
        } else {
            Base::Statistics {
                entropy: Winner::new(size),
                deviation: Winner::new(size),
                size,
                window: config.kernel_size as usize,
            }
        }
    }

    pub(crate) fn needs_support(&self) -> bool {
        matches!(self, Base::Support(_))
    }

    /// `support` is only used if the base needs it.
    pub(crate) fn update(&mut self, frame: u32, value: &[f32], support: &[f32]) {
        match self {
            Base::Support(winner) => winner.update(frame, support, value),
            Base::Statistics {
                entropy,
                deviation,
                size,
                window,
            } => {
                let gray: Vec<f64> = luminance(value)
                    .iter()
                    .map(|v| f64::from(v.clamp(0.0, MAX_VALUE)))
                    .collect();
                entropy.update(frame, &entropy_score(&gray, *size, *window), value);
                deviation.update(frame, &deviation_score(&gray, *size, *window), value);
            }
        }
    }

    pub(crate) fn finish(self) -> Vec<f32> {
        match self {
            Base::Support(winner) => winner.value,
            Base::Statistics {
                entropy, deviation, ..
            } => entropy
                .value
                .iter()
                .zip(&deviation.value)
                .map(|(a, b)| (a + b) / 2.0)
                .collect(),
        }
    }
}

impl PyramidFusion {
    pub fn new(width: usize, height: usize, config: &PyramidConfig) -> Self {
        let sizes = level_sizes(width, height, config);
        let base_level = sizes.len() - 1;
        let base_size = sizes[base_level];
        Self {
            kernel: kernel(config),
            details: sizes[..base_level]
                .iter()
                .map(|&size| Winner::new(size))
                .collect(),
            base: Base::new(base_size, base_level, config),
            sizes,
            config: config.clone(),
        }
    }

    /// `frame` is the position in the stack. Frames may arrive in any order.
    pub fn add(&mut self, frame: u32, image: Image) {
        assert_eq!((image.width(), image.height()), self.sizes[0]);
        let mut current = image.into_data();
        let mut support: Option<Vec<f32>> = None;
        for level in 0..self.details.len() {
            let (w, h) = self.sizes[level];
            let next = reduce::<CHANNELS>(&current, w, h, &self.kernel);
            let coarse = expand::<CHANNELS>(&next, w, h, &self.kernel);
            current
                .par_iter_mut()
                .zip(coarse)
                .with_min_len(4096)
                .for_each(|(value, coarse)| *value -= coarse);
            let energy = || {
                let mut gray = luminance(&current);
                gray.par_iter_mut()
                    .with_min_len(4096)
                    .for_each(|v| *v *= *v);
                convolve::<1>(&gray, w, h, &self.kernel)
            };
            if self.config.halo_reduction {
                support = Some(match support {
                    None => energy().into_iter().map(|v| v.max(0.0).sqrt()).collect(),
                    Some(finer) => {
                        let (w, h) = self.sizes[level - 1];
                        reduce::<1>(&finer, w, h, &self.kernel)
                    }
                });
            }
            let score = match &support {
                Some(support) if guided(&self.config, level) => {
                    smoothed(support, (w, h), level, &self.config)
                }
                _ => energy(),
            };
            self.details[level].update(frame, &score, &current);
            current = next;
        }

        let level = self.details.len();
        let guide = match support {
            Some(finer) if self.base.needs_support() => {
                let (w, h) = self.sizes[level - 1];
                let support = reduce::<1>(&finer, w, h, &self.kernel);
                smoothed(&support, self.sizes[level], level, &self.config)
            }
            _ => Vec::new(),
        };
        self.base.update(frame, &current, &guide);
    }

    pub fn finish(mut self) -> Image {
        let mut current = self.base.finish();
        while let Some(level) = self.details.pop() {
            let (w, h) = self.sizes[self.details.len()];
            let coarse = expand::<CHANNELS>(&current, w, h, &self.kernel);
            current = level.value;
            current
                .par_iter_mut()
                .zip(coarse)
                .with_min_len(4096)
                .for_each(|(value, coarse)| *value += coarse);
        }
        let (w, h) = self.sizes[0];
        current
            .par_iter_mut()
            .for_each(|v| *v = v.clamp(0.0, MAX_VALUE));
        Image::from_data(w, h, current)
    }
}

/// Halo reduction selects the frame at coarse levels by the detail at the finest level, so that
/// a defocused bright edge cannot win around the sharp one.
pub(crate) fn guided(config: &PyramidConfig, level: usize) -> bool {
    config.halo_reduction && level >= config.halo_min_level as usize
}

fn smoothed(
    support: &[f32],
    (w, h): (usize, usize),
    level: usize,
    config: &PyramidConfig,
) -> Vec<f32> {
    if level == 0 {
        return support.to_vec();
    }
    gaussian::<1>(support, w, h, config.halo_smoothing)
}

/// Entropy of the gray values in a window, with their probabilities taken from the whole image.
///
/// shinestacker counts each of the 65,536 values separately. The base has only a few thousand
/// pixels, so almost every value occurs once and rounding would decide about the result. 256
/// classes give probabilities that mean something.
fn entropy_score(gray: &[f64], size: (usize, usize), window: usize) -> Vec<f32> {
    let class = |v: &f64| (*v / 256.0) as usize;
    let mut counts = [0u32; 256];
    for v in gray {
        counts[class(v)] += 1;
    }
    let weights: Vec<f64> = gray
        .iter()
        .map(|v| v * (f64::from(counts[class(v)]) / gray.len() as f64).ln())
        .collect();
    window_sum(&weights, size, window)
        .iter()
        .map(|v| -v as f32)
        .collect()
}

fn deviation_score(gray: &[f64], size: (usize, usize), window: usize) -> Vec<f32> {
    let n = (window * window) as f64;
    let squares: Vec<f64> = gray.iter().map(|v| v * v).collect();
    window_sum(gray, size, window)
        .iter()
        .zip(window_sum(&squares, size, window))
        .map(|(sum, squares)| (squares / n - (sum / n).powi(2)).max(0.0) as f32)
        .collect()
}

fn window_sum(data: &[f64], (w, h): (usize, usize), window: usize) -> Vec<f64> {
    let radius = window as isize / 2;
    let mirror = crate::filter::mirror;
    let rows: Vec<f64> = (0..w * h)
        .map(|i| {
            (-radius..=radius)
                .map(|d| data[i / w * w + mirror((i % w) as isize + d, w)])
                .sum()
        })
        .collect();
    (0..w * h)
        .map(|i| {
            (-radius..=radius)
                .map(|d| rows[mirror((i / w) as isize + d, h) * w + i % w])
                .sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{psnr, ssim};
    use crate::synth::{SynthConfig, SynthStack, generate};

    fn aligned_stack() -> SynthStack {
        generate(&SynthConfig {
            width: 201,
            height: 150,
            frames: 9,
            breathing: 0.0,
            shift: 0.0,
            rotation: 0.0,
            brightness: 0.0,
            noise: 0.0,
            ..Default::default()
        })
    }

    fn fuse(frames: &[Image], order: &[usize], config: &PyramidConfig) -> Image {
        let mut fusion = PyramidFusion::new(frames[0].width(), frames[0].height(), config);
        for &i in order {
            fusion.add(i as u32, frames[i].clone());
        }
        fusion.finish()
    }

    #[test]
    fn a_single_frame_comes_back_unchanged() {
        let frames = [aligned_stack().sharp];
        for halo_reduction in [false, true] {
            let config = PyramidConfig {
                halo_reduction,
                ..Default::default()
            };
            let result = fuse(&frames, &[0], &config);
            assert!(psnr(&result, &frames[0], 0) > 110.0);
        }
    }

    #[test]
    fn fusion_is_much_sharper_than_any_frame() {
        let stack = aligned_stack();
        let single = stack
            .frames
            .iter()
            .map(|frame| psnr(frame, &stack.sharp, 8))
            .fold(0.0, f64::max);
        for halo_reduction in [false, true] {
            let config = PyramidConfig {
                halo_reduction,
                ..Default::default()
            };
            let result = fuse(&stack.frames, &[0, 1, 2, 3, 4, 5, 6, 7, 8], &config);
            let (psnr, ssim) = (
                psnr(&result, &stack.sharp, 8),
                ssim(&result, &stack.sharp, 8),
            );
            println!(
                "halo {halo_reduction}: {psnr:.2} dB, SSIM {ssim:.4}, Einzelbild {single:.2} dB"
            );
            assert!(psnr > single + 6.0 && ssim > 0.97, "{psnr} {single} {ssim}");
        }
    }

    #[test]
    fn order_of_arrival_does_not_matter() {
        let mut stack = aligned_stack();
        // Equal frames produce ties everywhere.
        stack.frames[4] = stack.frames[0].clone();
        let config = PyramidConfig::default();
        assert_eq!(
            fuse(&stack.frames, &[0, 1, 2, 3, 4, 5, 6, 7, 8], &config),
            fuse(&stack.frames, &[2, 4, 8, 3, 1, 0, 7, 5, 6], &config)
        );
    }

    #[test]
    fn tiny_images_work() {
        let frames = [Image::from_data(5, 3, vec![500.0; 45])];
        let result = fuse(&frames, &[0], &PyramidConfig::default());
        assert_eq!(result, frames[0]);
    }
}
