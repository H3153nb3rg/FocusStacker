//! Plane projective transformations and the warp of an image.

use rayon::prelude::*;

use crate::config::{AlignConfig, BorderMode, Interpolation};
use crate::filter::gaussian_kernel;
use crate::image::{CHANNELS, Image};
use crate::synth::Similarity;

/// 3 x 3 matrix in rows, applied to pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform(pub [f64; 9]);

impl Transform {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    pub fn affine(m: [f64; 6]) -> Self {
        Self([m[0], m[1], m[2], m[3], m[4], m[5], 0.0, 0.0, 1.0])
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let m = &self.0;
        let z = m[6] * x + m[7] * y + m[8];
        (
            (m[0] * x + m[1] * y + m[2]) / z,
            (m[3] * x + m[4] * y + m[5]) / z,
        )
    }

    /// First `self`, then `next`.
    pub fn then(&self, next: &Self) -> Self {
        let mut m = [0.0; 9];
        for (i, value) in m.iter_mut().enumerate() {
            *value = (0..3)
                .map(|k| next.0[i / 3 * 3 + k] * self.0[k * 3 + i % 3])
                .sum();
        }
        Self(m.map(|v| v / m[8]))
    }

    pub fn inverse(&self) -> Self {
        let m = &self.0;
        let minor = |a: usize, b: usize, c: usize, d: usize| m[a] * m[d] - m[b] * m[c];
        let adjugate = [
            minor(4, 5, 7, 8),
            -minor(1, 2, 7, 8),
            minor(1, 2, 4, 5),
            -minor(3, 5, 6, 8),
            minor(0, 2, 6, 8),
            -minor(0, 2, 3, 5),
            minor(3, 4, 6, 7),
            -minor(0, 1, 6, 7),
            minor(0, 1, 3, 4),
        ];
        Self(adjugate.map(|v| v / adjugate[8]))
    }

    /// The same mapping in the coordinates of an image that is `step` times as large;
    /// `offset` is the position of the first small pixel in the large image.
    pub fn enlarged(&self, step: f64, offset: f64) -> Self {
        let up = Self::affine([step, 0.0, offset, 0.0, step, offset]);
        up.inverse().then(self).then(&up)
    }
}

impl From<Similarity> for Transform {
    fn from(s: Similarity) -> Self {
        let (sin, cos) = s.angle.sin_cos();
        let (a, b) = (s.scale * cos, s.scale * sin);
        Self::affine([a, -b, s.dx, b, a, s.dy])
    }
}

/// Resamples `image` so that the pixel at `p` moves to `transform(p)`.
pub fn warp(image: &Image, transform: &Transform, config: &AlignConfig) -> Image {
    let inverse = transform.inverse();
    let border = match config.border_mode {
        BorderMode::BorderConstant => {
            let v = config.border_value;
            Some([v[0] as f32, v[1] as f32, v[2] as f32])
        }
        BorderMode::BorderReplicate | BorderMode::BorderReplicateBlur => None,
    };
    let mut result = match config.interpolation {
        Interpolation::Linear => resample(image, &inverse, border, |t| [1.0 - t, t]),
        Interpolation::Cubic => resample(image, &inverse, border, cubic),
        Interpolation::Lanczos4 => {
            let table: Vec<[f32; 8]> = (0..=LANCZOS_STEPS)
                .map(|i| lanczos4(i as f64 / LANCZOS_STEPS as f64))
                .collect();
            resample(image, &inverse, border, |t| -> [f32; 8] {
                let position = t * LANCZOS_STEPS as f32;
                let i = (position as usize).min(LANCZOS_STEPS - 1);
                let part = position - i as f32;
                std::array::from_fn(|k| table[i][k] + part * (table[i + 1][k] - table[i][k]))
            })
        }
    };
    if config.border_mode == BorderMode::BorderReplicateBlur && config.border_blur > 0.0 {
        blur_outside(&mut result, &inverse, config.border_blur);
    }
    result
}

const LANCZOS_STEPS: usize = 4096;

/// Catmull-Rom. OpenCV uses the sharper parameter -0.75, which overshoots more at edges.
fn cubic(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

fn lanczos4(t: f64) -> [f32; 8] {
    use std::f64::consts::PI;
    let sinc = |x: f64| {
        if x.abs() < 1e-9 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        }
    };
    let weights: [f64; 8] = std::array::from_fn(|i| {
        let x = t + 3.0 - i as f64;
        if x.abs() < 4.0 {
            sinc(x) * sinc(x / 4.0)
        } else {
            0.0
        }
    });
    let sum: f64 = weights.iter().sum();
    weights.map(|w| (w / sum) as f32)
}

/// `border`: value outside the image, or none to repeat the edge pixels.
fn resample<const N: usize>(
    image: &Image,
    inverse: &Transform,
    border: Option<[f32; CHANNELS]>,
    weights: impl Fn(f32) -> [f32; N] + Sync,
) -> Image {
    let (w, h) = (image.width(), image.height());
    let pixels = image.data().as_chunks::<CHANNELS>().0;
    let before = N as isize / 2 - 1;
    let mut result = Image::new(w, h);
    result
        .data_mut()
        .par_chunks_mut(w * CHANNELS)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, out) in row.as_chunks_mut::<CHANNELS>().0.iter_mut().enumerate() {
                let (sx, sy) = inverse.apply(x as f64, y as f64);
                // Far outside only the edge matters; this also keeps the conversion in range.
                let sx = sx.clamp(-16.0, w as f64 + 16.0);
                let sy = sy.clamp(-16.0, h as f64 + 16.0);
                let (fx, fy) = (sx.floor(), sy.floor());
                let (wx, wy) = (weights((sx - fx) as f32), weights((sy - fy) as f32));
                let (x0, y0) = (fx as isize - before, fy as isize - before);
                let mut sum = [0.0; CHANNELS];
                let inside = x0 >= 0
                    && y0 >= 0
                    && x0 + N as isize <= w as isize
                    && y0 + N as isize <= h as isize;
                for (j, wy) in wy.iter().enumerate() {
                    let mut line = [0.0; CHANNELS];
                    if inside {
                        let start = (y0 as usize + j) * w + x0 as usize;
                        for (wx, p) in wx.iter().zip(&pixels[start..start + N]) {
                            for c in 0..CHANNELS {
                                line[c] += wx * p[c];
                            }
                        }
                    } else {
                        let py = y0 + j as isize;
                        for (i, wx) in wx.iter().enumerate() {
                            let px = x0 + i as isize;
                            let cx = px.clamp(0, w as isize - 1);
                            let cy = py.clamp(0, h as isize - 1);
                            let p = match border {
                                Some(value) if (cx, cy) != (px, py) => value,
                                _ => pixels[cy as usize * w + cx as usize],
                            };
                            for c in 0..CHANNELS {
                                line[c] += wx * p[c];
                            }
                        }
                    }
                    for c in 0..CHANNELS {
                        sum[c] += wy * line[c];
                    }
                }
                *out = sum;
            }
        });
    result
}

/// Blurs the pixels that have no counterpart in the source. The repeated edge pixels form
/// stripes there, whose contrast could otherwise win against real detail.
fn blur_outside(image: &mut Image, inverse: &Transform, sigma: f64) {
    const RADIUS: usize = 10;
    let kernel: Vec<f32> = gaussian_kernel(sigma, RADIUS);
    let (w, h) = (image.width(), image.height());
    let source = &*image;
    let blurred: Vec<(usize, [f32; CHANNELS])> = (0..w * h)
        .into_par_iter()
        .with_min_len(4096)
        .filter(|i| {
            let (sx, sy) = inverse.apply((i % w) as f64, (i / w) as f64);
            sx < -0.5 || sy < -0.5 || sx > w as f64 - 0.5 || sy > h as f64 - 0.5
        })
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let mut sum = [0.0; CHANNELS];
            for (j, kj) in kernel.iter().enumerate() {
                let py = crate::filter::mirror((y + j) as isize - RADIUS as isize, h);
                for (i, ki) in kernel.iter().enumerate() {
                    let px = crate::filter::mirror((x + i) as isize - RADIUS as isize, w);
                    let p = source.pixel(px, py);
                    for c in 0..CHANNELS {
                        sum[c] += kj * ki * p[c];
                    }
                }
            }
            (i, sum)
        })
        .collect();
    for (i, value) in blurred {
        image.set_pixel(i % w, i / w, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::psnr;
    use crate::synth::{SynthConfig, generate};

    #[test]
    fn matrix_operations() {
        let a = Transform([1.01, 0.02, 3.0, -0.01, 0.98, -2.0, 1e-5, -2e-5, 1.0]);
        let b = Transform::from(Similarity::about(50.0, 40.0, 1.1, 0.1, 2.0, 1.0));
        let (x, y) = a.apply(12.0, 34.0);
        let expected = b.apply(x, y);
        let (x, y) = a.then(&b).apply(12.0, 34.0);
        assert!((x - expected.0).abs() < 1e-9 && (y - expected.1).abs() < 1e-9);
        let (x, y) = a.then(&a.inverse()).apply(12.0, 34.0);
        assert!((x - 12.0).abs() < 1e-9 && (y - 34.0).abs() < 1e-9);
    }

    #[test]
    fn enlarging_keeps_the_mapping() {
        // Small pixel i covers the large pixels 3i to 3i + 2, with its centre at 3i + 1.
        let small = Transform::affine([1.0, 0.0, 2.0, 0.0, 1.0, -1.0]);
        let (x, y) = small.enlarged(3.0, 1.0).apply(10.0, 10.0);
        assert!((x - 16.0).abs() < 1e-9 && (y - 7.0).abs() < 1e-9);
    }

    #[test]
    fn every_interpolation_recovers_the_scene() {
        let stack = generate(&SynthConfig {
            width: 160,
            height: 120,
            frames: 5,
            max_blur: 0.0,
            brightness: 0.0,
            noise: 0.0,
            ..Default::default()
        });
        let back = Transform::from(stack.transforms[0]).inverse();
        let before = psnr(&stack.frames[0], &stack.sharp, 12);
        let mut last = before + 3.0;
        for interpolation in [
            Interpolation::Linear,
            Interpolation::Cubic,
            Interpolation::Lanczos4,
        ] {
            let config = AlignConfig {
                interpolation,
                ..Default::default()
            };
            let quality = psnr(&warp(&stack.frames[0], &back, &config), &stack.sharp, 12);
            assert!(quality > last, "{interpolation:?}: {quality}, {last}");
            last = quality;
        }
    }

    #[test]
    fn border_modes() {
        let mut image = Image::from_data(40, 30, vec![1000.0; 40 * 30 * CHANNELS]);
        for y in 0..30 {
            image.set_pixel(0, y, [(y % 2) as f32 * 2000.0; CHANNELS]);
        }
        let shift = Transform::affine([1.0, 0.0, 10.0, 0.0, 1.0, 0.0]);
        let run = |border_mode| {
            let config = AlignConfig {
                border_mode,
                border_value: [7.0, 8.0, 9.0, 0.0],
                ..Default::default()
            };
            warp(&image, &shift, &config)
        };
        assert_eq!(run(BorderMode::BorderConstant).pixel(2, 5), [7.0, 8.0, 9.0]);
        assert_eq!(run(BorderMode::BorderReplicate).pixel(2, 5), [2000.0; 3]);
        let blurred = run(BorderMode::BorderReplicateBlur);
        assert!((blurred.pixel(2, 5)[0] - 1000.0).abs() < 60.0);
        assert_eq!(blurred.pixel(10, 5), [2000.0; 3]);
    }
}
