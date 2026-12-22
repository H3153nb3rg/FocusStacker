//! Synthetic focus stacks with a known sharp image and known transformations.
//!
//! The scene is a textured relief: every pixel has a depth between 0 and 1, and every frame is
//! focused on one depth. Defocus is a Gaussian whose width grows with the distance from the
//! focused depth. It does not model occlusion at depth edges.

use crate::image::{CHANNELS, Image, MAX_VALUE};

/// Maps scene coordinates to frame coordinates: rotation and scale about the origin, then shift.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Similarity {
    pub scale: f64,
    /// Radians.
    pub angle: f64,
    pub dx: f64,
    pub dy: f64,
}

impl Similarity {
    pub const IDENTITY: Self = Self {
        scale: 1.0,
        angle: 0.0,
        dx: 0.0,
        dy: 0.0,
    };

    pub fn about(cx: f64, cy: f64, scale: f64, angle: f64, dx: f64, dy: f64) -> Self {
        let mut t = Self {
            scale,
            angle,
            dx: 0.0,
            dy: 0.0,
        };
        let (x, y) = t.apply(cx, cy);
        t.dx = cx - x + dx;
        t.dy = cy - y + dy;
        t
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let (s, c) = self.angle.sin_cos();
        (
            self.scale * (c * x - s * y) + self.dx,
            self.scale * (s * x + c * y) + self.dy,
        )
    }

    pub fn apply_inverse(&self, x: f64, y: f64) -> (f64, f64) {
        let (s, c) = self.angle.sin_cos();
        let (x, y) = ((x - self.dx) / self.scale, (y - self.dy) / self.scale);
        (c * x + s * y, -s * x + c * y)
    }
}

#[derive(Debug, Clone)]
pub struct SynthConfig {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    /// Gaussian sigma in pixels at the full depth distance.
    pub max_blur: f64,
    /// Scale change from the first to the last frame (focus breathing).
    pub breathing: f64,
    /// Largest random shift per axis in pixels.
    pub shift: f64,
    /// Largest random rotation in degrees.
    pub rotation: f64,
    /// Largest relative brightness change.
    pub brightness: f64,
    /// Standard deviation of the noise on the 16-bit scale.
    pub noise: f64,
    pub seed: u64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            frames: 9,
            max_blur: 8.0,
            breathing: 0.02,
            shift: 3.0,
            rotation: 0.2,
            brightness: 0.03,
            noise: 60.0,
            seed: 1,
        }
    }
}

pub struct SynthStack {
    pub sharp: Image,
    pub frames: Vec<Image>,
    /// Scene to frame. The middle frame is the reference and has the identity.
    pub transforms: Vec<Similarity>,
    pub gains: Vec<f64>,
}

pub fn generate(config: &SynthConfig) -> SynthStack {
    assert!(config.frames >= 1);
    let mut random = Random(config.seed);
    let (w, h) = (config.width, config.height);
    let sharp = texture(w, h, &mut random);
    let depth: Vec<f64> = (0..w * h)
        .map(|i| {
            let (u, v) = ((i % w) as f64 / w as f64, (i / w) as f64 / h as f64);
            let bump = (-((u - 0.6).powi(2) + (v - 0.4).powi(2)) / 0.03).exp();
            (0.7 * (0.5 * u + 0.5 * v) + 0.3 * bump).clamp(0.0, 1.0)
        })
        .collect();

    // Blurred copies at fixed widths; each pixel interpolates between its two neighbours.
    const LEVELS: usize = 12;
    let blurred: Vec<Image> = (0..=LEVELS)
        .map(|i| gaussian(&sharp, config.max_blur * i as f64 / LEVELS as f64))
        .collect();

    let reference = config.frames / 2;
    let mut stack = SynthStack {
        sharp,
        frames: Vec::new(),
        transforms: Vec::new(),
        gains: Vec::new(),
    };
    for i in 0..config.frames {
        let span = (config.frames - 1).max(1) as f64;
        let focus = i as f64 / span;
        let (transform, gain) = if i == reference {
            (Similarity::IDENTITY, 1.0)
        } else {
            let scale = 1.0 + config.breathing * (i as f64 - reference as f64) / span;
            (
                Similarity::about(
                    w as f64 / 2.0,
                    h as f64 / 2.0,
                    scale,
                    random.symmetric(config.rotation).to_radians(),
                    random.symmetric(config.shift),
                    random.symmetric(config.shift),
                ),
                1.0 + random.symmetric(config.brightness),
            )
        };
        let mut scene = Image::new(w, h);
        for (p, &d) in depth.iter().enumerate() {
            let level = (d - focus).abs() * LEVELS as f64;
            let low = (level as usize).min(LEVELS - 1);
            let t = (level - low as f64) as f32;
            for c in p * CHANNELS..(p + 1) * CHANNELS {
                let (a, b) = (blurred[low].data()[c], blurred[low + 1].data()[c]);
                scene.data_mut()[c] = a + t * (b - a);
            }
        }
        let mut frame = if transform == Similarity::IDENTITY {
            scene
        } else {
            warp(&scene, &transform)
        };
        for v in frame.data_mut() {
            let value = f64::from(*v) * gain + config.noise * random.normal();
            *v = (value as f32).clamp(0.0, MAX_VALUE);
        }
        stack.frames.push(frame);
        stack.transforms.push(transform);
        stack.gains.push(gain);
    }
    stack
}

/// Value noise in several octaves plus dark speckles, which give corners for feature matching.
fn texture(w: usize, h: usize, random: &mut Random) -> Image {
    let mut image = Image::from_data(w, h, vec![0.45 * MAX_VALUE; w * h * CHANNELS]);
    for (cell, amplitude) in [(64, 0.12), (16, 0.10), (5, 0.10), (2, 0.06)] {
        let (gw, gh) = (w / cell + 2, h / cell + 2);
        let grid: Vec<f64> = (0..gw * gh * CHANNELS)
            .map(|_| random.symmetric(1.0))
            .collect();
        for y in 0..h {
            for x in 0..w {
                let (gx, gy) = (x / cell, y / cell);
                let tx = (x % cell) as f64 / cell as f64;
                let ty = (y % cell) as f64 / cell as f64;
                let mut pixel = image.pixel(x, y);
                for (c, value) in pixel.iter_mut().enumerate() {
                    let at = |gx: usize, gy: usize| grid[(gy * gw + gx) * CHANNELS + c];
                    let top = at(gx, gy) * (1.0 - tx) + at(gx + 1, gy) * tx;
                    let bottom = at(gx, gy + 1) * (1.0 - tx) + at(gx + 1, gy + 1) * tx;
                    let noise = top * (1.0 - ty) + bottom * ty;
                    *value += (noise * amplitude) as f32 * MAX_VALUE;
                }
                image.set_pixel(x, y, pixel);
            }
        }
    }
    for _ in 0..w * h / 400 {
        let (cx, cy) = (random.below(w), random.below(h));
        let size = 1 + random.below(3);
        let factor = 0.3 + 0.4 * random.unit() as f32;
        for y in cy..(cy + size).min(h) {
            for x in cx..(cx + size).min(w) {
                image.set_pixel(x, y, image.pixel(x, y).map(|v| v * factor));
            }
        }
    }
    image
}

/// Separable Gaussian with mirrored borders.
fn gaussian(image: &Image, sigma: f64) -> Image {
    if sigma <= 0.0 {
        return image.clone();
    }
    let radius = (3.5 * sigma).ceil() as isize;
    let mut kernel: Vec<f32> = (-radius..=radius)
        .map(|i| (-(i as f64).powi(2) / (2.0 * sigma * sigma)).exp() as f32)
        .collect();
    let sum: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|k| *k /= sum);

    let (w, h) = (image.width(), image.height());
    let pass = |source: &Image, horizontal: bool| {
        let mut result = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let mut sum = [0.0; CHANNELS];
                for (k, offset) in kernel.iter().zip(-radius..) {
                    let p = if horizontal {
                        source.pixel(mirror(x as isize + offset, w), y)
                    } else {
                        source.pixel(x, mirror(y as isize + offset, h))
                    };
                    for c in 0..CHANNELS {
                        sum[c] += k * p[c];
                    }
                }
                result.set_pixel(x, y, sum);
            }
        }
        result
    };
    pass(&pass(image, true), false)
}

/// Reflection without repeating the edge pixel (`BORDER_REFLECT_101`).
fn mirror(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let i = i.rem_euclid(period);
    i.min(period - i) as usize
}

/// Bicubic resampling (Catmull-Rom) with replicated borders.
fn warp(image: &Image, transform: &Similarity) -> Image {
    let (w, h) = (image.width(), image.height());
    let mut result = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = transform.apply_inverse(x as f64, y as f64);
            let (wx, wy) = (cubic(sx - sx.floor()), cubic(sy - sy.floor()));
            let mut sum = [0.0; CHANNELS];
            for (j, wy) in wy.iter().enumerate() {
                let py = (sy.floor() as isize + j as isize - 1).clamp(0, h as isize - 1);
                for (i, wx) in wx.iter().enumerate() {
                    let px = (sx.floor() as isize + i as isize - 1).clamp(0, w as isize - 1);
                    let p = image.pixel(px as usize, py as usize);
                    for c in 0..CHANNELS {
                        sum[c] += wx * wy * p[c];
                    }
                }
            }
            result.set_pixel(x, y, sum);
        }
    }
    result
}

fn cubic(t: f64) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
    .map(|v| v as f32)
}

/// SplitMix64: small, and the same sequence on every platform.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// In [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn symmetric(&mut self, limit: f64) -> f64 {
        (2.0 * self.unit() - 1.0) * limit
    }

    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }

    fn normal(&mut self) -> f64 {
        let u = 1.0 - self.unit();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::{psnr, ssim};

    fn small() -> SynthConfig {
        SynthConfig {
            width: 160,
            height: 120,
            frames: 5,
            ..Default::default()
        }
    }

    #[test]
    fn inverse_undoes_the_transformation() {
        let t = Similarity::about(80.0, 60.0, 1.03, 0.02, 2.5, -1.5);
        let (x, y) = t.apply(12.0, 34.0);
        let (x, y) = t.apply_inverse(x, y);
        assert!((x - 12.0).abs() < 1e-9 && (y - 34.0).abs() < 1e-9);
        let (x, y) = t.apply(80.0, 60.0);
        assert!((x - 82.5).abs() < 1e-9 && (y - 58.5).abs() < 1e-9);
    }

    #[test]
    fn same_seed_same_stack() {
        let (a, b) = (generate(&small()), generate(&small()));
        assert_eq!(a.frames, b.frames);
        assert_eq!(a.transforms[2], Similarity::IDENTITY);
        assert_ne!(a.transforms[0], Similarity::IDENTITY);
    }

    /// Picking the sharpest frame per pixel by known depth must beat every single frame clearly:
    /// otherwise the stack could not tell a good stacker from a bad one.
    #[test]
    fn stack_holds_more_detail_than_any_frame() {
        let stack = generate(&SynthConfig {
            breathing: 0.0,
            shift: 0.0,
            rotation: 0.0,
            brightness: 0.0,
            noise: 0.0,
            ..small()
        });
        let mut best = Image::new(160, 120);
        for i in 0..best.data().len() {
            best.data_mut()[i] = stack
                .frames
                .iter()
                .map(|frame| frame.data()[i])
                .min_by(|a, b| {
                    let target = stack.sharp.data()[i];
                    (a - target).abs().total_cmp(&(b - target).abs())
                })
                .unwrap();
        }
        let single = stack
            .frames
            .iter()
            .map(|frame| psnr(frame, &stack.sharp, 8))
            .fold(0.0, f64::max);
        let oracle = psnr(&best, &stack.sharp, 8);
        assert!(oracle > single + 6.0, "oracle {oracle}, single {single}");
        assert!(ssim(&best, &stack.sharp, 8) > ssim(&stack.frames[2], &stack.sharp, 8));
    }

    #[test]
    fn warping_back_recovers_the_scene() {
        let config = SynthConfig {
            max_blur: 0.0,
            brightness: 0.0,
            noise: 0.0,
            ..small()
        };
        let stack = generate(&config);
        let t = stack.transforms[0];
        let inverse = {
            let (dx, dy) = t.apply_inverse(0.0, 0.0);
            Similarity {
                scale: 1.0 / t.scale,
                angle: -t.angle,
                dx,
                dy,
            }
        };
        let back = warp(&stack.frames[0], &inverse);
        let (aligned, unaligned) = (
            psnr(&back, &stack.sharp, 12),
            psnr(&stack.frames[0], &stack.sharp, 12),
        );
        assert!(aligned > unaligned + 5.0, "{aligned} vs {unaligned}");
    }
}
