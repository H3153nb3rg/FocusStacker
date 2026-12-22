//! Depth map stacking, after `DepthMapStack` of shinestacker: every pixel gets a weight for each
//! frame from the local sharpness, and the frames are blended with these weights at several
//! scales.
//!
//! The weights depend on all frames, so the stack runs through twice: `measure` for every frame
//! first, then `blend`. Only sums are kept, and the memory does not depend on the number of
//! frames.

use rayon::prelude::*;

use crate::config::{DepthMapConfig, Energy, MapType};
use crate::filter::{Real, convert, expand, gaussian, gaussian_kernel, mirror, reduce, separable};
use crate::image::{CHANNELS, Image, MAX_VALUE};

/// Work of one task when rows are not needed.
const BLOCK: usize = 4096;
/// Weights below this sum are too small to divide by.
const NO_WEIGHT: f64 = 1e-8;

/// `T` is the accuracy of the arithmetic.
pub struct DepthMapFusion<T: Real> {
    config: DepthMapConfig,
    frames: usize,
    /// Highest energy of every pixel, unused for averages.
    highest: Vec<T>,
    /// Sum of the weights before they are normalised.
    total: Vec<T>,
    sizes: Vec<(usize, usize)>,
    /// Weighted details of each level and the sum of the weights. The last level is the base.
    levels: Vec<(Vec<T>, Vec<T>)>,
}

impl<T: Real> DepthMapFusion<T> {
    pub fn new(width: usize, height: usize, config: &DepthMapConfig) -> Self {
        let mut sizes = vec![(width, height)];
        for _ in 1..config.pyramid_levels {
            let (w, h) = sizes[sizes.len() - 1];
            if w.min(h) < 2 {
                break;
            }
            sizes.push((w.div_ceil(2), h.div_ceil(2)));
        }
        let zeros = |n| vec![T::default(); n];
        Self {
            config: config.clone(),
            frames: 0,
            highest: vec![T::from_f64(f64::NEG_INFINITY); width * height],
            total: zeros(width * height),
            levels: sizes
                .iter()
                .map(|(w, h)| (zeros(w * h * CHANNELS), zeros(w * h)))
                .collect(),
            sizes,
        }
    }

    /// Takes the sharpness of a frame into account. All frames must be measured before the
    /// first one is blended.
    pub fn measure(&mut self, image: &Image) {
        let energy = self.energy(image);
        self.frames += 1;
        let weight = Weight::new(&self.config);
        self.highest
            .par_chunks_mut(BLOCK)
            .zip(self.total.par_chunks_mut(BLOCK))
            .zip(energy.par_chunks(BLOCK))
            .for_each(|((highest, total), energy)| {
                for ((highest, total), &energy) in highest.iter_mut().zip(total).zip(energy) {
                    weight.add(highest, total, energy);
                }
            });
    }

    /// Adds a frame to the result. It must be the same image as for `measure`.
    pub fn blend(&mut self, image: &Image) {
        let mut energy = self.energy(image);
        let weight = Weight::new(&self.config);
        let equal = T::from_f64(1.0 / self.frames as f64);
        energy
            .par_chunks_mut(BLOCK)
            .zip(self.highest.par_chunks(BLOCK))
            .zip(self.total.par_chunks(BLOCK))
            .for_each(|((energy, highest), total)| {
                for ((energy, &highest), &total) in energy.iter_mut().zip(highest).zip(total) {
                    // Areas without any structure use all frames alike.
                    *energy = if total > T::default() {
                        weight.of(*energy, highest) / total
                    } else {
                        equal
                    };
                }
            });

        let (w, h) = self.sizes[0];
        let mut weights = energy;
        if self.config.pyramid_smooth_size > 1 {
            weights = window_gaussian(&weights, w, h, self.config.pyramid_smooth_size);
        }
        let mut current: Vec<T> = convert(image.data());
        let kernel = kernel();
        let last = self.levels.len() - 1;
        for (i, (blended, sum)) in self.levels.iter_mut().enumerate() {
            let (w, h) = self.sizes[i];
            let next = (i < last).then(|| {
                let next = reduce::<CHANNELS, _>(&current, w, h, &kernel);
                let coarse = expand::<CHANNELS, _>(&next, w, h, &kernel);
                current
                    .par_iter_mut()
                    .zip(coarse)
                    .with_min_len(BLOCK)
                    .for_each(|(value, coarse)| *value -= coarse);
                (next, reduce::<1, _>(&weights, w, h, &kernel))
            });
            blended
                .par_chunks_mut(BLOCK * CHANNELS)
                .zip(sum.par_chunks_mut(BLOCK))
                .zip(current.par_chunks(BLOCK * CHANNELS))
                .zip(weights.par_chunks(BLOCK))
                .for_each(|(((blended, sum), current), weights)| {
                    for (i, &weight) in weights.iter().enumerate() {
                        sum[i] += weight;
                        for c in 0..CHANNELS {
                            blended[CHANNELS * i + c] += weight * current[CHANNELS * i + c];
                        }
                    }
                });
            if let Some(next) = next {
                (current, weights) = next;
            }
        }
    }

    pub fn finish(mut self) -> Image {
        for (blended, sum) in &mut self.levels {
            blended
                .par_chunks_mut(CHANNELS)
                .zip(sum)
                .with_min_len(BLOCK)
                .filter(|(_, sum)| sum.to_f64() > NO_WEIGHT)
                .for_each(|(pixel, sum)| pixel.iter_mut().for_each(|v| *v = *v / *sum));
        }
        let kernel = kernel();
        let mut current = self.levels.pop().expect("there is at least one level").0;
        while let Some((mut detail, _)) = self.levels.pop() {
            let (w, h) = self.sizes[self.levels.len()];
            let coarse = expand::<CHANNELS, _>(&current, w, h, &kernel);
            detail
                .par_iter_mut()
                .zip(coarse)
                .with_min_len(BLOCK)
                .for_each(|(value, coarse)| *value += coarse);
            current = detail;
        }
        let (w, h) = self.sizes[0];
        let mut result: Vec<f32> = convert(&current);
        result
            .par_iter_mut()
            .for_each(|v| *v = v.clamp(0.0, MAX_VALUE));
        Image::from_data(w, h, result)
    }

    /// Local sharpness, never negative.
    fn energy(&self, image: &Image) -> Vec<T> {
        let (w, h) = self.sizes[0];
        assert_eq!((image.width(), image.height()), (w, h));
        let config = &self.config;
        let gray: Vec<T> = convert(&image.luminance());
        let sobel = || {
            let (slope, smooth) = ([-1.0, 0.0, 1.0], [1.0, 2.0, 1.0]);
            derivatives(&gray, w, h, &slope, &smooth)
        };
        let mut energy = match config.energy {
            Energy::Sobel => combine(sobel(), |x, y| x.abs() + y.abs()),
            Energy::Tenengrad => combine(sobel(), |x, y| {
                let sum = x * x + y * y;
                if sum > 5.0 { sum } else { 0.0 }
            }),
            Energy::Laplacian => {
                let (curve, smooth) = laplacian_kernels(config.kernel_size as usize);
                let blurred = window_gaussian(&gray, w, h, config.blur_size);
                combine(derivatives(&blurred, w, h, &curve, &smooth), |x, y| {
                    (x + y).abs()
                })
            }
            Energy::ModLaplacian => {
                let (curve, nothing) = ([1.0, -2.0, 1.0], [0.0, 1.0, 0.0]);
                combine(derivatives(&gray, w, h, &curve, &nothing), |x, y| {
                    x.abs() + y.abs()
                })
            }
            Energy::Variance => variance(&gray, w, h),
        };
        if config.energy_gauss_sigma > 0.0 {
            energy = gaussian::<1, _>(&energy, w, h, config.energy_gauss_sigma);
        }
        if config.energy_smooth_size > 0 {
            energy = bilateral(&energy, w, h, config);
        }
        energy
    }
}

/// How energy becomes weight. Raising normalised weights to a power and normalising again is
/// the same as raising the energy, or dividing the temperature.
struct Weight {
    map_type: MapType,
    power: f64,
    /// Zero if only the frame with the highest energy counts.
    temperature: f64,
}

impl Weight {
    fn new(config: &DepthMapConfig) -> Self {
        let hard = config.temperature < 1e-4;
        Self {
            map_type: config.map_type,
            power: config.weight_power,
            temperature: if hard {
                0.0
            } else {
                config.temperature / config.weight_power
            },
        }
    }

    /// Weight before it is divided by the sum over all frames.
    fn of<T: Real>(&self, energy: T, highest: T) -> T {
        match self.map_type {
            MapType::Average if self.power == 1.0 => energy,
            MapType::Average => T::from_f64(energy.to_f64().powf(self.power)),
            MapType::Max if self.temperature == 0.0 => {
                T::from_f64(f64::from(u8::from(energy == highest)))
            }
            MapType::Max => T::from_f64(self.decay(energy.to_f64() - highest.to_f64())),
        }
    }

    fn decay(&self, below: f64) -> f64 {
        (below / self.temperature).exp()
    }

    fn add<T: Real>(&self, highest: &mut T, total: &mut T, energy: T) {
        if self.map_type == MapType::Max && energy > *highest {
            // The sum so far refers to the old maximum.
            let share = if self.temperature == 0.0 || *total == T::default() {
                0.0
            } else {
                self.decay(highest.to_f64() - energy.to_f64())
            };
            *total = *total * T::from_f64(share);
            *highest = energy;
        }
        *total += self.of(energy, *highest);
    }
}

fn kernel<T: Real>() -> [T; 5] {
    [1.0, 4.0, 6.0, 4.0, 1.0].map(|v| T::from_f64(v / 16.0))
}

/// Gaussian that is as wide as OpenCV makes it for a window of `size` pixels.
fn window_gaussian<T: Real>(data: &[T], w: usize, h: usize, size: u32) -> Vec<T> {
    let radius = size as usize / 2;
    if radius == 0 {
        return data.to_vec();
    }
    let sigma = 0.3 * (radius as f64 - 1.0) + 0.8;
    let kernel = gaussian_kernel(sigma, radius);
    separable(data, w, h, &kernel, &kernel)
}

/// The filter `along` in x and in y direction, each with `across` in the other one.
fn derivatives<T: Real>(
    data: &[T],
    w: usize,
    h: usize,
    along: &[f64],
    across: &[f64],
) -> [Vec<T>; 2] {
    let (along, across): (Vec<T>, Vec<T>) = (convert(along), convert(across));
    [
        separable(data, w, h, &along, &across),
        separable(data, w, h, &across, &along),
    ]
}

fn combine<T: Real>([x, y]: [Vec<T>; 2], rule: impl Fn(f64, f64) -> f64 + Sync) -> Vec<T> {
    x.par_iter()
        .zip(&y)
        .with_min_len(BLOCK)
        .map(|(x, y)| T::from_f64(rule(x.to_f64(), y.to_f64())))
        .collect()
}

/// Second derivative and smoothing of a Laplacian with `size` taps, as in OpenCV.
fn laplacian_kernels(size: usize) -> (Vec<f64>, Vec<f64>) {
    let binomial = |n: usize| {
        let mut row = vec![1.0];
        for _ in 1..n {
            let shifted = std::iter::once(0.0).chain(row.iter().copied());
            row = shifted
                .zip(row.iter().copied().chain([0.0]))
                .map(|(a, b)| a + b)
                .collect();
        }
        row
    };
    if size == 1 {
        return (vec![1.0, -2.0, 1.0], vec![0.0, 1.0, 0.0]);
    }
    let part = binomial(size - 2);
    let mut curve = vec![0.0; size];
    for (i, v) in part.iter().enumerate() {
        curve[i] += v;
        curve[i + 1] -= 2.0 * v;
        curve[i + 2] += v;
    }
    (curve, binomial(size))
}

/// Applies `rule` to every pixel together with its neighbours up to `radius` away.
fn neighbourhood<T: Real>(
    data: &[T],
    w: usize,
    h: usize,
    radius: usize,
    rule: impl Fn(f64, &mut dyn Iterator<Item = (usize, f64)>) -> f64 + Sync,
) -> Vec<T> {
    let r = radius as isize;
    (0..w * h)
        .into_par_iter()
        .with_min_len(BLOCK)
        .map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let mut around = (-r..=r)
                .flat_map(|j| {
                    let row = mirror(y + j, h) * w;
                    (-r..=r).map(move |i| row + mirror(x + i, w))
                })
                .map(|k| data[k].to_f64())
                .enumerate();
            T::from_f64(rule(data[i].to_f64(), &mut around))
        })
        .collect()
}

/// Variance in 5 x 5 pixels. Differences to the centre keep single precision accurate.
fn variance<T: Real>(gray: &[T], w: usize, h: usize) -> Vec<T> {
    neighbourhood(gray, w, h, 2, |centre, around| {
        let (mut sum, mut squares) = (0.0, 0.0);
        for (_, value) in around {
            sum += value - centre;
            squares += (value - centre).powi(2);
        }
        (squares / 25.0 - (sum / 25.0).powi(2)).max(0.0)
    })
}

/// Smooths the energy, but not across jumps larger than `energy_sigma_color`.
fn bilateral<T: Real>(energy: &[T], w: usize, h: usize, config: &DepthMapConfig) -> Vec<T> {
    let radius = (config.energy_smooth_size as usize / 2).max(1);
    let side = 2 * radius + 1;
    let distance: Vec<f64> = (0..side * side)
        .map(|i| {
            let (x, y) = ((i % side) as f64, (i / side) as f64);
            let squared = (x - radius as f64).powi(2) + (y - radius as f64).powi(2);
            if squared > (radius * radius) as f64 {
                0.0
            } else {
                (-squared / (2.0 * config.energy_sigma_space.powi(2))).exp()
            }
        })
        .collect();
    let scale = -1.0 / (2.0 * config.energy_sigma_color.powi(2));
    neighbourhood(energy, w, h, radius, |centre, around| {
        let (mut sum, mut total) = (0.0, 0.0);
        for (i, value) in around {
            let weight = distance[i] * ((value - centre).powi(2) * scale).exp();
            sum += weight * value;
            total += weight;
        }
        sum / total
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::psnr;
    use crate::synth::{SynthConfig, generate};

    fn fuse<T: Real>(frames: &[Image], config: &DepthMapConfig) -> Image {
        let mut fusion = DepthMapFusion::<T>::new(frames[0].width(), frames[0].height(), config);
        frames.iter().for_each(|frame| fusion.measure(frame));
        frames.iter().for_each(|frame| fusion.blend(frame));
        fusion.finish()
    }

    #[test]
    fn a_single_frame_comes_back_unchanged() {
        let frame = Image::from_data(
            37,
            23,
            (0..37 * 23 * 3)
                .map(|i| (i * 7919 % 65536) as f32)
                .collect(),
        );
        let result = fuse::<f32>(std::slice::from_ref(&frame), &DepthMapConfig::default());
        assert!(psnr(&result, &frame, 0) > 100.0);
    }

    #[test]
    fn every_variant_is_sharper_than_any_frame() {
        let stack = generate(&SynthConfig {
            width: 201,
            height: 150,
            breathing: 0.0,
            shift: 0.0,
            rotation: 0.0,
            brightness: 0.0,
            noise: 0.0,
            ..Default::default()
        });
        let single = stack
            .frames
            .iter()
            .map(|frame| psnr(frame, &stack.sharp, 8))
            .fold(0.0, f64::max);
        let check = |name: &str, config: DepthMapConfig, gain: f64| {
            let result = fuse::<f32>(&stack.frames, &config);
            let quality = psnr(&result, &stack.sharp, 8);
            println!("{name}: {quality:.2} dB, Einzelbild {single:.2} dB");
            assert!(quality > single + gain, "{name}: {quality} {single}");
            result
        };
        // Smoothing makes up for pixels where the energy of the sharpest frame is zero.
        let smooth = DepthMapConfig {
            energy_gauss_sigma: 2.0,
            ..Default::default()
        };
        for energy in [
            Energy::Laplacian,
            Energy::ModLaplacian,
            Energy::Sobel,
            Energy::Tenengrad,
            Energy::Variance,
        ] {
            let config = DepthMapConfig {
                energy,
                ..smooth.clone()
            };
            check(&format!("{energy:?}"), config, 3.0);
        }
        check("Standard", DepthMapConfig::default(), 2.0);
        let average = DepthMapConfig {
            map_type: MapType::Average,
            weight_power: 3.0,
            ..smooth.clone()
        };
        check("Mittel", average, 1.0);
        let soft = DepthMapConfig {
            temperature: 50.0,
            pyramid_smooth_size: 5,
            energy_smooth_size: 5,
            ..smooth.clone()
        };
        check("weich", soft, 2.0);
        let single = check("einfach", smooth.clone(), 3.0);
        let double = fuse::<f64>(&stack.frames, &smooth);
        assert!(psnr(&single, &double, 0) > 60.0);
    }

    /// The running sums must equal weights computed from all energies at once.
    #[test]
    fn running_weights_match_their_definition() {
        let energies = [3.0f64, 9.0, 1.0, 9.0, 8.5];
        for (map_type, temperature, power) in [
            (MapType::Max, 0.0, 1.0),
            (MapType::Max, 2.0, 1.0),
            (MapType::Max, 2.0, 3.0),
            (MapType::Average, 0.0, 1.0),
            (MapType::Average, 0.0, 2.0),
        ] {
            let weight = Weight::new(&DepthMapConfig {
                map_type,
                temperature,
                weight_power: power,
                ..Default::default()
            });
            let (mut highest, mut total) = (f64::NEG_INFINITY, 0.0);
            for energy in energies {
                weight.add(&mut highest, &mut total, energy);
            }
            let plain = |energy: f64| match map_type {
                MapType::Average => energy,
                MapType::Max if temperature == 0.0 => f64::from(u8::from(energy == 9.0)),
                MapType::Max => ((energy - 9.0) / temperature).exp(),
            };
            let normaliser: f64 = energies.iter().map(|e| plain(*e).powf(power)).sum();
            for energy in energies {
                let expected = plain(energy).powf(power) / normaliser;
                let result = weight.of(energy, highest) / total;
                assert!((result - expected).abs() < 1e-12, "{map_type:?} {energy}");
            }
        }
    }

    #[test]
    fn laplacian_kernels_match_opencv() {
        assert_eq!(laplacian_kernels(3).0, [1.0, -2.0, 1.0]);
        let (curve, smooth) = laplacian_kernels(5);
        assert_eq!(curve, [1.0, 0.0, -2.0, 0.0, 1.0]);
        assert_eq!(smooth, [1.0, 4.0, 6.0, 4.0, 1.0]);
    }
}
