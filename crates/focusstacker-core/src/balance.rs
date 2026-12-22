//! Matches the brightness of a frame to the reference frame.

use rayon::prelude::*;

use crate::config::{BalanceChannel, BalanceConfig, CorrectionMap};
use crate::filter::subsample;
use crate::image::{CHANNELS, Image, MAX_VALUE, gray};

const VALUES: usize = MAX_VALUE as usize + 1;

pub struct Balance {
    config: BalanceConfig,
    /// One histogram for each corrected channel.
    reference: Vec<Vec<u32>>,
}

impl Balance {
    pub fn new(reference: &Image, config: &BalanceConfig) -> Self {
        Self {
            config: config.clone(),
            reference: histograms(&measured(reference, config), config),
        }
    }

    /// The correction for a frame, from its shrunken version.
    pub(crate) fn curves(&self, small: &Small) -> Vec<Curve> {
        let interval = self.config.intensity_interval;
        let range = interval.min as usize..=match interval.max {
            -1 => VALUES - 1,
            max => max as usize,
        };
        histograms(small, &self.config)
            .iter()
            .zip(&self.reference)
            .map(|(histogram, reference)| {
                let part = |h: &[u32]| mean(h, range.clone(), |v| v);
                match self.config.corr_map {
                    CorrectionMap::Linear => match (part(reference), part(histogram)) {
                        (Some(wanted), Some(present)) if present > 0.0 => {
                            Curve::Factor((wanted / present) as f32)
                        }
                        _ => Curve::Factor(1.0),
                    },
                    CorrectionMap::Gamma => part(reference)
                        .and_then(|wanted| gamma(histogram, range.clone(), wanted))
                        .map_or(Curve::Factor(1.0), Curve::Power),
                    CorrectionMap::MatchHist => Curve::Table(matching_table(histogram, reference)),
                }
            })
            .collect()
    }

    pub fn apply(&self, image: &mut Image) {
        let curves = self.curves(&measured(image, &self.config));
        let space = Space::of(self.config.channel);
        image
            .data_mut()
            .as_chunks_mut::<CHANNELS>()
            .0
            .par_iter_mut()
            .with_min_len(4096)
            .for_each(|pixel| {
                if space == Space::Gray {
                    // One curve for all channels.
                    *pixel = pixel.map(|v| curves[0].apply(v));
                    return;
                }
                let mut values = space.of_rgb(*pixel);
                for (curve, channel) in curves.iter().zip(space.corrected()) {
                    values[*channel] = curve.apply(values[*channel]);
                }
                *pixel = space.to_rgb(values);
            });
    }
}

pub(crate) enum Curve {
    Factor(f32),
    /// Exponent for values between 0 and 1.
    Power(f32),
    Table(Vec<f32>),
}

impl Curve {
    pub(crate) fn apply(&self, value: f32) -> f32 {
        match self {
            Curve::Factor(factor) => value * factor,
            Curve::Power(exponent) => (value.max(0.0) / MAX_VALUE).powf(*exponent) * MAX_VALUE,
            Curve::Table(table) => {
                let value = value.clamp(0.0, MAX_VALUE);
                let i = (value as usize).min(VALUES - 2);
                table[i] + (value - i as f32) * (table[i + 1] - table[i])
            }
        }
    }
}

/// Shrunken image that the brightness is measured on.
pub(crate) struct Small {
    pub data: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

pub(crate) fn shrink_factor(width: usize, height: usize, config: &BalanceConfig) -> usize {
    match config.subsample {
        0 => 1 + (width as f64 * height as f64 / 1e6 / config.resolution_target) as usize,
        step => step as usize,
    }
}

fn measured(image: &Image, config: &BalanceConfig) -> Small {
    let (w, h) = (image.width(), image.height());
    let step = shrink_factor(w, h, config);
    let (data, width, height) =
        subsample::<CHANNELS>(image.data(), w, h, step, config.fast_subsampling);
    Small {
        data,
        width,
        height,
    }
}

fn histograms(small: &Small, config: &BalanceConfig) -> Vec<Vec<u32>> {
    let (w, h) = (small.width, small.height);
    let radius = w.min(h) as f64 * config.mask_size / 2.0;
    let space = Space::of(config.channel);
    let mut histograms = vec![vec![0u32; VALUES]; space.corrected().len()];
    for (i, pixel) in small.data.as_chunks::<CHANNELS>().0.iter().enumerate() {
        if config.mask_size > 0.0 {
            let (x, y) = (
                (i % w) as f64 - w as f64 / 2.0,
                (i / w) as f64 - h as f64 / 2.0,
            );
            if x.hypot(y) > radius {
                continue;
            }
        }
        let values = space.of_rgb(*pixel);
        for (histogram, channel) in histograms.iter_mut().zip(space.corrected()) {
            histogram[values[*channel].round().clamp(0.0, MAX_VALUE) as usize] += 1;
        }
    }
    histograms
}

/// Mean of `f(value)` over the values in `range`, or none without any pixel there.
fn mean(
    histogram: &[u32],
    range: std::ops::RangeInclusive<usize>,
    f: impl Fn(f64) -> f64,
) -> Option<f64> {
    let (mut sum, mut count) = (0.0, 0.0);
    for value in range {
        if histogram[value] > 0 {
            sum += f64::from(histogram[value]) * f(value as f64);
            count += f64::from(histogram[value]);
        }
    }
    (count > 0.0).then(|| sum / count)
}

/// Exponent that gives the histogram the mean value `wanted`, found by bisection. Gamma is
/// limited to 0.1 to 5 as in shinestacker.
fn gamma(histogram: &[u32], range: std::ops::RangeInclusive<usize>, wanted: f64) -> Option<f32> {
    let max = f64::from(MAX_VALUE);
    let (mut low, mut high) = (0.2f64, 10.0f64);
    for _ in 0..40 {
        let middle = (low * high).sqrt();
        let present = mean(histogram, range.clone(), |v| (v / max).powf(middle) * max)?;
        if present > wanted {
            low = middle;
        } else {
            high = middle;
        }
    }
    Some((low * high).sqrt() as f32)
}

/// Gives every value the reference value of the same rank. Outside the values that occur, the
/// table continues in a straight line to black and white.
fn matching_table(histogram: &[u32], reference: &[u32]) -> Vec<f32> {
    let total = |h: &[u32]| h.iter().map(|v| u64::from(*v)).sum::<u64>().max(1) as f64;
    let (own_total, other_total) = (total(histogram), total(reference));
    let mut points: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    let (mut rank, mut other_rank, mut other) = (0.0, 0.0, 0usize);
    for (value, count) in histogram.iter().enumerate() {
        if *count == 0 {
            continue;
        }
        let share = f64::from(*count) / own_total;
        // The middle rank of the pixels with this value.
        let wanted = rank + share / 2.0;
        rank += share;
        while other < VALUES - 1 && other_rank + f64::from(reference[other]) / other_total < wanted
        {
            other_rank += f64::from(reference[other]) / other_total;
            other += 1;
        }
        let inside = f64::from(reference[other]) / other_total;
        let position = if inside > 0.0 {
            (wanted - other_rank) / inside - 0.5
        } else {
            0.0
        };
        points.push((value as f64, (other as f64 + position).max(0.0)));
    }
    points.push((f64::from(MAX_VALUE) + 1.0, f64::from(MAX_VALUE) + 1.0));
    let mut table = Vec::with_capacity(VALUES);
    let mut next = 1;
    for value in 0..VALUES {
        let x = value as f64;
        while points[next].0 < x || points[next].0 == points[next - 1].0 {
            next += 1;
        }
        let ((x0, y0), (x1, y1)) = (points[next - 1], points[next]);
        table.push((y0 + (x - x0) / (x1 - x0) * (y1 - y0)) as f32);
    }
    table
}

/// Color space of the correction. All its channels use the 16-bit scale except hue and the two
/// color axes of Lab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Space {
    Gray,
    Rgb,
    Hsv,
    Hls,
    Lab,
}

impl Space {
    fn of(channel: BalanceChannel) -> Self {
        match channel {
            BalanceChannel::Lumi => Space::Gray,
            BalanceChannel::Rgb => Space::Rgb,
            BalanceChannel::Hsv => Space::Hsv,
            BalanceChannel::Hls => Space::Hls,
            BalanceChannel::Lab => Space::Lab,
        }
    }

    fn corrected(self) -> &'static [usize] {
        match self {
            Space::Gray | Space::Lab => &[0],
            Space::Rgb => &[0, 1, 2],
            Space::Hsv | Space::Hls => &[1, 2],
        }
    }

    fn of_rgb(self, rgb: [f32; 3]) -> [f32; 3] {
        let [r, g, b] = rgb;
        let (max, min) = (r.max(g).max(b), r.min(g).min(b));
        let chroma = max - min;
        let hue = if chroma <= 0.0 {
            0.0
        } else if max == r {
            ((g - b) / chroma).rem_euclid(6.0)
        } else if max == g {
            (b - r) / chroma + 2.0
        } else {
            (r - g) / chroma + 4.0
        };
        match self {
            Space::Gray => [gray(&rgb), 0.0, 0.0],
            Space::Rgb => rgb,
            Space::Hsv => {
                let saturation = if max > 0.0 { chroma / max } else { 0.0 };
                [hue, saturation * MAX_VALUE, max]
            }
            Space::Hls => {
                let light = (max + min) / 2.0;
                let room = MAX_VALUE - (2.0 * light - MAX_VALUE).abs();
                let saturation = if room > 0.0 { chroma / room } else { 0.0 };
                [hue, light, saturation * MAX_VALUE]
            }
            Space::Lab => {
                let [r, g, b] = rgb.map(|v| linear(v / MAX_VALUE));
                let x = (0.412453 * r + 0.35758 * g + 0.180423 * b) / WHITE_X;
                let y = 0.212671 * r + 0.71516 * g + 0.072169 * b;
                let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / WHITE_Z;
                let [x, y, z] = [x, y, z].map(lab_curve);
                [
                    (1.16 * y - 0.16) * MAX_VALUE,
                    500.0 * (x - y),
                    200.0 * (y - z),
                ]
            }
        }
    }

    fn to_rgb(self, values: [f32; 3]) -> [f32; 3] {
        let from_hue = |hue: f32, chroma: f32, min: f32| {
            let second = chroma * (1.0 - (hue % 2.0 - 1.0).abs());
            let (r, g, b) = match hue as u32 {
                0 => (chroma, second, 0.0),
                1 => (second, chroma, 0.0),
                2 => (0.0, chroma, second),
                3 => (0.0, second, chroma),
                4 => (second, 0.0, chroma),
                _ => (chroma, 0.0, second),
            };
            [r + min, g + min, b + min]
        };
        match self {
            Space::Gray => [values[0]; 3],
            Space::Rgb => values,
            Space::Hsv => {
                let [hue, saturation, max] = values;
                let chroma = (saturation / MAX_VALUE).min(1.0) * max;
                from_hue(hue, chroma, max - chroma)
            }
            Space::Hls => {
                let [hue, light, saturation] = values;
                let room = (MAX_VALUE - (2.0 * light - MAX_VALUE).abs()).max(0.0);
                let chroma = (saturation / MAX_VALUE).min(1.0) * room;
                from_hue(hue, chroma, light - chroma / 2.0)
            }
            Space::Lab => {
                let y = (values[0] / MAX_VALUE + 0.16) / 1.16;
                let (x, z) = (y + values[1] / 500.0, y - values[2] / 200.0);
                let [x, y, z] = [x, y, z].map(lab_curve_inverse);
                let (x, z) = (x * WHITE_X, z * WHITE_Z);
                [
                    3.240479 * x - 1.53715 * y - 0.498535 * z,
                    -0.969256 * x + 1.875991 * y + 0.041556 * z,
                    0.055648 * x - 0.204043 * y + 1.057311 * z,
                ]
                .map(|v| encoded(v) * MAX_VALUE)
            }
        }
    }
}

const WHITE_X: f32 = 0.950456;
const WHITE_Z: f32 = 1.088754;

fn linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn encoded(v: f32) -> f32 {
    if v <= 0.0031308 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

fn lab_curve(t: f32) -> f32 {
    if t > 0.008856 {
        t.cbrt()
    } else {
        7.787 * t + 16.0 / 116.0
    }
}

fn lab_curve_inverse(t: f32) -> f32 {
    if t > 0.206893 {
        t * t * t
    } else {
        (t - 16.0 / 116.0) / 7.787
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::IntensityInterval;
    use crate::synth::{SynthConfig, generate};

    fn scene() -> Image {
        generate(&SynthConfig {
            width: 160,
            height: 120,
            frames: 1,
            ..Default::default()
        })
        .sharp
    }

    fn changed(image: &Image, f: impl Fn(f32) -> f32) -> Image {
        let data = image.data().iter().map(|v| f(*v)).collect();
        Image::from_data(image.width(), image.height(), data)
    }

    fn mean_error(a: &Image, b: &Image) -> f64 {
        let sum: f64 = a
            .data()
            .iter()
            .zip(b.data())
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum();
        sum / a.data().len() as f64
    }

    #[test]
    fn color_spaces_are_reversible() {
        for channel in [
            BalanceChannel::Rgb,
            BalanceChannel::Hsv,
            BalanceChannel::Hls,
            BalanceChannel::Lab,
        ] {
            let space = Space::of(channel);
            for rgb in [
                [0.0, 0.0, 0.0],
                [65535.0, 65535.0, 65535.0],
                [60000.0, 100.0, 30000.0],
                [100.0, 60000.0, 30000.0],
                [30000.0, 100.0, 60000.0],
                [500.0, 400.0, 300.0],
                [1.0, 1.0, 2.0],
            ] {
                let back = space.to_rgb(space.of_rgb(rgb));
                for (a, b) in rgb.iter().zip(back) {
                    assert!((a - b).abs() < 30.0, "{space:?} {rgb:?} {back:?}");
                }
            }
        }
    }

    #[test]
    fn every_combination_removes_a_brightness_change() {
        let reference = scene();
        let darker = changed(&reference, |v| v * 0.9);
        let before = mean_error(&darker, &reference);
        for channel in [
            BalanceChannel::Lumi,
            BalanceChannel::Rgb,
            BalanceChannel::Hsv,
            BalanceChannel::Hls,
            BalanceChannel::Lab,
        ] {
            for (corr_map, share) in [
                (CorrectionMap::Linear, 0.12),
                (CorrectionMap::Gamma, 0.4),
                (CorrectionMap::MatchHist, 0.05),
            ] {
                let config = BalanceConfig {
                    channel,
                    corr_map,
                    ..Default::default()
                };
                let mut image = darker.clone();
                Balance::new(&reference, &config).apply(&mut image);
                let after = mean_error(&image, &reference);
                // Lab only corrects the lightness, the saturation stays as it was.
                let share = if channel == BalanceChannel::Lab {
                    share + 0.1
                } else {
                    share
                };
                assert!(
                    after < share * before,
                    "{channel:?} {corr_map:?}: {after} of {before}"
                );
            }
        }
    }

    #[test]
    fn gamma_changes_are_found_exactly() {
        let reference = scene();
        let other = changed(&reference, |v| (v / MAX_VALUE).powf(1.2) * MAX_VALUE);
        let config = BalanceConfig {
            corr_map: CorrectionMap::Gamma,
            channel: BalanceChannel::Rgb,
            ..Default::default()
        };
        let mut image = other.clone();
        Balance::new(&reference, &config).apply(&mut image);
        assert!(mean_error(&image, &reference) < 0.01 * mean_error(&other, &reference));
    }

    #[test]
    fn mask_and_interval_limit_the_measurement() {
        let reference = scene();
        // A bright corner must not influence the factor when the mask covers the centre only.
        let mut other = reference.clone();
        for y in 0..20 {
            for x in 0..20 {
                other.set_pixel(x, y, [MAX_VALUE; 3]);
            }
        }
        let run = |config: BalanceConfig| {
            let mut image = other.clone();
            Balance::new(&reference, &config).apply(&mut image);
            (image.pixel(80, 60)[0] / reference.pixel(80, 60)[0] - 1.0).abs()
        };
        assert!(run(BalanceConfig::default()) > 0.01);
        assert!(
            run(BalanceConfig {
                mask_size: 0.8,
                ..Default::default()
            }) < 1e-6
        );
        let below_white = IntensityInterval { min: 0, max: 65000 };
        assert!(
            run(BalanceConfig {
                intensity_interval: below_white,
                ..Default::default()
            }) < 0.01
        );
    }

    #[test]
    fn black_frames_stay_black() {
        let black = Image::new(16, 16);
        for corr_map in [
            CorrectionMap::Linear,
            CorrectionMap::Gamma,
            CorrectionMap::MatchHist,
        ] {
            let config = BalanceConfig {
                corr_map,
                ..Default::default()
            };
            let mut image = black.clone();
            Balance::new(&black, &config).apply(&mut image);
            assert!(image.data().iter().all(|v| v.abs() < 1.0), "{corr_map:?}");
        }
    }
}
