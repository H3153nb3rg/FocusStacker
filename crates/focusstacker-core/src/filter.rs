//! Separable filters and resampling by whole factors. Data is interleaved with `C` channels.
//! Borders are mirrored without repeating the edge pixel (`BORDER_REFLECT_101` in OpenCV).

use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, Mul, Sub, SubAssign};

use rayon::prelude::*;

/// Accuracy of the arithmetic: `f32` or `f64`.
pub trait Real:
    Copy
    + Default
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + AddAssign
    + SubAssign
    + Sum
{
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;

    fn zero_or_more(self) -> Self {
        if self > Self::default() {
            self
        } else {
            Self::default()
        }
    }
}

impl Real for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn to_f64(self) -> f64 {
        self.into()
    }
}

impl Real for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }
}

/// The values with another accuracy.
pub(crate) fn convert<A: Real, B: Real>(data: &[A]) -> Vec<B> {
    data.par_iter()
        .with_min_len(4096)
        .map(|v| B::from_f64(v.to_f64()))
        .collect()
}

pub(crate) fn mirror(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let i = i.rem_euclid(period);
    i.min(period - i) as usize
}

/// Convolution with the odd, symmetric `kernel` in both directions.
pub fn convolve<const C: usize, T: Real>(data: &[T], w: usize, h: usize, kernel: &[T]) -> Vec<T> {
    sampled::<C, T>(data, w, h, [kernel, kernel], 1)
}

/// Convolution of a single channel with different kernels of the same length for x and y.
pub fn separable<T: Real>(data: &[T], w: usize, h: usize, x: &[T], y: &[T]) -> Vec<T> {
    sampled::<1, T>(data, w, h, [x, y], 1)
}

/// Convolution that keeps every second row and column.
pub fn reduce<const C: usize, T: Real>(data: &[T], w: usize, h: usize, kernel: &[T]) -> Vec<T> {
    sampled::<C, T>(data, w, h, [kernel, kernel], 2)
}

fn sampled<const C: usize, T: Real>(
    data: &[T],
    w: usize,
    h: usize,
    [kernel, vertical]: [&[T]; 2],
    step: usize,
) -> Vec<T> {
    assert_eq!(data.len(), w * h * C);
    assert_eq!(kernel.len(), vertical.len());
    let radius = kernel.len() / 2;
    let (rw, rh) = (w.div_ceil(step), h.div_ceil(step));
    let mut result = vec![T::default(); rw * rh * C];
    result.par_chunks_mut(rw * C).enumerate().for_each_init(
        || vec![T::default(); (w + 2 * radius) * C],
        |padded, (row, out)| {
            let y = (row * step) as isize;
            let middle = radius * C..(radius + w) * C;
            padded[middle.clone()].fill(T::default());
            for (&k, offset) in vertical.iter().zip(-(radius as isize)..) {
                let line = mirror(y + offset, h) * w * C;
                for (p, v) in padded[middle.clone()].iter_mut().zip(&data[line..]) {
                    *p += k * *v;
                }
            }
            for i in 1..=radius {
                let left = (radius + mirror(-(i as isize), w)) * C;
                padded.copy_within(left..left + C, (radius - i) * C);
                let right = (radius + mirror((w - 1 + i) as isize, w)) * C;
                padded.copy_within(right..right + C, (radius + w - 1 + i) * C);
            }
            if step == 1 {
                out.fill(T::default());
                for (i, &k) in kernel.iter().enumerate() {
                    for (o, v) in out.iter_mut().zip(&padded[i * C..]) {
                        *o += k * *v;
                    }
                }
            } else {
                for (x, o) in out.as_chunks_mut::<C>().0.iter_mut().enumerate() {
                    let mut sum = [T::default(); C];
                    for (&k, p) in kernel.iter().zip(padded[x * step * C..].as_chunks::<C>().0) {
                        for c in 0..C {
                            sum[c] += k * p[c];
                        }
                    }
                    *o = sum;
                }
            }
        },
    );
    result
}

/// Inverse of the size change of `reduce`: zeros between the pixels, then a convolution with four
/// times the 5-tap `kernel`, cut to `w` x `h`.
pub fn expand<const C: usize, T: Real>(data: &[T], w: usize, h: usize, kernel: &[T; 5]) -> Vec<T> {
    let (sw, sh) = (w.div_ceil(2), h.div_ceil(2));
    assert_eq!(data.len(), sw * sh * C);
    let [outer, inner, centre, ..] = kernel.map(|k| k + k);
    let line = |y: usize| &data[y * sw * C..(y + 1) * sw * C];
    let mut result = vec![T::default(); w * h * C];
    result.par_chunks_mut(w * C).enumerate().for_each_init(
        // One more pixel at each end.
        || vec![T::default(); (sw + 2) * C],
        |row, (y, out)| {
            let i = y / 2;
            let (here, next) = (line(i), line((i + 1).min(sh - 1)));
            let middle = &mut row[C..(sw + 1) * C];
            if y % 2 == 0 {
                let previous = line(if i == 0 { 1.min(sh - 1) } else { i - 1 });
                for (x, m) in middle.iter_mut().enumerate() {
                    *m = centre * here[x] + outer * (previous[x] + next[x]);
                }
            } else {
                for (x, m) in middle.iter_mut().enumerate() {
                    *m = inner * (here[x] + next[x]);
                }
            }
            let second = 1 + 1.min(sw - 1);
            row.copy_within(second * C..(second + 1) * C, 0);
            row.copy_within(sw * C..(sw + 1) * C, (sw + 1) * C);
            let row = row.as_chunks::<C>().0;
            for (x, o) in out.as_chunks_mut::<C>().0.iter_mut().enumerate() {
                let i = x / 2 + 1;
                for c in 0..C {
                    o[c] = if x % 2 == 0 {
                        centre * row[i][c] + outer * (row[i - 1][c] + row[i + 1][c])
                    } else {
                        inner * (row[i][c] + row[i + 1][c])
                    };
                }
            }
        },
    );
    result
}

pub fn gaussian<const C: usize, T: Real>(data: &[T], w: usize, h: usize, sigma: f64) -> Vec<T> {
    if sigma <= 0.0 {
        return data.to_vec();
    }
    convolve::<C, _>(
        data,
        w,
        h,
        &gaussian_kernel(sigma, (4.0 * sigma).ceil() as usize),
    )
}

pub(crate) fn gaussian_kernel<T: Real>(sigma: f64, radius: usize) -> Vec<T> {
    let weights: Vec<f64> = (0..=2 * radius)
        .map(|i| (-(i as f64 - radius as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|k| T::from_f64(k / sum)).collect()
}

/// Shrinks by the whole factor `step`: means of `step` x `step` blocks, or with `fast` single
/// pixels. Incomplete blocks at the right and lower edge are dropped.
pub fn subsample<const C: usize>(
    data: &[f32],
    w: usize,
    h: usize,
    step: usize,
    fast: bool,
) -> (Vec<f32>, usize, usize) {
    if step <= 1 {
        return (data.to_vec(), w, h);
    }
    let (rw, rh) = ((w / step).max(1), (h / step).max(1));
    let (bw, bh) = if fast {
        (1, 1)
    } else {
        (step.min(w), step.min(h))
    };
    let scale = 1.0 / (bw * bh) as f32;
    let mut result = vec![0.0; rw * rh * C];
    result
        .par_chunks_mut(rw * C)
        .enumerate()
        .for_each(|(y, out)| {
            for line in 0..bh {
                let source = &data[(y * step + line) * w * C..];
                for (x, o) in out.as_chunks_mut::<C>().0.iter_mut().enumerate() {
                    for p in source[x * step * C..].as_chunks::<C>().0.iter().take(bw) {
                        for c in 0..C {
                            o[c] += p[c] * scale;
                        }
                    }
                }
            }
        });
    (result, rw, rh)
}

/// Position in the full image of a position in the image shrunk by `subsample`.
pub fn subsample_offset(step: usize, fast: bool) -> f64 {
    if fast { 0.0 } else { (step as f64 - 1.0) / 2.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KERNEL: [f32; 5] = [0.05, 0.25, 0.4, 0.25, 0.05];

    fn noise(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7919 + i * i * 31) % 1009) as f32)
            .collect()
    }

    /// The definition, without any shortcut.
    fn plain(data: &[f32], w: usize, h: usize, kernel: &[f32]) -> Vec<f32> {
        let r = kernel.len() as isize / 2;
        (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as isize, (i / w) as isize);
                let mut sum = 0.0;
                for (j, kj) in kernel.iter().zip(-r..).map(|(k, j)| (j, k)) {
                    for (i, ki) in kernel.iter().zip(-r..).map(|(k, i)| (i, k)) {
                        sum += kj * ki * data[mirror(y + j, h) * w + mirror(x + i, w)];
                    }
                }
                sum
            })
            .collect()
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 0.01, "{a} {b}");
        }
    }

    #[test]
    fn filters_match_their_definition() {
        for (w, h) in [(13, 8), (8, 13), (2, 3), (1, 5)] {
            let data = noise(w * h);
            let expected = plain(&data, w, h, &KERNEL);
            close(&convolve::<1, _>(&data, w, h, &KERNEL), &expected);
            let even: Vec<f32> = (0..w * h)
                .filter(|i| i % w % 2 == 0 && i / w % 2 == 0)
                .map(|i| expected[i])
                .collect();
            close(&reduce::<1, _>(&data, w, h, &KERNEL), &even);

            let (sw, sh) = (w.div_ceil(2), h.div_ceil(2));
            let small = noise(sw * sh);
            let mut sparse = vec![0.0; 4 * sw * sh];
            for (i, v) in small.iter().enumerate() {
                sparse[(i / sw * 2) * 2 * sw + i % sw * 2] = *v;
            }
            let full = plain(&sparse, 2 * sw, 2 * sh, &KERNEL);
            let expected: Vec<f32> = (0..w * h)
                .map(|i| 4.0 * full[i / w * 2 * sw + i % w])
                .collect();
            close(&expand::<1, _>(&small, w, h, &KERNEL), &expected);
        }
    }

    #[test]
    fn channels_stay_apart() {
        let (w, h) = (9, 7);
        let data = noise(w * h);
        let triple: Vec<f32> = data.iter().flat_map(|v| [*v, 2.0 * v, 0.0]).collect();
        let single = convolve::<1, _>(&data, w, h, &KERNEL);
        let result = convolve::<3, _>(&triple, w, h, &KERNEL);
        for (p, v) in result.as_chunks::<3>().0.iter().zip(single) {
            assert!((p[0] - v).abs() < 0.01 && (p[1] - 2.0 * v).abs() < 0.01 && p[2] == 0.0);
        }
    }

    #[test]
    fn subsampling_averages_blocks() {
        let data: Vec<f32> = (0..5 * 4).map(|v| v as f32).collect();
        let (small, w, h) = subsample::<1>(&data, 5, 4, 2, false);
        assert_eq!((w, h), (2, 2));
        assert_eq!(small, [3.0, 5.0, 13.0, 15.0]);
        assert_eq!(
            subsample::<1>(&data, 5, 4, 2, true).0,
            [0.0, 2.0, 10.0, 12.0]
        );
    }
}
