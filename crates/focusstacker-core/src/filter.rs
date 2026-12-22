//! Separable filters and resampling by whole factors. Data is interleaved with `C` channels.
//! Borders are mirrored without repeating the edge pixel (`BORDER_REFLECT_101` in OpenCV).

use rayon::prelude::*;

pub(crate) fn mirror(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let i = i.rem_euclid(period);
    i.min(period - i) as usize
}

/// Convolution with the odd, symmetric `kernel` in both directions.
pub fn convolve<const C: usize>(data: &[f32], w: usize, h: usize, kernel: &[f32]) -> Vec<f32> {
    sampled::<C>(data, w, h, kernel, 1)
}

/// Convolution that keeps every second row and column.
pub fn reduce<const C: usize>(data: &[f32], w: usize, h: usize, kernel: &[f32]) -> Vec<f32> {
    sampled::<C>(data, w, h, kernel, 2)
}

fn sampled<const C: usize>(
    data: &[f32],
    w: usize,
    h: usize,
    kernel: &[f32],
    step: usize,
) -> Vec<f32> {
    assert_eq!(data.len(), w * h * C);
    let radius = kernel.len() / 2;
    let (rw, rh) = (w.div_ceil(step), h.div_ceil(step));
    let mut result = vec![0.0; rw * rh * C];
    result.par_chunks_mut(rw * C).enumerate().for_each_init(
        || vec![0.0f32; (w + 2 * radius) * C],
        |padded, (row, out)| {
            let y = (row * step) as isize;
            let middle = radius * C..(radius + w) * C;
            padded[middle.clone()].fill(0.0);
            for (k, offset) in kernel.iter().zip(-(radius as isize)..) {
                let line = mirror(y + offset, h) * w * C;
                for (p, v) in padded[middle.clone()].iter_mut().zip(&data[line..]) {
                    *p += k * v;
                }
            }
            for i in 1..=radius {
                let left = (radius + mirror(-(i as isize), w)) * C;
                padded.copy_within(left..left + C, (radius - i) * C);
                let right = (radius + mirror((w - 1 + i) as isize, w)) * C;
                padded.copy_within(right..right + C, (radius + w - 1 + i) * C);
            }
            if step == 1 {
                out.fill(0.0);
                for (i, k) in kernel.iter().enumerate() {
                    for (o, v) in out.iter_mut().zip(&padded[i * C..]) {
                        *o += k * v;
                    }
                }
            } else {
                for (x, o) in out.as_chunks_mut::<C>().0.iter_mut().enumerate() {
                    let mut sum = [0.0; C];
                    for (k, p) in kernel.iter().zip(padded[x * step * C..].as_chunks::<C>().0) {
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
pub fn expand<const C: usize>(data: &[f32], w: usize, h: usize, kernel: &[f32; 5]) -> Vec<f32> {
    let (sw, sh) = (w.div_ceil(2), h.div_ceil(2));
    assert_eq!(data.len(), sw * sh * C);
    let (outer, inner, centre) = (2.0 * kernel[0], 2.0 * kernel[1], 2.0 * kernel[2]);
    let line = |y: usize| &data[y * sw * C..(y + 1) * sw * C];
    let mut result = vec![0.0; w * h * C];
    result.par_chunks_mut(w * C).enumerate().for_each_init(
        // One more pixel at each end.
        || vec![0.0f32; (sw + 2) * C],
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

pub fn gaussian<const C: usize>(data: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.0 {
        return data.to_vec();
    }
    convolve::<C>(
        data,
        w,
        h,
        &gaussian_kernel(sigma, (4.0 * sigma).ceil() as usize),
    )
}

pub(crate) fn gaussian_kernel(sigma: f64, radius: usize) -> Vec<f32> {
    let weights: Vec<f64> = (0..=2 * radius)
        .map(|i| (-(i as f64 - radius as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|k| (k / sum) as f32).collect()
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
            close(&convolve::<1>(&data, w, h, &KERNEL), &expected);
            let even: Vec<f32> = (0..w * h)
                .filter(|i| i % w % 2 == 0 && i / w % 2 == 0)
                .map(|i| expected[i])
                .collect();
            close(&reduce::<1>(&data, w, h, &KERNEL), &even);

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
            close(&expand::<1>(&small, w, h, &KERNEL), &expected);
        }
    }

    #[test]
    fn channels_stay_apart() {
        let (w, h) = (9, 7);
        let data = noise(w * h);
        let triple: Vec<f32> = data.iter().flat_map(|v| [*v, 2.0 * v, 0.0]).collect();
        let single = convolve::<1>(&data, w, h, &KERNEL);
        let result = convolve::<3>(&triple, w, h, &KERNEL);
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
