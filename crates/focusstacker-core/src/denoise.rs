//! Noise reduction with non-local means: every pixel becomes the mean of pixels whose
//! surroundings look alike. Follows `fastNlMeansDenoising` of OpenCV for 16-bit images.

use rayon::prelude::*;

use crate::filter::mirror;
use crate::image::{CHANNELS, Image};

const TEMPLATE: usize = 3;
const SEARCH: isize = 10;
const ROWS: usize = 64;
/// Smaller weights do not count.
const SMALLEST: f32 = 0.001;

/// `amount` is the difference on the 8-bit scale that still counts as noise.
pub fn denoise(image: &Image, amount: f64) -> Image {
    let (w, h) = (image.width(), image.height());
    // With a border the inner loops need no special cases.
    let border = TEMPLATE + SEARCH as usize;
    let (bw, bh) = (w + 2 * border, h + 2 * border);
    let mut padded = vec![0.0f32; bw * bh * CHANNELS];
    padded
        .par_chunks_mut(bw * CHANNELS)
        .enumerate()
        .for_each(|(y, row)| {
            let y = mirror(y as isize - border as isize, h);
            for (x, out) in row.as_chunks_mut::<CHANNELS>().0.iter_mut().enumerate() {
                *out = image.pixel(mirror(x as isize - border as isize, w), y);
            }
        });
    let padded = padded.as_chunks::<CHANNELS>().0;

    let strength = amount * 256.0;
    let pixels = ((2 * TEMPLATE + 1) * (2 * TEMPLATE + 1)) as f64;
    // Turns a squared sum over the template into the exponent of the weight.
    let scale = (-1.0 / (strength * strength * CHANNELS as f64 * pixels * pixels)) as f32;
    let lowest = SMALLEST.ln();

    let mut result = vec![0.0f32; w * h * CHANNELS];
    result
        .par_chunks_mut(ROWS * w * CHANNELS)
        .enumerate()
        .for_each(|(strip, out)| {
            let out = out.as_chunks_mut::<CHANNELS>().0;
            let rows = out.len() / w;
            let top = strip * ROWS + border;
            let columns = w + 2 * TEMPLATE;
            let mut differences = vec![0.0f32; columns * (rows + 2 * TEMPLATE)];
            let mut sums = vec![0.0f32; columns];
            let mut total = vec![0.0f32; w * rows];
            for dy in -SEARCH..=SEARCH {
                for dx in -SEARCH..=SEARCH {
                    for (y, line) in differences.chunks_mut(columns).enumerate() {
                        let here = (top - TEMPLATE + y) * bw + SEARCH as usize;
                        let there = (here as isize + dy * bw as isize + dx) as usize;
                        let pair = padded[here..].iter().zip(&padded[there..]);
                        for (d, (a, b)) in line.iter_mut().zip(pair) {
                            *d = (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
                        }
                    }
                    for y in 0..rows {
                        sums.fill(0.0);
                        for line in differences[y * columns..]
                            .chunks(columns)
                            .take(2 * TEMPLATE + 1)
                        {
                            sums.iter_mut().zip(line).for_each(|(s, d)| *s += d);
                        }
                        let there = ((top + y) as isize + dy) * bw as isize + border as isize + dx;
                        let source = &padded[there as usize..][..w];
                        let out = &mut out[y * w..(y + 1) * w];
                        let total = &mut total[y * w..(y + 1) * w];
                        for x in 0..w {
                            let distance: f32 = sums[x..x + 2 * TEMPLATE + 1].iter().sum();
                            let exponent = distance * distance * scale;
                            if exponent < lowest {
                                continue;
                            }
                            let weight = exponent.exp();
                            total[x] += weight;
                            for c in 0..CHANNELS {
                                out[x][c] += weight * source[x][c];
                            }
                        }
                    }
                }
            }
            // The pixel itself always has weight 1.
            for (pixel, total) in out.iter_mut().zip(total) {
                pixel.iter_mut().for_each(|v| *v /= total);
            }
        });
    Image::from_data(w, h, result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::psnr;

    #[test]
    fn noise_shrinks_and_edges_stay() {
        let clean = (0..150 * 100)
            .flat_map(|i| [if i % 150 < 75 { 10000.0 } else { 40000.0 }; 3])
            .collect();
        let clean = Image::from_data(150, 100, clean);
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(seed >> 8) as f32 / 16_777_216.0 - 0.5
        };
        let data = clean.data().iter().map(|v| v + 3000.0 * noise()).collect();
        let noisy = Image::from_data(150, 100, data);
        let result = denoise(&noisy, 8.0);
        let (before, after) = (psnr(&noisy, &clean, 4), psnr(&result, &clean, 4));
        println!("vorher {before:.2} dB, nachher {after:.2} dB");
        assert!(after > before + 10.0, "{before} {after}");
    }

    #[test]
    fn an_even_surface_stays_as_it_is() {
        let flat = Image::from_data(5, 90, vec![40000.0; 5 * 90 * 3]);
        assert!(psnr(&denoise(&flat, 3.0), &flat, 0) > 100.0);
    }
}
