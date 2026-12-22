//! Quality measures against a known sharp image and known transformations.

use crate::image::{Image, MAX_VALUE};
use crate::synth::Similarity;

/// Peak signal-to-noise ratio in dB, ignoring `margin` pixels at every edge.
pub fn psnr(a: &Image, b: &Image, margin: usize) -> f64 {
    let (w, h) = same_size(a, b, margin);
    let (mut sum, mut count) = (0.0, 0usize);
    for y in margin..h - margin {
        for x in margin..w - margin {
            for (p, q) in a.pixel(x, y).iter().zip(b.pixel(x, y)) {
                sum += f64::from(p - q).powi(2);
                count += 1;
            }
        }
    }
    10.0 * (f64::from(MAX_VALUE).powi(2) / (sum / count as f64)).log10()
}

/// Mean structural similarity of the luminance over 8 x 8 windows at every fourth position.
pub fn ssim(a: &Image, b: &Image, margin: usize) -> f64 {
    const WINDOW: usize = 8;
    let (w, h) = same_size(a, b, margin + WINDOW);
    let (la, lb) = (a.luminance(), b.luminance());
    let c1 = (0.01 * f64::from(MAX_VALUE)).powi(2);
    let c2 = (0.03 * f64::from(MAX_VALUE)).powi(2);
    let n = (WINDOW * WINDOW) as f64;
    let (mut total, mut count) = (0.0, 0usize);
    for y0 in (margin..=h - margin - WINDOW).step_by(4) {
        for x0 in (margin..=w - margin - WINDOW).step_by(4) {
            let (mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for y in y0..y0 + WINDOW {
                for x in x0..x0 + WINDOW {
                    let (p, q) = (f64::from(la[y * w + x]), f64::from(lb[y * w + x]));
                    sa += p;
                    sb += q;
                    saa += p * p;
                    sbb += q * q;
                    sab += p * q;
                }
            }
            let (ma, mb) = (sa / n, sb / n);
            let (va, vb) = (saa / n - ma * ma, sbb / n - mb * mb);
            let cov = sab / n - ma * mb;
            total += (2.0 * ma * mb + c1) * (2.0 * cov + c2)
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            count += 1;
        }
    }
    total / count as f64
}

/// Largest distance in pixels between two transformations at the image corners.
pub fn corner_error(a: &Similarity, b: &Similarity, width: usize, height: usize) -> f64 {
    let (w, h) = (width as f64 - 1.0, height as f64 - 1.0);
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
        .into_iter()
        .map(|(x, y)| {
            let (p, q) = (a.apply(x, y), b.apply(x, y));
            (p.0 - q.0).hypot(p.1 - q.1)
        })
        .fold(0.0, f64::max)
}

fn same_size(a: &Image, b: &Image, margin: usize) -> (usize, usize) {
    assert_eq!((a.width(), a.height()), (b.width(), b.height()));
    assert!(
        2 * margin < a.width().min(a.height()),
        "margin leaves no pixels"
    );
    (a.width(), a.height())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        let a = Image::from_data(32, 32, vec![1000.0; 32 * 32 * 3]);
        let b = Image::from_data(32, 32, vec![1000.0 + 655.35; 32 * 32 * 3]);
        // An error of 1 % of full scale is 40 dB.
        assert!((psnr(&a, &b, 2) - 40.0).abs() < 1e-3);
        assert_eq!(psnr(&a, &a, 0), f64::INFINITY);
        assert!((ssim(&a, &a, 0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn corner_error_of_a_shift() {
        let shift = Similarity {
            dx: 3.0,
            dy: 4.0,
            ..Similarity::IDENTITY
        };
        let error = corner_error(&Similarity::IDENTITY, &shift, 100, 50);
        assert!((error - 5.0).abs() < 1e-12);
    }
}
