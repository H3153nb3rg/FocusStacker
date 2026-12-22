//! Shift between two images from the phase of their spectra. It works without features and over
//! long distances, but finds neither rotation nor scale.

use std::f64::consts::PI;

use opencv::core::{self, Mat, Scalar};
use opencv::prelude::*;

/// Shift from `a` to `b` for images of the same size, or none if there is no clear one.
pub fn shift(a: &[f32], b: &[f32], w: usize, h: usize) -> opencv::Result<Option<(f64, f64)>> {
    let (fa, fb) = (spectrum(a, w, h)?, spectrum(b, w, h)?);
    let mut cross = Mat::default();
    core::mul_spectrums(&fb, &fa, &mut cross, 0, true)?;
    // Only the phase counts, so that strong structures do not outweigh the others.
    for value in cross.data_typed_mut::<core::Vec2f>()? {
        let length = value[0].hypot(value[1]).max(f32::MIN_POSITIVE);
        value[0] /= length;
        value[1] /= length;
    }
    let mut correlation = Mat::default();
    let flags = core::DFT_INVERSE | core::DFT_REAL_OUTPUT | core::DFT_SCALE;
    core::dft(&cross, &mut correlation, flags, 0)?;
    let correlation = correlation.data_typed::<f32>()?;

    let (peak, height) = correlation
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("the image is not empty");
    // Unrelated images give noise with a spread of 1 / sqrt(pixels).
    if f64::from(*height) < CLEAR / (correlation.len() as f64).sqrt() {
        return Ok(None);
    }
    // The centre of gravity around the peak gives fractions of a pixel.
    let (px, py) = ((peak % w) as isize, (peak / w) as isize);
    let (mut sum, mut x, mut y) = (0.0, 0.0, 0.0);
    for j in -2..=2isize {
        for i in -2..=2isize {
            let row = (py + j).rem_euclid(h as isize) as usize;
            let column = (px + i).rem_euclid(w as isize) as usize;
            let value = f64::from(correlation[row * w + column].max(0.0));
            sum += value;
            x += value * i as f64;
            y += value * j as f64;
        }
    }
    let signed = |p: isize, n: usize| {
        if p > n as isize / 2 {
            p - n as isize
        } else {
            p
        }
    };
    Ok(Some((
        signed(px, w) as f64 + x / sum,
        signed(py, h) as f64 + y / sum,
    )))
}

/// Height of the peak above which it is no accident, as a multiple of the spread.
const CLEAR: f64 = 8.0;

fn spectrum(gray: &[f32], w: usize, h: usize) -> opencv::Result<Mat> {
    // Opposite edges do not fit together, fading them out avoids false lines in the spectrum.
    let window = |i: usize, n: usize| 0.5 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / n as f64).cos();
    let mut mat =
        Mat::new_rows_cols_with_default(h as i32, w as i32, core::CV_32F, Scalar::all(0.0))?;
    for (i, (out, v)) in mat
        .data_typed_mut::<f32>()?
        .iter_mut()
        .zip(gray)
        .enumerate()
    {
        *out = v * (window(i % w, w) * window(i / w, h)) as f32;
    }
    let mut result = Mat::default();
    core::dft(&mat, &mut result, core::DFT_COMPLEX_OUTPUT, 0)?;
    Ok(result)
}
