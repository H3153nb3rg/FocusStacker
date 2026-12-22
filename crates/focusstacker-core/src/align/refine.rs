//! Refines a transformation directly on the gray values, from coarse to fine.
//!
//! Features are only located to about a pixel, and in small or strongly defocused images they
//! are few. Here every pixel takes part: Gauss-Newton steps minimise the difference between the
//! warped frame and the target. Brightness and contrast are part of the fit, and pixels that do
//! not agree, for example at depth edges, lose weight.

use rayon::prelude::*;

use crate::config::Transform as Model;
use crate::filter::{convolve, gaussian, gaussian_kernel, reduce};
use crate::transform::Transform;

/// Eight entries of the matrix, contrast and brightness.
const UNKNOWNS: usize = 10;
const STEPS: usize = 15;
/// Movement of all corners together in pixels below which a level is finished.
const CONVERGED: f64 = 0.003;

pub struct Level {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) gray: Vec<f32>,
}

/// Local detail of a gray image at several sizes, each half as large as the one before.
///
/// Only detail tells where things are. The brightness of larger areas also changes with the
/// focus, because blurred highlights spread, and would pull the result away. Dividing by the
/// local contrast gives faint and strong structures the same say.
pub fn levels(gray: &[f32], width: usize, height: usize) -> Vec<Level> {
    const SMALLEST: usize = 24;
    let kernel = gaussian_kernel(1.0, 3);
    let detail = |gray: &[f32], width, height| {
        let area = gaussian::<1, _>(gray, width, height, AREA);
        let gray: Vec<f32> = gray.iter().zip(area).map(|(v, a)| v - a).collect();
        let squares: Vec<f32> = gray.iter().map(|v| v * v).collect();
        let variance = gaussian::<1, _>(&squares, width, height, AREA);
        let gray = gray
            .iter()
            .zip(variance)
            .map(|(v, s)| v / (s + NOISE * NOISE).sqrt())
            .collect();
        Level {
            width,
            height,
            gray,
        }
    };
    let (mut w, mut h) = (width, height);
    let mut smooth = convolve::<1, _>(gray, w, h, &kernel);
    let mut levels = vec![detail(&smooth, w, h)];
    while w.div_ceil(2).min(h.div_ceil(2)) >= SMALLEST {
        smooth = reduce::<1, _>(&smooth, w, h, &kernel);
        (w, h) = (w.div_ceil(2), h.div_ceil(2));
        levels.push(detail(&smooth, w, h));
    }
    levels
}

/// Width of the neighbourhood whose mean is removed, in pixels of the level.
const AREA: f64 = 4.0;
/// Contrast on the 16-bit scale below which detail counts less, because it is mostly noise.
const NOISE: f32 = 600.0;

/// Correlation of the target with the frame moved by `transform`, at the finest level.
pub fn correlation(frame: &[Level], target: &[Level], transform: &Transform) -> f64 {
    let [n, sf, st, sff, stt, sft] = moments(&frame[0], &target[0], &transform.inverse());
    let covariance = n * sft - sf * st;
    let result = covariance / ((n * sff - sf * sf) * (n * stt - st * st)).sqrt();
    if result.is_finite() { result } else { 0.0 }
}

/// Improves `start`, which maps the frame to the target. None if the images do not determine
/// the transformation.
pub fn refine(
    frame: &[Level],
    target: &[Level],
    start: &Transform,
    model: Model,
) -> Option<Transform> {
    // Internally the target is mapped to the frame: every target pixel then has one residual.
    let mut inverse = start.inverse();
    for level in (0..frame.len().min(target.len())).rev() {
        let scale = f64::from(1u32 << level);
        let mut local = inverse.enlarged(1.0 / scale, 0.0);
        // Movement of the corners in the previous step, None after a jump.
        let mut previous: Option<[f64; 8]> = None;
        for _ in 0..STEPS {
            let sums = accumulate(&frame[level], &target[level], &local);
            let next = sums.step(&local, model)?;
            let moved = movement(&local, &next, &target[level]);
            let ratio = previous.map_or(0.0, |previous| {
                product(&moved, &previous) / product(&previous, &previous)
            });
            // Noise makes every step too short by about the same factor. The steps still to
            // come then form a geometric series and can be taken at once.
            let rest = if (0.2..0.95).contains(&ratio) {
                ratio / (1.0 - ratio)
            } else {
                0.0
            };
            previous = (rest == 0.0).then_some(moved);
            local = beyond(&local, &next, rest);
            if product(&moved, &moved).sqrt() < CONVERGED {
                break;
            }
        }
        inverse = local.enlarged(scale, 0.0);
    }
    Some(inverse.inverse()).filter(|t| t.0.iter().all(|v| v.is_finite()))
}

fn movement(a: &Transform, b: &Transform, level: &Level) -> [f64; 8] {
    let (w, h) = (level.width as f64, level.height as f64);
    let mut result = [0.0; 8];
    let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)];
    for (pair, (x, y)) in result.chunks_mut(2).zip(corners) {
        let (p, q) = (a.apply(x, y), b.apply(x, y));
        pair.copy_from_slice(&[q.0 - p.0, q.1 - p.1]);
    }
    result
}

/// Continues the step from `a` to `b` by `rest` of its length.
fn beyond(a: &Transform, b: &Transform, rest: f64) -> Transform {
    Transform(std::array::from_fn(|i| {
        let (a, b) = (a.0[i] / a.0[8], b.0[i] / b.0[8]);
        b + rest * (b - a)
    }))
}

fn product(a: &[f64; 8], b: &[f64; 8]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Normal equations in coordinates that are centred and scaled for the sake of accuracy.
struct Sums {
    matrix: [[f64; UNKNOWNS]; UNKNOWNS],
    right: [f64; UNKNOWNS],
    normalise: Transform,
}

fn accumulate(frame: &Level, target: &Level, transform: &Transform) -> Sums {
    let (w, h) = (target.width, target.height);
    let size = w.max(h) as f64 / 2.0;
    let normalise = Transform::affine([
        1.0 / size,
        0.0,
        -(w as f64) / 2.0 / size,
        0.0,
        1.0 / size,
        -(h as f64) / 2.0 / size,
    ]);
    // From normalised target coordinates to frame pixels.
    let m = normalise.inverse().then(transform).0;

    // First the linear relation of the gray values and the spread around it.
    let [n, sf, st, sff, stt, sft] = moments(frame, target, transform);
    let variance = (stt / n - (st / n).powi(2)).max(1e-9);
    let covariance = sft / n - sf * st / n / n;
    let contrast = covariance / variance;
    let brightness = sf / n - contrast * st / n;
    let spread =
        (sff / n - (sf / n).powi(2) - contrast * covariance).max(0.0) + 1e-6 * variance + 1e-9;

    const PACKED: usize = UNKNOWNS * UNKNOWNS + UNKNOWNS;
    let packed = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut sum = [0.0; PACKED];
            for x in 0..w {
                let (px, py) = normalise.apply(x as f64, y as f64);
                let z = m[6] * px + m[7] * py + m[8];
                let u = (m[0] * px + m[1] * py + m[2]) / z;
                let v = (m[3] * px + m[4] * py + m[5]) / z;
                let Some((f, fx, fy)) = sample(frame, u, v) else {
                    continue;
                };
                let t = f64::from(target.gray[y * w + x]);
                let (fx, fy) = (f64::from(fx) / z, f64::from(fy) / z);
                let residual = f64::from(f) - contrast * t - brightness;
                let weight = 1.0 / (1.0 + residual * residual / spread);
                let warp = -(fx * u + fy * v);
                let row = [
                    fx * px,
                    fx * py,
                    fx,
                    fy * px,
                    fy * py,
                    fy,
                    warp * px,
                    warp * py,
                    -t,
                    -1.0,
                ];
                for i in 0..UNKNOWNS {
                    let scaled = weight * row[i];
                    for j in i..UNKNOWNS {
                        sum[i * UNKNOWNS + j] += scaled * row[j];
                    }
                    sum[UNKNOWNS * UNKNOWNS + i] -= scaled * residual;
                }
            }
            sum
        })
        .reduce(|| [0.0; PACKED], add);
    let mut matrix = [[0.0; UNKNOWNS]; UNKNOWNS];
    for i in 0..UNKNOWNS {
        for j in i..UNKNOWNS {
            matrix[i][j] = packed[i * UNKNOWNS + j];
            matrix[j][i] = matrix[i][j];
        }
    }
    Sums {
        matrix,
        right: std::array::from_fn(|i| packed[UNKNOWNS * UNKNOWNS + i]),
        normalise,
    }
}

/// Count, sums, sums of squares and sum of products of the frame and the target. `transform`
/// maps the target to the frame.
fn moments(frame: &Level, target: &Level, transform: &Transform) -> [f64; 6] {
    let (w, h) = (target.width, target.height);
    (0..h)
        .into_par_iter()
        .map(|y| {
            let mut sum = [0.0; 6];
            for x in 0..w {
                let (u, v) = transform.apply(x as f64, y as f64);
                if let Some((f, _, _)) = sample(frame, u, v) {
                    let t = f64::from(target.gray[y * w + x]);
                    let f = f64::from(f);
                    for (s, v) in sum.iter_mut().zip([1.0, f, t, f * f, t * t, f * t]) {
                        *s += v;
                    }
                }
            }
            sum
        })
        .reduce(|| [0.0; 6], add)
}

fn add<const N: usize>(mut a: [f64; N], b: [f64; N]) -> [f64; N] {
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
    a
}

/// Value and gradient, linearly interpolated. None outside the image.
fn sample(level: &Level, x: f64, y: f64) -> Option<(f32, f32, f32)> {
    let (w, h) = (level.width, level.height);
    // Room for the differences at all four neighbours. Also false for NaN.
    if !(x >= 1.0 && y >= 1.0 && x < w as f64 - 2.0 && y < h as f64 - 2.0) {
        return None;
    }
    let (ix, iy) = (x as usize, y as usize);
    let (tx, ty) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
    let i = iy * w + ix;
    let g = &level.gray;
    let mix = |at: &dyn Fn(usize) -> f32| {
        let top = at(i) + tx * (at(i + 1) - at(i));
        let bottom = at(i + w) + tx * (at(i + w + 1) - at(i + w));
        top + ty * (bottom - top)
    };
    Some((
        mix(&|i| g[i]),
        mix(&|i| (g[i + 1] - g[i - 1]) / 2.0),
        mix(&|i| (g[i + w] - g[i - w]) / 2.0),
    ))
}

impl Sums {
    fn step(&self, transform: &Transform, model: Model) -> Option<Transform> {
        // How the unknowns of the model act on the ten general ones.
        let basis: Vec<Vec<(usize, f64)>> = match model {
            Model::AlignRigid => vec![
                vec![(0, 1.0), (4, 1.0)],
                vec![(1, -1.0), (3, 1.0)],
                vec![(2, 1.0)],
                vec![(5, 1.0)],
                vec![(8, 1.0)],
                vec![(9, 1.0)],
            ],
            Model::AlignHomography => (0..UNKNOWNS).map(|i| vec![(i, 1.0)]).collect(),
        };
        let n = basis.len();
        let mut system: Vec<Vec<f64>> = (0..n)
            .map(|r| {
                (0..=n)
                    .map(|c| {
                        let mut sum = 0.0;
                        for (i, a) in &basis[r] {
                            if c == n {
                                sum += a * self.right[*i];
                            } else {
                                for (j, b) in &basis[c] {
                                    sum += a * b * self.matrix[*i][*j];
                                }
                            }
                        }
                        sum
                    })
                    .collect()
            })
            .collect();
        let solution = solve(&mut system)?;
        let mut m = self.normalise.inverse().then(transform).0;
        for (terms, value) in basis.iter().zip(solution) {
            for (i, a) in terms.iter().filter(|(i, _)| *i < 8) {
                m[*i] += a * value;
            }
        }
        Some(self.normalise.then(&Transform(m)))
    }
}

/// Gaussian elimination with pivoting on rows [A | b], after scaling to a unit diagonal.
fn solve(system: &mut [Vec<f64>]) -> Option<Vec<f64>> {
    let n = system.len();
    let scale: Vec<f64> = (0..n).map(|i| system[i][i].sqrt().recip()).collect();
    if !scale.iter().all(|s| s.is_finite()) {
        return None;
    }
    for i in 0..n {
        for j in 0..n {
            system[i][j] *= scale[i] * scale[j];
        }
        system[i][n] *= scale[i];
    }
    for column in 0..n {
        let pivot = (column..n).max_by(|a, b| {
            system[*a][column]
                .abs()
                .total_cmp(&system[*b][column].abs())
        })?;
        let size = system[pivot][column].abs();
        if size.is_nan() || size < 1e-10 {
            return None;
        }
        system.swap(column, pivot);
        for row in column + 1..n {
            let factor = system[row][column] / system[column][column];
            for k in column..=n {
                system[row][k] -= factor * system[column][k];
            }
        }
    }
    let mut result = vec![0.0; n];
    for row in (0..n).rev() {
        let known: f64 = (row + 1..n).map(|k| system[row][k] * result[k]).sum();
        result[row] = (system[row][n] - known) / system[row][row];
    }
    Some(result.iter().zip(scale).map(|(x, s)| x * s).collect())
}
