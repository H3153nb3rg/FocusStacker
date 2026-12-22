//! Robust transformation from point pairs, and the check whether it is plausible.

use opencv::calib3d;
use opencv::core::{Mat, Point2f, Vector};
use opencv::prelude::*;

use super::features::Pair;
use crate::config::{AlignConfig, AlignMethod, Refit, Transform as Model};
use crate::transform::Transform;

/// `step`: shrink factor of the coordinates, only used to report errors in full pixels.
pub fn fit(
    pairs: &[Pair],
    config: &AlignConfig,
    step: f64,
    warnings: &mut Vec<String>,
) -> Result<Transform, String> {
    let (mut transform, inliers) = robust(pairs, config).map_err(|e| e.to_string())?;
    if !transform.0.iter().all(|v| v.is_finite()) || transform == Transform([0.0; 9]) {
        return Err("keine Transformation gefunden".into());
    }
    if config.compute_rans_quality
        && let Some(message) = poor_quality(pairs, &inliers, &transform, config, step)
    {
        warnings.push(message);
    }
    if config.refit == Refit::Irls && config.transform == Model::AlignRigid {
        transform = refit(pairs, transform, config);
    }
    Ok(transform)
}

/// The transformation, all zero if there is none, and which pairs agree with it.
fn robust(pairs: &[Pair], config: &AlignConfig) -> opencv::Result<(Transform, Vec<bool>)> {
    let points = |select: fn(&Pair) -> [f32; 2]| -> Vector<Point2f> {
        pairs
            .iter()
            .map(|pair| {
                let [x, y] = select(pair);
                Point2f::new(x, y)
            })
            .collect()
    };
    let (from, to) = (points(|p| p.0), points(|p| p.1));
    let method = match config.align_method {
        AlignMethod::Ransac => calib3d::RANSAC,
        AlignMethod::Lmeds => calib3d::LMEDS,
    };
    let confidence = config.align_confidence / 100.0;
    let mut mask = Mat::default();
    let matrix = match config.transform {
        Model::AlignRigid => calib3d::estimate_affine_partial_2d(
            &from,
            &to,
            &mut mask,
            method,
            config.rans_threshold,
            config.max_iters as usize,
            confidence,
            config.refine_iters as usize,
        )?,
        Model::AlignHomography => {
            calib3d::find_homography(&from, &to, &mut mask, method, config.rans_threshold)?
        }
    };
    if matrix.empty() {
        return Ok((Transform([0.0; 9]), Vec::new()));
    }
    let values = matrix.data_typed::<f64>()?;
    let transform = match config.transform {
        Model::AlignRigid => Transform::affine(values.try_into().expect("2 x 3 matrix")),
        Model::AlignHomography => Transform(values.try_into().expect("3 x 3 matrix")),
    };
    let inliers = mask.data_typed::<u8>()?.iter().map(|v| *v != 0).collect();
    Ok((transform, inliers))
}

fn distance(transform: &Transform, (from, to): &Pair) -> f64 {
    let (x, y) = transform.apply(from[0].into(), from[1].into());
    (x - f64::from(to[0])).hypot(y - f64::from(to[1]))
}

fn poor_quality(
    pairs: &[Pair],
    inliers: &[bool],
    transform: &Transform,
    config: &AlignConfig,
    step: f64,
) -> Option<String> {
    let errors: Vec<f64> = pairs
        .iter()
        .zip(inliers)
        .filter(|(_, inlier)| **inlier)
        .map(|(pair, _)| distance(transform, pair) * step)
        .collect();
    let count = errors.len() as f64;
    let share = count / pairs.len() as f64;
    let average = errors.iter().sum::<f64>() / count / count.sqrt();
    let largest = errors.iter().copied().fold(0.0, f64::max);
    let good = share > config.rans_inlier_fraction_threshold
        && average < config.rans_avg_error_threshold
        && largest < config.rans_max_error_threshold;
    (!good).then(|| {
        format!(
            "schwache Ausrichtung: {:.0} % passende Treffer, Fehler {average:.2} px, höchstens {largest:.1} px",
            100.0 * share
        )
    })
}

/// Iteratively reweighted least squares with Tukey weights. Keeps the original transformation
/// if there are too few pairs or the result moves further than the RANSAC threshold.
fn refit(pairs: &[Pair], start: Transform, config: &AlignConfig) -> Transform {
    const MIN_PAIRS: usize = 10;
    let mut current = start;
    for _ in 0..10 {
        let weights: Vec<f64> = pairs
            .iter()
            .map(|pair| {
                let u = distance(&current, pair) / config.refit_threshold;
                (1.0 - u * u).max(0.0).powi(2) * f64::from(u8::from(u < 1.0))
            })
            .collect();
        if weights.iter().filter(|w| **w > 0.0).count() < MIN_PAIRS {
            return start;
        }
        let Some(next) = weighted_similarity(pairs, &weights) else {
            return start;
        };
        let converged = next
            .0
            .iter()
            .zip(current.0)
            .all(|(a, b)| (a - b).abs() < 1e-9);
        current = next;
        if converged {
            break;
        }
    }
    let moved = pairs
        .iter()
        .map(|(from, _)| {
            let (a, b) = (
                start.apply(from[0].into(), from[1].into()),
                current.apply(from[0].into(), from[1].into()),
            );
            (a.0 - b.0).hypot(a.1 - b.1)
        })
        .fold(0.0, f64::max);
    if moved > config.rans_threshold {
        start
    } else {
        current
    }
}

fn weighted_similarity(pairs: &[Pair], weights: &[f64]) -> Option<Transform> {
    let total: f64 = weights.iter().sum();
    let mut mean = [0.0; 4];
    let values = |(from, to): &Pair| [from[0], from[1], to[0], to[1]].map(f64::from);
    for (pair, w) in pairs.iter().zip(weights) {
        for (m, v) in mean.iter_mut().zip(values(pair)) {
            *m += w * v / total;
        }
    }
    let (mut spread, mut a, mut b) = (0.0, 0.0, 0.0);
    for (pair, w) in pairs.iter().zip(weights) {
        let v = values(pair);
        let [x, y, u, v] = std::array::from_fn(|i| v[i] - mean[i]);
        spread += w * (x * x + y * y);
        a += w * (x * u + y * v);
        b += w * (x * v - y * u);
    }
    if spread <= 1e-9 * total {
        return None;
    }
    let (a, b) = (a / spread, b / spread);
    let result = Transform::affine([
        a,
        -b,
        mean[2] - a * mean[0] + b * mean[1],
        b,
        a,
        mean[3] - b * mean[0] - a * mean[1],
    ]);
    result.0.iter().all(|v| v.is_finite()).then_some(result)
}

/// Limits as in shinestacker. They apply to one step between neighbours, not to the sum over
/// the stack, so that long stacks with strong focus breathing remain possible.
pub fn check(
    transform: &Transform,
    width: usize,
    height: usize,
    model: Model,
) -> Result<(), String> {
    let (w, h) = (width as f64, height as f64);
    let mut reasons = Vec::new();
    match model {
        Model::AlignRigid => {
            let m = &transform.0;
            let (scale, rotation) = (m[0].hypot(m[3]), m[3].atan2(m[0]).to_degrees());
            if rotation.abs() > 10.0 {
                reasons.push(format!("Drehung {rotation:.1}°"));
            }
            if !(0.9..=1.1).contains(&scale) {
                reasons.push(format!("Skalierung {scale:.2}"));
            }
            // The shift of the image centre: the last column alone also contains the effect of
            // rotation and scale about the corner.
            let (x, y) = transform.apply(w / 2.0, h / 2.0);
            let (dx, dy) = (x - w / 2.0, y - h / 2.0);
            if dx.abs() > 0.1 * w || dy.abs() > 0.1 * h {
                reasons.push(format!("Verschiebung {dx:.0}, {dy:.0} px"));
            }
        }
        Model::AlignHomography => {
            let corners =
                [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].map(|(x, y)| transform.apply(x, y));
            let area: f64 = (0..4)
                .map(|i| {
                    let (a, b) = (corners[i], corners[(i + 1) % 4]);
                    (a.0 * b.1 - b.0 * a.1) / 2.0
                })
                .sum();
            let ratio = area / (w * h);
            if !(1.0 / 1.5..=1.5).contains(&ratio) {
                reasons.push(format!("Flächenänderung {ratio:.2}"));
            }
            let skew = (0..4)
                .map(|i| {
                    let (p, q, r) = (corners[(i + 3) % 4], corners[i], corners[(i + 1) % 4]);
                    let (u, v) = ((p.0 - q.0, p.1 - q.1), (r.0 - q.0, r.1 - q.1));
                    let cos = (u.0 * v.0 + u.1 * v.1) / (u.0.hypot(u.1) * v.0.hypot(v.1));
                    (cos.acos().to_degrees() - 90.0).abs()
                })
                .fold(0.0, f64::max);
            if skew.is_nan() || skew > 10.0 {
                reasons.push(format!("Verzerrung {skew:.1}°"));
            }
        }
    }
    if reasons.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "unplausible Transformation ({})",
            reasons.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::Similarity;

    #[test]
    fn refit_ignores_wrong_pairs() {
        let truth = Transform::from(Similarity::about(100.0, 80.0, 1.01, 0.01, 4.0, -3.0));
        let mut pairs: Vec<Pair> = (0..60)
            .map(|i| {
                let (x, y) = ((i * 37 % 200) as f64, (i * 53 % 160) as f64);
                let (u, v) = truth.apply(x, y);
                ([x as f32, y as f32], [u as f32, v as f32])
            })
            .collect();
        for pair in pairs.iter_mut().step_by(6) {
            pair.1[0] += 40.0;
        }
        let start = truth.then(&Transform::affine([1.0, 0.0, 0.5, 0.0, 1.0, 0.3]));
        let found = refit(&pairs, start, &AlignConfig::default());
        for pair in pairs.iter().skip(1).take(5) {
            assert!(distance(&found, pair) < 1e-3);
        }
    }

    #[test]
    fn implausible_transformations_are_rejected() {
        let check = |t: Transform, model| check(&t, 1000, 800, model).is_ok();
        for model in [Model::AlignRigid, Model::AlignHomography] {
            assert!(check(Transform::IDENTITY, model));
            let doubled = Transform::affine([2.0, 0.0, 0.0, 0.0, 2.0, 0.0]);
            assert!(!check(doubled, model));
        }
        let shift = Transform::affine([1.0, 0.0, 150.0, 0.0, 1.0, 0.0]);
        assert!(!check(shift, Model::AlignRigid));
        let mirrored = Transform::affine([-1.0, 0.0, 1000.0, 0.0, 1.0, 0.0]);
        assert!(!check(mirrored, Model::AlignHomography));
        let skewed = Transform([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 4e-4, 0.0, 1.0]);
        assert!(!check(skewed, Model::AlignHomography));
    }
}
