//! Finds the transformation that maps one frame onto another: first from matching features, then
//! refined on the gray values themselves.

mod features;
mod fit;
mod phase;
mod refine;

use std::collections::HashMap;

use rayon::prelude::*;

use crate::config::{AlignConfig, Descriptor, Detector, MatchMethod, Transform as Model};
use crate::filter::{subsample, subsample_offset};
use crate::image::Image;
use crate::timing::Times;
use crate::transform::Transform;
use features::Features;
use refine::Level;

/// Method and shrink factor of a feature search.
type Search = (Detector, Descriptor, u32);

/// Gray version of a frame together with the features found so far, because every frame is
/// compared twice: with its predecessor and with its successor.
pub struct Outline {
    gray: Vec<f32>,
    width: usize,
    height: usize,
    features: HashMap<Search, Features>,
    levels: Option<Vec<Level>>,
}

impl Outline {
    pub fn new(image: &Image) -> Self {
        Self {
            gray: image.luminance(),
            width: image.width(),
            height: image.height(),
            features: HashMap::new(),
            levels: None,
        }
    }

    fn features(&mut self, search: Search, fast: bool) -> Result<&Features, String> {
        if !self.features.contains_key(&search) {
            let (detector, descriptor, step) = search;
            let (gray, w, h) =
                subsample::<1>(&self.gray, self.width, self.height, step as usize, fast);
            let bytes: Vec<u8> = gray
                .par_iter()
                .with_min_len(4096)
                .map(|v| (v / 257.0).round().clamp(0.0, 255.0) as u8)
                .collect();
            let found = Features::find(&bytes, w, h, detector, descriptor)?;
            self.features.insert(search, found);
        }
        Ok(&self.features[&search])
    }

    fn levels(&mut self, step: u32) -> &[Level] {
        self.levels.get_or_insert_with(|| {
            let (gray, w, h) =
                subsample::<1>(&self.gray, self.width, self.height, step as usize, false);
            refine::levels(&gray, w, h)
        })
    }
}

#[derive(Debug, Clone)]
pub struct Alignment {
    /// Maps positions in the frame to positions in the target.
    pub transform: Transform,
    pub matches: usize,
    pub warnings: Vec<String>,
}

pub fn align(
    frame: &mut Outline,
    target: &mut Outline,
    config: &AlignConfig,
    times: &Times,
) -> Result<Alignment, String> {
    let mut warnings = Vec::new();
    let mut from_features = times.measure("Merkmale suchen", || {
        by_features(frame, target, config, &mut warnings)
    });
    if from_features.is_none() && config.phase_corr_fallback {
        match by_phase(frame, target, config) {
            Ok(transform) => {
                warnings.clear();
                warnings.push("über Phasenkorrelation ausgerichtet, bitte prüfen".into());
                from_features = Some((transform, 0));
            }
            Err(reason) => warnings.push(reason),
        }
    }
    if !config.direct_refine {
        return match from_features {
            Some((transform, matches)) => Ok(Alignment {
                transform,
                matches,
                warnings,
            }),
            None => Err(warnings.join("; ")),
        };
    }

    // Without features a small movement can still be found from the gray values alone.
    let matches = from_features.map_or(0, |(_, matches)| matches);
    let start = from_features.map_or(Transform::IDENTITY, |(transform, _)| transform);
    let step = automatic_subsample(frame.width, frame.height, config);
    let (scale, offset) = (f64::from(step), subsample_offset(step as usize, false));
    let small = start.enlarged(1.0 / scale, -offset / scale);
    let (before, refined) = times.measure("Ausrichtung verfeinern", || {
        let (a, b) = (frame.levels(step), target.levels(step));
        let refined = refine::refine(a, b, &small, config.transform).map(|small| {
            (
                small.enlarged(scale, offset),
                refine::correlation(a, b, &small),
            )
        });
        (refine::correlation(a, b, &small), refined)
    });
    let refined = refined.filter(|(transform, _)| {
        fit::check(transform, frame.width, frame.height, config.transform).is_ok()
    });
    match (refined, from_features) {
        (Some((transform, after)), Some(_)) if after >= before => Ok(Alignment {
            transform,
            matches,
            warnings,
        }),
        (_, Some(_)) => {
            warnings.push("Verfeinerung ohne Erfolg, die erste Schätzung bleibt".into());
            Ok(Alignment {
                transform: start,
                matches,
                warnings,
            })
        }
        (Some((transform, after)), None) if after >= before && after > WITHOUT_FEATURES => {
            Ok(Alignment {
                transform,
                matches,
                warnings,
            })
        }
        _ => Err(warnings.join("; ")),
    }
}

/// Correlation of the local detail that an alignment must reach if no features confirm it.
/// Neighbours in real stacks reach 0.4 to 0.8, unrelated images stay near 0.
const WITHOUT_FEATURES: f64 = 0.3;

/// Tries the configured method at reduced size, then at full size, then SIFT instead of ORB.
fn by_features(
    frame: &mut Outline,
    target: &mut Outline,
    config: &AlignConfig,
    warnings: &mut Vec<String>,
) -> Option<(Transform, usize)> {
    let mut methods = vec![(config.detector, config.descriptor, config.match_method)];
    if config.detector == Detector::Orb || config.descriptor == Descriptor::Orb {
        methods.push((Detector::Sift, Descriptor::Sift, MatchMethod::Knn));
    }
    let step = automatic_subsample(frame.width, frame.height, config);
    let mut failures = Vec::new();
    for method in methods {
        let mut notes = Vec::new();
        match align_with(frame, target, config, method, step, &mut notes) {
            // That an earlier method failed has no consequence for the result.
            Ok(found) => {
                warnings.append(&mut notes);
                return Some(found);
            }
            Err(reason) => failures.push(format!("{:?}: {reason}", method.0)),
        }
    }
    warnings.append(&mut failures);
    None
}

fn by_phase(
    frame: &mut Outline,
    target: &mut Outline,
    config: &AlignConfig,
) -> Result<Transform, String> {
    let step = automatic_subsample(frame.width, frame.height, config);
    let (a, b) = (&frame.levels(step)[0], &target.levels(step)[0]);
    let (x, y) = phase::shift(&a.gray, &b.gray, a.width, a.height)
        .map_err(|e| e.to_string())?
        .ok_or("Phasenkorrelation: keine eindeutige Verschiebung")?;
    let small = Transform::affine([1.0, 0.0, x, 0.0, 1.0, y]);
    let transform = small.enlarged(f64::from(step), subsample_offset(step as usize, false));
    fit::check(&transform, frame.width, frame.height, config.transform)?;
    Ok(transform)
}

fn automatic_subsample(width: usize, height: usize, config: &AlignConfig) -> u32 {
    if config.subsample > 0 {
        return config.subsample;
    }
    let megapixels = width as f64 * height as f64 / 1e6;
    (1.0 + (megapixels / config.resolution_target).floor()).sqrt() as u32
}

fn align_with(
    frame: &mut Outline,
    target: &mut Outline,
    config: &AlignConfig,
    (detector, descriptor, method): (Detector, Descriptor, MatchMethod),
    mut step: u32,
    warnings: &mut Vec<String>,
) -> Result<(Transform, usize), String> {
    let fast = config.fast_subsampling;
    let needed = config.min_good_matches.max(match config.transform {
        Model::AlignRigid => 3,
        Model::AlignHomography => 4,
    }) as usize;
    let pairs = loop {
        let search = (detector, descriptor, step);
        let pairs = features::matches(
            frame.features(search, fast)?,
            target.features(search, fast)?,
            method,
            config,
        )?;
        if pairs.len() >= needed {
            break pairs;
        }
        if step == 1 {
            return Err(format!("nur {} von {needed} Treffern", pairs.len()));
        }
        step = 1;
    };
    let small = fit::fit(&pairs, config, f64::from(step), warnings)?;
    let transform = small.enlarged(f64::from(step), subsample_offset(step as usize, fast));
    fit::check(&transform, frame.width, frame.height, config.transform)?;
    Ok((transform, pairs.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::corner_error;
    use crate::synth::{SynthConfig, generate};

    fn worst_error(config: &AlignConfig, synth: &SynthConfig) -> f64 {
        let stack = generate(synth);
        let mut outlines: Vec<Outline> = stack.frames.iter().map(Outline::new).collect();
        let mut worst = 0.0f64;
        for i in 1..outlines.len() {
            let (before, after) = outlines.split_at_mut(i);
            let found =
                align(&mut after[0], &mut before[i - 1], config, &Times::default()).unwrap();
            let expected = Transform::from(stack.transforms[i])
                .inverse()
                .then(&stack.transforms[i - 1].into());
            worst = worst.max(corner_error(
                &found.transform,
                &expected,
                synth.width,
                synth.height,
            ));
        }
        worst
    }

    #[test]
    fn every_method_finds_the_known_transformation() {
        let synth = SynthConfig {
            frames: 9,
            ..Default::default()
        };
        for (detector, descriptor, match_method) in [
            (Detector::Orb, Descriptor::Orb, MatchMethod::NormHamming),
            (Detector::Sift, Descriptor::Sift, MatchMethod::Knn),
            (Detector::Akaze, Descriptor::Akaze, MatchMethod::NormHamming),
            (Detector::Brisk, Descriptor::Brisk, MatchMethod::NormHamming),
            (Detector::Surf, Descriptor::Orb, MatchMethod::NormHamming),
        ] {
            let config = AlignConfig {
                detector,
                descriptor,
                match_method,
                ..Default::default()
            };
            let error = worst_error(&config, &synth);
            assert!(error < 0.25, "{detector:?}/{descriptor:?}: {error}");
        }
        for (transform, subsample, limit) in [
            (Model::AlignRigid, 2, 0.25),
            (Model::AlignHomography, 0, 0.5),
        ] {
            let config = AlignConfig {
                transform,
                subsample,
                ..Default::default()
            };
            let error = worst_error(&config, &synth);
            assert!(error < limit, "{transform:?} 1/{subsample}: {error}");
        }
    }

    #[test]
    fn phase_correlation_finds_large_shifts() {
        let stack = generate(&SynthConfig {
            width: 700,
            height: 500,
            frames: 1,
            noise: 0.0,
            ..Default::default()
        });
        let cut = |x0: usize, y0: usize| {
            let data = (0..400 * 300)
                .flat_map(|i| stack.sharp.pixel(x0 + i % 400, y0 + i / 400))
                .collect();
            Image::from_data(400, 300, data)
        };
        let config = AlignConfig {
            // More than there can be: features always fail.
            min_good_matches: 1_000_000,
            phase_corr_fallback: true,
            ..Default::default()
        };
        for direct_refine in [false, true] {
            let config = AlignConfig {
                direct_refine,
                ..config.clone()
            };
            let mut frame = Outline::new(&cut(100, 80));
            let found = align(
                &mut frame,
                &mut Outline::new(&cut(125, 65)),
                &config,
                &Times::default(),
            )
            .unwrap();
            let (x, y) = found.transform.apply(200.0, 150.0);
            assert!(
                (x - 175.0).abs() < 0.5 && (y - 165.0).abs() < 0.5,
                "{x} {y}"
            );
        }
        let flat = Image::from_data(400, 300, vec![9000.0; 400 * 300 * 3]);
        let mut target = Outline::new(&flat);
        assert!(
            align(
                &mut Outline::new(&cut(100, 80)),
                &mut target,
                &config,
                &Times::default()
            )
            .is_err()
        );
    }

    #[test]
    fn images_without_structure_are_an_error() {
        let flat = Image::from_data(200, 100, vec![9000.0; 200 * 100 * 3]);
        let config = AlignConfig::default();
        let error = align(
            &mut Outline::new(&flat),
            &mut Outline::new(&flat),
            &config,
            &Times::default(),
        )
        .unwrap_err();
        assert!(error.contains("Treffern"), "{error}");
    }
}
