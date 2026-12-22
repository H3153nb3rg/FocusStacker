//! Finds the stacks among all photos of a directory.

use std::path::PathBuf;

use rayon::prelude::*;

use crate::config::{SplitConfig, SplitMethod};
use crate::shot::{Series, Shot, read_shot};

#[derive(Debug, Default)]
pub struct Split {
    pub stacks: Vec<Vec<PathBuf>>,
    /// Photos that belong to no stack.
    pub singles: Vec<PathBuf>,
}

/// `files` must be in the order of their names.
pub fn split(files: Vec<PathBuf>, config: &SplitConfig) -> Split {
    let shots: Vec<Option<Shot>> = files.par_iter().map(|path| read_shot(path)).collect();
    divide(files.into_iter().zip(shots).collect(), config)
}

fn divide(mut files: Vec<(PathBuf, Option<Shot>)>, config: &SplitConfig) -> Split {
    // The names start again after 9999, the time does not. Within a second the names decide.
    // Damaged files keep their place behind their predecessor, to be reported with the stack.
    let mut last = (String::new(), 0.0);
    let mut keys = Vec::new();
    for (_, shot) in &files {
        if let Some(Shot {
            camera,
            time: Some(time),
            ..
        }) = shot
        {
            last = (camera.clone(), time.floor());
        }
        keys.push(last.clone());
    }
    let mut order: Vec<usize> = (0..files.len()).collect();
    order.sort_by(|&a, &b| {
        let ((camera_a, time_a), (camera_b, time_b)) = (&keys[a], &keys[b]);
        camera_a.cmp(camera_b).then(time_a.total_cmp(time_b))
    });

    let mut result = Split::default();
    let mut stack: Vec<PathBuf> = Vec::new();
    let mut previous: Option<Shot> = None;
    let mut close = |stack: &mut Vec<PathBuf>, singles: &mut Vec<PathBuf>| {
        if stack.len() >= config.min_frames as usize {
            result.stacks.push(std::mem::take(stack));
        } else {
            singles.append(stack);
        }
    };
    let mut singles = Vec::new();
    for index in order {
        let (path, shot) = (std::mem::take(&mut files[index].0), files[index].1.take());
        let Some(shot) = shot else {
            stack.push(path);
            continue;
        };
        let alone = config.method == SplitMethod::Auto && shot.series == Series::Other;
        let follows = previous
            .as_ref()
            .is_some_and(|previous| follows(previous, &shot, config));
        if alone || !follows {
            close(&mut stack, &mut singles);
        }
        if alone {
            singles.push(path);
            previous = None;
        } else {
            stack.push(path);
            previous = Some(shot);
        }
    }
    close(&mut stack, &mut singles);
    result.singles = singles;
    result
}

/// Seconds after which even a rising counter belongs to a new stack: the first photos of that
/// stack must have been deleted.
const LONG_PAUSE: f64 = 120.0;

fn follows(previous: &Shot, shot: &Shot, config: &SplitConfig) -> bool {
    if previous.camera != shot.camera {
        return false;
    }
    let pause = match (previous.time, shot.time) {
        // Without fractions of a second the real pause can be up to one second shorter.
        (Some(before), Some(after)) => after - before - previous.exposure,
        _ => f64::INFINITY,
    };
    match (previous.series, shot.series) {
        (Series::FocusBracketing(before), Series::FocusBracketing(after))
            if config.method == SplitMethod::Auto =>
        {
            after > before && !(pause > LONG_PAUSE && pause.is_finite())
        }
        _ => pause <= config.max_gap,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, time: f64, series: Series) -> (PathBuf, Option<Shot>) {
        let shot = Shot {
            camera: "K".into(),
            time: Some(time),
            exposure: 0.02,
            series,
        };
        (name.into(), Some(shot))
    }

    fn names(split: &Split) -> (Vec<String>, String) {
        let join = |paths: &Vec<PathBuf>| {
            let names: Vec<_> = paths.iter().map(|p| p.to_str().unwrap()).collect();
            names.join(" ")
        };
        (
            split.stacks.iter().map(join).collect(),
            join(&split.singles),
        )
    }

    #[test]
    fn the_counter_separates_stacks_without_a_pause() {
        use Series::{FocusBracketing as Focus, Other};
        let files = vec![
            file("1", 0.0, Focus(1)),
            file("2", 0.0, Focus(2)),
            // A deleted photo leaves a gap in the counter.
            file("3", 40.0, Focus(4)),
            file("4", 40.0, Focus(1)),
            file("5", 41.0, Focus(2)),
            file("6", 41.0, Focus(3)),
            file("7", 42.0, Other),
            file("8", 43.0, Focus(1)),
            file("9", 44.0, Focus(2)),
        ];
        let config = SplitConfig::default();
        let split = divide(files.clone(), &config);
        assert_eq!(
            names(&split),
            (vec!["1 2 3".into(), "4 5 6".into()], "7 8 9".into())
        );
        let config = SplitConfig {
            method: SplitMethod::Time,
            ..config
        };
        let split = divide(files, &config);
        assert_eq!(names(&split), (vec!["3 4 5 6 7 8 9".into()], "1 2".into()));
    }

    #[test]
    fn without_a_counter_the_pause_decides() {
        let config = SplitConfig {
            min_frames: 2,
            ..Default::default()
        };
        let mut files = vec![
            file("DSC0001", 100.0, Series::Unknown),
            file("DSC0002", 101.0, Series::Unknown),
            file("DSC0003", 130.0, Series::Unknown),
            // Taken before the names started again.
            file("DSC9998", 50.0, Series::Unknown),
            file("DSC9999", 52.0, Series::Unknown),
        ];
        let split = divide(files.clone(), &config);
        assert_eq!(
            names(&split),
            (
                vec!["DSC9998 DSC9999".into(), "DSC0001 DSC0002".into()],
                "DSC0003".into()
            )
        );
        // A damaged file stays with its neighbours, so that it is reported.
        files[1].1 = None;
        let split = divide(files, &config);
        assert_eq!(names(&split).0[1], "DSC0001 DSC0002");
    }
}
