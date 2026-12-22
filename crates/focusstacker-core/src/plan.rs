//! Turns directories into stacks: which images belong together and where the result goes.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use crate::config::InputConfig;
use crate::split::split;
use crate::{Error, Result, input};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackJob {
    /// Name of the input directory or, after separation, of the first photo. Also the name of
    /// the result.
    pub name: String,
    pub directory: PathBuf,
    pub frames: Vec<PathBuf>,
    /// Index into `frames`.
    pub reference: usize,
    pub output: PathBuf,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PlanOptions {
    /// Every directory below the given ones that contains images is a stack.
    pub recursive: bool,
    pub overwrite: bool,
}

#[derive(Debug, Default)]
pub struct Plan {
    pub jobs: Vec<StackJob>,
    /// Stacks whose result exists already.
    pub skipped: Vec<StackJob>,
    /// Photos that belong to no stack, only if stacks are separated.
    pub singles: Vec<PathBuf>,
}

/// Plans all stacks before any work starts, so that conflicts show up immediately.
pub fn plan(
    directories: &[PathBuf],
    output: &Path,
    config: &InputConfig,
    options: PlanOptions,
) -> Result<Plan> {
    let mut found: Vec<PathBuf> = Vec::new();
    for directory in directories {
        let root = canonical(directory)?;
        if !root.is_dir() {
            return Err(Error::Plan(format!(
                "{}: kein Verzeichnis",
                directory.display()
            )));
        }
        let mut stacks = Vec::new();
        if options.recursive {
            collect(&root, &mut stacks)?;
        } else if !images(&root)?.is_empty() {
            stacks.push(root);
        }
        if stacks.is_empty() {
            return Err(Error::Plan(format!(
                "{}: keine Bilder gefunden (unterstützt: {})",
                directory.display(),
                input::supported_extensions().join(", ")
            )));
        }
        for stack in stacks {
            if !found.contains(&stack) {
                found.push(stack);
            }
        }
    }

    let mut names: HashMap<String, PathBuf> = HashMap::new();
    let mut plan = Plan::default();
    for directory in found {
        let all = images(&directory)?;
        // ORF and DNG side by side are usually the same shots: stacking both would count every
        // frame twice.
        let formats: BTreeSet<String> = all.iter().filter_map(|path| extension(path)).collect();
        if formats.len() > 1 {
            return Err(Error::Plan(format!(
                "{}: verschiedene Bildformate in einem Stapel ({})",
                directory.display(),
                formats.into_iter().collect::<Vec<_>>().join(", ")
            )));
        }
        let mut stacks = Vec::new();
        if config.split.enabled {
            let split = split(all, &config.split);
            plan.singles.extend(split.singles);
            for frames in split.stacks {
                // The first photo identifies the stack, so that a later run finds its result.
                let first = frames[0].file_stem().and_then(|name| name.to_str());
                let name = first.map(|name| format!("{}{name}", config.split.name_prefix));
                stacks.push((name, frames));
            }
        } else {
            let name = directory.file_name().and_then(|name| name.to_str());
            stacks.push((name.map(String::from), all));
        }
        for (name, frames) in stacks {
            let name = name.ok_or_else(|| {
                Error::Plan(format!(
                    "{}: Name eignet sich nicht als Dateiname",
                    directory.display()
                ))
            })?;
            // Windows does not distinguish case in file names.
            if let Some(other) = names.insert(name.to_lowercase(), directory.clone()) {
                return Err(Error::Plan(format!(
                    "Zwei Stapel ergeben denselben Dateinamen {name}.tif:\n  {}\n  {}",
                    other.display(),
                    directory.display()
                )));
            }
            let frames = select(frames, config);
            let reference = reference_index(frames.len(), config.reference_index)
                .map_err(|message| Error::Plan(format!("{name}: {message}")))?;
            let job = StackJob {
                // Not `with_extension`, which would cut "käfer.v2" down to "käfer".
                output: output.join(format!("{name}.tif")),
                name,
                directory: directory.clone(),
                frames,
                reference,
            };
            if job.output.exists() && !options.overwrite {
                plan.skipped.push(job);
            } else {
                plan.jobs.push(job);
            }
        }
    }
    Ok(plan)
}

fn canonical(path: &Path) -> Result<PathBuf> {
    path.canonicalize().map_err(|e| Error::io(path, e))
}

fn entries(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(directory).map_err(|e| Error::io(directory, e))? {
        let entry = entry.map_err(|e| Error::io(directory, e))?;
        if !entry.file_name().to_string_lossy().starts_with('.') {
            paths.push(entry.path());
        }
    }
    paths.sort_by(|a, b| natural_cmp(&file_name(a), &file_name(b)));
    Ok(paths)
}

fn images(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = entries(directory)?;
    paths.retain(|path| input::is_supported(path) && path.is_file());
    Ok(paths)
}

fn collect(directory: &Path, stacks: &mut Vec<PathBuf>) -> Result<()> {
    if !images(directory)?.is_empty() {
        stacks.push(directory.into());
    }
    for path in entries(directory)? {
        // Links are not followed: they can form loops.
        if path.is_dir() && !path.is_symlink() {
            collect(&path, stacks)?;
        }
    }
    Ok(())
}

fn select(mut frames: Vec<PathBuf>, config: &InputConfig) -> Vec<PathBuf> {
    if config.reverse_order {
        frames.reverse();
    }
    frames
        .into_iter()
        .step_by(config.resample.max(1) as usize)
        .collect()
}

fn reference_index(count: usize, index: i32) -> std::result::Result<usize, String> {
    match index {
        0 => Ok(count / 2),
        -1 => Ok(count - 1),
        n if n >= 1 && n as usize <= count => Ok(n as usize - 1),
        n => Err(format!(
            "Referenzbild {n} gibt es nicht, der Stapel hat {count} Bilder"
        )),
    }
}

fn extension(path: &Path) -> Option<String> {
    Some(path.extension()?.to_str()?.to_ascii_lowercase())
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

/// Sorts numbers by value, so that `bild10` follows `bild9`.
fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (mut x, mut y) = (a, b);
    while !x.is_empty() && !y.is_empty() {
        let (dx, dy) = (digits(x), digits(y));
        if dx > 0 && dy > 0 {
            let (nx, ny) = (
                x[..dx].trim_start_matches('0'),
                y[..dy].trim_start_matches('0'),
            );
            let order = nx.len().cmp(&ny.len()).then_with(|| nx.cmp(ny));
            if order != Ordering::Equal {
                return order;
            }
            (x, y) = (&x[dx..], &y[dy..]);
        } else {
            let (cx, cy) = (x.chars().next().unwrap(), y.chars().next().unwrap());
            if cx != cy {
                return cx.cmp(&cy);
            }
            (x, y) = (&x[cx.len_utf8()..], &y[cy.len_utf8()..]);
        }
    }
    x.len().cmp(&y.len()).then_with(|| a.cmp(b))
}

fn digits(s: &str) -> usize {
    s.bytes().take_while(u8::is_ascii_digit).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stack(root: &Path, directory: &str, files: &[&str]) -> PathBuf {
        let path = root.join(directory);
        std::fs::create_dir_all(&path).unwrap();
        for file in files {
            std::fs::write(path.join(file), b"").unwrap();
        }
        path
    }

    fn run(directories: &[PathBuf], output: &Path, options: PlanOptions) -> Result<Plan> {
        plan(directories, output, &InputConfig::default(), options)
    }

    #[test]
    fn one_result_per_directory_named_after_it() {
        let root = tempfile::tempdir().unwrap();
        let a = stack(
            root.path(),
            "käfer.v2",
            &["b10.png", "b9.PNG", "b1.png", "x.txt"],
        );
        let b = stack(root.path(), "blüte", &["1.png"]);
        let out = root.path().join("out");
        let plan = run(&[a, b], &out, PlanOptions::default()).unwrap();
        assert_eq!(plan.jobs[0].output, out.join("käfer.v2.tif"));
        assert_eq!(plan.jobs[1].output, out.join("blüte.tif"));
        let names: Vec<_> = plan.jobs[0].frames.iter().map(|p| file_name(p)).collect();
        assert_eq!(names, ["b1.png", "b9.PNG", "b10.png"]);
        assert_eq!(plan.jobs[0].reference, 1);
    }

    #[test]
    fn relative_components_still_give_a_name() {
        let root = tempfile::tempdir().unwrap();
        let a = stack(root.path(), "käfer", &["1.png"]);
        stack(root.path(), "käfer/unter", &[]);
        let plan = run(
            &[a.join("unter").join("..")],
            root.path(),
            PlanOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.jobs[0].name, "käfer");
    }

    #[test]
    fn recursion_is_explicit() {
        let root = tempfile::tempdir().unwrap();
        stack(root.path(), "alle/a", &["1.png"]);
        stack(root.path(), "alle/b", &["1.png"]);
        let all = [root.path().join("alle")];
        assert!(run(&all, root.path(), PlanOptions::default()).is_err());
        let options = PlanOptions {
            recursive: true,
            ..Default::default()
        };
        let names: Vec<_> = run(&all, root.path(), options)
            .unwrap()
            .jobs
            .into_iter()
            .map(|job| job.name)
            .collect();
        assert_eq!(names, ["a", "b"]);
    }

    #[test]
    fn mixed_formats_are_rejected() {
        let root = tempfile::tempdir().unwrap();
        let a = stack(root.path(), "a", &["1.ORF", "1.dng"]);
        let error = run(&[a], root.path(), PlanOptions::default()).unwrap_err();
        assert!(error.to_string().contains("dng, orf"), "{error}");
        // JPEG previews next to the raw files are ignored.
        let b = stack(root.path(), "b", &["1.ORF", "1.JPG", "2.orf"]);
        let plan = run(&[b], root.path(), PlanOptions::default()).unwrap();
        assert_eq!(plan.jobs[0].frames.len(), 2);
    }

    #[test]
    fn equal_names_are_a_conflict_even_in_different_case() {
        let root = tempfile::tempdir().unwrap();
        let a = stack(root.path(), "1/Serie", &["1.png"]);
        let b = stack(root.path(), "2/serie", &["1.png"]);
        let error = run(&[a.clone(), b], root.path(), PlanOptions::default()).unwrap_err();
        assert!(error.to_string().contains("denselben Dateinamen"));
        // The same directory twice is no conflict.
        let plan = run(&[a.clone(), a], root.path(), PlanOptions::default()).unwrap();
        assert_eq!(plan.jobs.len(), 1);
    }

    #[test]
    fn existing_results_are_kept_unless_overwriting() {
        let root = tempfile::tempdir().unwrap();
        let a = stack(root.path(), "a", &["1.png"]);
        std::fs::write(root.path().join("a.tif"), b"").unwrap();
        let plan = run(
            std::slice::from_ref(&a),
            root.path(),
            PlanOptions::default(),
        )
        .unwrap();
        assert_eq!((plan.jobs.len(), plan.skipped.len()), (0, 1));
        let options = PlanOptions {
            overwrite: true,
            ..Default::default()
        };
        assert_eq!(run(&[a], root.path(), options).unwrap().jobs.len(), 1);
    }

    #[test]
    fn selection_and_reference() {
        let frames: Vec<PathBuf> = (0..5).map(|i| format!("{i}").into()).collect();
        let config = InputConfig {
            resample: 2,
            reverse_order: true,
            ..Default::default()
        };
        assert_eq!(
            select(frames, &config),
            ["4", "2", "0"].map(PathBuf::from).to_vec()
        );
        assert_eq!(reference_index(9, 0), Ok(4));
        assert_eq!(reference_index(9, -1), Ok(8));
        assert_eq!(reference_index(9, 9), Ok(8));
        assert!(reference_index(9, 10).is_err());
    }
}
