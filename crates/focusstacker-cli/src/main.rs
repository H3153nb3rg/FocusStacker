use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use clap::Parser;
use focusstacker_core::Error;
use focusstacker_core::config::{Config, RawConfig};
use focusstacker_core::engine::Engine;
use focusstacker_core::gpu::select;
use focusstacker_core::pipeline;
use focusstacker_core::plan::{Plan, PlanOptions, StackJob, plan};
use focusstacker_core::raw::convert_to_dng;

/// Focus-Stacking im Stapelbetrieb: ein 16-Bit-TIFF je Eingabeverzeichnis.
#[derive(Parser)]
#[command(
    version,
    about,
    after_help = "Rückgabewert: 0 bei Erfolg, 1 bei einem Fehler, 2 wenn in einem Ergebnis Bilder fehlen."
)]
struct Args {
    /// Verzeichnisse mit den Bildern je eines Stapels
    #[arg(required_unless_present_any = ["init_config", "schema", "benchmark"])]
    directories: Vec<PathBuf>,

    /// JSON-Datei mit den Einstellungen
    #[arg(short, long, value_name = "DATEI")]
    config: Option<PathBuf>,

    /// Zielverzeichnis für die TIFF-Dateien
    #[arg(short, long, value_name = "VERZEICHNIS", default_value = ".")]
    output: PathBuf,

    /// Jedes Unterverzeichnis mit Bildern als eigenen Stapel verarbeiten
    #[arg(short, long)]
    recursive: bool,

    /// Alle Aufnahmen eines Verzeichnisses in Stapel trennen (wie "input.split" in der JSON-Datei)
    #[arg(long)]
    split: bool,

    /// Zusätzlich ein TIFF mit Ergebnis und Aufnahmen als Ebenen schreiben (wie "layers" in der
    /// JSON-Datei)
    #[arg(long)]
    layers: bool,

    /// Vorhandene Dateien ersetzen
    #[arg(long)]
    overwrite: bool,

    /// Nur anzeigen, was verarbeitet würde
    #[arg(long)]
    dry_run: bool,

    /// Zusätzlich DNG-Dateien der ORF-Aufnahmen speichern (wie "raw.save_dng" in der JSON-Datei)
    #[arg(long)]
    save_dng: bool,

    /// Nur ORF in DNG umwandeln, nicht stacken
    #[arg(long)]
    dng_only: bool,

    /// Zeigen, wie viel Zeit jeder Arbeitsschritt braucht
    #[arg(long)]
    timings: bool,

    /// CPU und Grafikkarten neu messen, die schnellste Variante merken und beenden
    #[arg(long, conflicts_with = "directories")]
    benchmark: bool,

    /// Konfiguration mit allen Standardwerten schreiben und beenden
    #[arg(long, value_name = "DATEI", conflicts_with = "directories")]
    init_config: Option<PathBuf>,

    /// JSON-Schema der Konfiguration schreiben und beenden
    #[arg(long, value_name = "DATEI", conflicts_with = "directories")]
    schema: Option<PathBuf>,
}

/// Exit code if all results were written but some frames are missing in them.
const INCOMPLETE: u8 = 2;

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("Fehler: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<ExitCode, String> {
    if let Some(path) = &args.init_config {
        write_new(path, &Config::default().to_json(), args.overwrite)?;
    }
    if let Some(path) = &args.schema {
        write_new(path, &Config::json_schema(), args.overwrite)?;
    }
    if args.init_config.is_some() || args.schema.is_some() {
        return Ok(ExitCode::SUCCESS);
    }

    let mut config = match &args.config {
        Some(path) => Config::load(path).map_err(|e| e.to_string())?,
        None => Config::default(),
    };
    if args.benchmark {
        println!("Messung mit einem künstlichen Stapel:");
        let engine = select::benchmark(&config, &mut |line| println!("{line}"));
        println!("Gewählt: {}", engine.name());
        return Ok(ExitCode::SUCCESS);
    }
    config.raw.save_dng |= args.save_dng || args.dng_only;
    config.input.split.enabled |= args.split;
    config.layers.enabled |= args.layers;
    let options = PlanOptions {
        recursive: args.recursive,
        // An existing TIFF says nothing about the DNG files.
        overwrite: args.overwrite || args.dng_only,
    };
    let plan =
        plan(&args.directories, &args.output, &config.input, options).map_err(|e| e.to_string())?;
    print_plan(&plan);
    if args.dry_run || plan.jobs.is_empty() {
        return Ok(ExitCode::SUCCESS);
    }
    if config.raw.save_dng {
        for job in &plan.jobs {
            save_dng(job, args, &config.raw)?;
        }
    }
    if args.dng_only {
        return Ok(ExitCode::SUCCESS);
    }
    let engine =
        select::select(&config, &mut |line| println!("{line}")).map_err(|e| e.to_string())?;
    println!("Rechnet auf: {}", engine.name());
    Ok(stack_all(&plan.jobs, &config, &engine, args.timings))
}

/// A failed stack does not stop the others.
fn stack_all(jobs: &[StackJob], config: &Config, engine: &Engine, timings: bool) -> ExitCode {
    let start_of_all = Instant::now();
    let (mut failed, mut incomplete) = (Vec::new(), Vec::new());
    for job in jobs {
        let start = Instant::now();
        let mut show = |progress: pipeline::Progress| {
            println!(
                "{}: {}/{} {}",
                job.name,
                progress.done,
                progress.total,
                progress.file.file_name().unwrap_or_default().display()
            );
            for note in progress.notes {
                println!("  Hinweis: {note}");
            }
        };
        // Even a bug that one stack brings to light must not stop the others.
        let result = catch_unwind(AssertUnwindSafe(|| {
            pipeline::run(job, config, engine, &mut show)
        }))
        .unwrap_or_else(|_| Err(Error::Stack("unerwarteter Fehler im Programm".into())));
        match result {
            Ok(report) => {
                println!(
                    "{}: {} aus {} Bildern in {:.1} s",
                    job.name,
                    job.output.display(),
                    report.used,
                    start.elapsed().as_secs_f64()
                );
                if let Some((count, wanted)) = report.layers {
                    println!("  TIFF mit Ebenen: Ergebnis und {count} Aufnahmen");
                    if count < wanted {
                        println!("  Hinweis: {wanted} Aufnahmen passen nicht in ein TIFF (4 GiB)");
                    }
                }
                if timings {
                    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
                    println!("  Zeit je Schritt, {threads} Kerne (Lesen läuft nebenher):");
                    for (step, seconds) in &report.times {
                        println!("  {seconds:6.1} s  {step}");
                    }
                }
                if let Some(reason) = report.gpu_refused {
                    println!("  Hinweis: auf der CPU gerechnet, {reason}");
                }
                if !report.skipped.is_empty() {
                    incomplete.push(format!(
                        "{}: {} von {} Bildern fehlen",
                        job.name,
                        report.skipped.len(),
                        job.frames.len()
                    ));
                }
                for (path, reason) in report.skipped {
                    eprintln!("Warnung: {} fehlt im Ergebnis: {reason}", path.display());
                }
            }
            Err(error) => {
                eprintln!("Fehler: {}: {error}", job.name);
                failed.push(format!("{}: fehlgeschlagen", job.name));
            }
        }
    }
    if jobs.len() > 1 {
        println!(
            "Fertig: {} von {} Stapeln vollständig in {:.0} s",
            jobs.len() - failed.len() - incomplete.len(),
            jobs.len(),
            start_of_all.elapsed().as_secs_f64()
        );
        // The messages above have scrolled away in a long run.
        for line in failed.iter().chain(&incomplete) {
            println!("  {line}");
        }
    }
    if !failed.is_empty() {
        ExitCode::FAILURE
    } else if !incomplete.is_empty() {
        ExitCode::from(INCOMPLETE)
    } else {
        ExitCode::SUCCESS
    }
}

/// Writes `<output>/<stack>_dng/<frame>.dng` for every ORF file of the stack.
fn save_dng(job: &StackJob, args: &Args, raw: &RawConfig) -> Result<(), String> {
    let directory = args.output.join(format!("{}_dng", job.name));
    let (mut written, mut kept) = (0, 0);
    for frame in &job.frames {
        if !frame
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("orf"))
        {
            continue;
        }
        let stem = frame.file_stem().unwrap_or_default().to_string_lossy();
        let target = directory.join(format!("{stem}.dng"));
        if target.exists() && !args.overwrite {
            kept += 1;
            continue;
        }
        std::fs::create_dir_all(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
        convert_to_dng(frame, &target, raw).map_err(|e| e.to_string())?;
        written += 1;
    }
    println!(
        "{}: {written} DNG-Dateien geschrieben, {kept} waren schon vorhanden",
        job.name
    );
    Ok(())
}

fn print_plan(plan: &Plan) {
    for job in &plan.jobs {
        println!(
            "{}: {} Bilder, Referenz {} -> {}",
            job.name,
            job.frames.len(),
            job.frames[job.reference]
                .file_name()
                .unwrap_or_default()
                .to_string_lossy(),
            job.output.display()
        );
    }
    if !plan.singles.is_empty() {
        println!(
            "{} Einzelbilder gehören zu keinem Stapel",
            plan.singles.len()
        );
    }
    for job in &plan.skipped {
        println!(
            "{}: übersprungen, {} ist schon vorhanden",
            job.name,
            job.output.display()
        );
    }
}

fn write_new(path: &Path, text: &str, overwrite: bool) -> Result<(), String> {
    if path.exists() && !overwrite {
        return Err(format!(
            "{} ist schon vorhanden, --overwrite ersetzt die Datei",
            path.display()
        ));
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}
