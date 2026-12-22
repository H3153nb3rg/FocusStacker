use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use focusstacker_core::config::{Config, RawConfig};
use focusstacker_core::plan::{Plan, PlanOptions, StackJob, plan};
use focusstacker_core::raw::convert_to_dng;

/// Focus-Stacking im Stapelbetrieb: ein 16-Bit-TIFF je Eingabeverzeichnis.
#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Verzeichnisse mit den Bildern je eines Stapels
    #[arg(required_unless_present_any = ["init_config", "schema"])]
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

    /// Konfiguration mit allen Standardwerten schreiben und beenden
    #[arg(long, value_name = "DATEI", conflicts_with = "directories")]
    init_config: Option<PathBuf>,

    /// JSON-Schema der Konfiguration schreiben und beenden
    #[arg(long, value_name = "DATEI", conflicts_with = "directories")]
    schema: Option<PathBuf>,
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("Fehler: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<(), String> {
    if let Some(path) = &args.init_config {
        write_new(path, &Config::default().to_json(), args.overwrite)?;
    }
    if let Some(path) = &args.schema {
        write_new(path, &Config::json_schema(), args.overwrite)?;
    }
    if args.init_config.is_some() || args.schema.is_some() {
        return Ok(());
    }

    let mut config = match &args.config {
        Some(path) => Config::load(path).map_err(|e| e.to_string())?,
        None => Config::default(),
    };
    config.raw.save_dng |= args.save_dng || args.dng_only;
    let options = PlanOptions {
        recursive: args.recursive,
        // An existing TIFF says nothing about the DNG files.
        overwrite: args.overwrite || args.dng_only,
    };
    let plan =
        plan(&args.directories, &args.output, &config.input, options).map_err(|e| e.to_string())?;
    print_plan(&plan);
    if args.dry_run || plan.jobs.is_empty() {
        return Ok(());
    }
    if config.raw.save_dng {
        for job in &plan.jobs {
            save_dng(job, args, &config.raw)?;
        }
    }
    if args.dng_only {
        return Ok(());
    }
    Err(
        "Die Bildverarbeitung ist noch nicht eingebaut, bisher gehen nur --dry-run und --dng-only."
            .into(),
    )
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
