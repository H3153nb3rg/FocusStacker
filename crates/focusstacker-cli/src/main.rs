use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use focusstacker_core::config::Config;
use focusstacker_core::plan::{Plan, PlanOptions, plan};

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

    let config = match &args.config {
        Some(path) => Config::load(path).map_err(|e| e.to_string())?,
        None => Config::default(),
    };
    let options = PlanOptions {
        recursive: args.recursive,
        overwrite: args.overwrite,
    };
    let plan =
        plan(&args.directories, &args.output, &config.input, options).map_err(|e| e.to_string())?;
    print_plan(&plan);
    if args.dry_run || plan.jobs.is_empty() {
        return Ok(());
    }
    Err("Die Bildverarbeitung ist noch nicht eingebaut, bisher geht nur --dry-run.".into())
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
