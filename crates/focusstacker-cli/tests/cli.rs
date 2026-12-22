use std::path::Path;
use std::process::{Command, Output};

use focusstacker_core::output::write_png16;
use focusstacker_core::synth::{SynthConfig, generate};

fn focusstacker(directory: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_focusstacker"))
        .current_dir(directory)
        .args(args)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn written_config_can_be_used() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("käfer")).unwrap();
    std::fs::write(root.path().join("käfer/1.png"), b"").unwrap();
    assert!(
        focusstacker(root.path(), &["--init-config", "c.json"])
            .status
            .success()
    );
    let output = focusstacker(
        root.path(),
        &["-c", "c.json", "-o", "ziel", "--dry-run", "käfer"],
    );
    assert!(output.status.success(), "{}", text(&output.stderr));
    assert!(text(&output.stdout).contains("käfer.tif"));

    // An existing configuration is never replaced by accident.
    assert!(
        !focusstacker(root.path(), &["--init-config", "c.json"])
            .status
            .success()
    );
}

#[test]
fn mistakes_end_with_an_error() {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("leer")).unwrap();
    std::fs::write(root.path().join("c.json"), r#"{"algin": {}}"#).unwrap();
    let output = focusstacker(root.path(), &["-c", "c.json", "leer"]);
    assert!(!output.status.success());
    assert!(text(&output.stderr).contains("algin"));
    let output = focusstacker(root.path(), &["leer"]);
    assert!(text(&output.stderr).contains("keine Bilder"));
    assert!(!focusstacker(root.path(), &[]).status.success());
}

#[test]
fn stacks_directories_and_reports_missing_frames() {
    let root = tempfile::tempdir().unwrap();
    let stack = generate(&SynthConfig {
        width: 320,
        height: 240,
        frames: 5,
        ..Default::default()
    });
    for name in ["käfer", "blüte"] {
        std::fs::create_dir(root.path().join(name)).unwrap();
        for (i, frame) in stack.frames.iter().enumerate() {
            write_png16(&root.path().join(format!("{name}/{i}.png")), frame).unwrap();
        }
    }
    let output = focusstacker(root.path(), &["-o", "neu/ziel", "käfer", "blüte"]);
    assert_eq!(output.status.code(), Some(0), "{}", text(&output.stderr));
    assert!(root.path().join("neu/ziel/käfer.tif").exists());
    assert!(root.path().join("neu/ziel/blüte.tif").exists());

    std::fs::write(root.path().join("käfer/0.png"), b"defekt").unwrap();
    let output = focusstacker(root.path(), &["-o", "neu/ziel", "--overwrite", "käfer"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("0.png fehlt im Ergebnis"));

    // One hopeless stack does not stop the next one, and the end sums everything up.
    std::fs::create_dir(root.path().join("defekt")).unwrap();
    std::fs::write(root.path().join("defekt/0.png"), b"defekt").unwrap();
    let output = focusstacker(root.path(), &["-o", "alle", "defekt", "käfer", "blüte"]);
    assert_eq!(output.status.code(), Some(1));
    assert!(root.path().join("alle/blüte.tif").exists());
    let summary = text(&output.stdout);
    assert!(summary.contains("1 von 3 Stapeln vollständig"), "{summary}");
    assert!(summary.contains("defekt: fehlgeschlagen"), "{summary}");
    assert!(
        summary.contains("käfer: 1 von 5 Bildern fehlen"),
        "{summary}"
    );
}
