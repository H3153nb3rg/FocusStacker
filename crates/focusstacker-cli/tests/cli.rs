use std::path::Path;
use std::process::{Command, Output};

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
