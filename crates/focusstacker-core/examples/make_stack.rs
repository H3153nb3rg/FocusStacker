//! Writes a synthetic stack as 16-bit PNG files:
//! `cargo run --release --example make_stack -- <directory> [frames] [width] [height]`

use std::path::PathBuf;

use focusstacker_core::output::write_png16;
use focusstacker_core::synth::{SynthConfig, generate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let directory = PathBuf::from(args.next().ok_or("Zielverzeichnis fehlt")?);
    let mut config = SynthConfig::default();
    for value in [&mut config.frames, &mut config.width, &mut config.height] {
        if let Some(arg) = args.next() {
            *value = arg.parse()?;
        }
    }
    let stack = generate(&config);
    // The sharp image lies in its own directory, or it would become part of the stack.
    let truth = directory.join("soll");
    std::fs::create_dir_all(&truth)?;
    write_png16(&truth.join("scharf.png"), &stack.sharp)?;
    for (i, frame) in stack.frames.iter().enumerate() {
        write_png16(&directory.join(format!("bild_{:03}.png", i + 1)), frame)?;
        println!("Bild {}: {:?}", i + 1, stack.transforms[i]);
    }
    Ok(())
}
