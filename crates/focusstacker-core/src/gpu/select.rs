//! Chooses the engine for this computer: all variants compute a short stack, wrong results are
//! ruled out and the fastest wins. The choice is kept until a card, a driver or the program
//! changes.

use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::Gpu;
use crate::config::{Backend, Config, GpuConfig};
use crate::engine::{Engine, Fusion};
use crate::image::Image;
use crate::synth::{SynthConfig, SynthStack, generate};
use crate::transform::Transform;
use crate::{Error, Result};

/// Share of values that may differ from the CPU by more than one step of 65,535. Where two
/// frames are almost equally sharp, rounding decides.
pub const TOLERATED: f64 = 0.001;

/// Usable adapters in the order of the driver. The same card can appear once for each backend.
/// Software adapters are slower than the CPU and only count if `software` is set or the
/// configuration names them.
pub fn adapters(config: &GpuConfig, software: bool) -> Vec<wgpu::Adapter> {
    let backends = match config.backend {
        Backend::Cpu => return Vec::new(),
        Backend::Auto => wgpu::Backends::DX12 | wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        Backend::Dx12 => wgpu::Backends::DX12,
        Backend::Vulkan => wgpu::Backends::VULKAN,
        Backend::Metal => wgpu::Backends::METAL,
    };
    let mut description = wgpu::InstanceDescriptor::new_without_display_handle();
    description.backends = backends;
    let instance = wgpu::Instance::new(description);
    let wanted = config.adapter.to_lowercase();
    pollster::block_on(instance.enumerate_adapters(backends))
        .into_iter()
        .filter(|adapter| {
            let info = adapter.get_info();
            (software || wanted != "auto" || info.device_type != wgpu::DeviceType::Cpu)
                && (wanted == "auto" || info.name.to_lowercase().contains(&wanted))
        })
        .collect()
}

/// Name of a variant and its seconds for the test stack, or why it is out.
type Measurement = (String, std::result::Result<f64, String>);

#[derive(Serialize, Deserialize)]
struct Choice {
    /// Everything that the choice depends on.
    system: Vec<String>,
    name: String,
}

fn system(adapters: &[wgpu::Adapter], fixed: bool) -> Vec<String> {
    let version = env!("CARGO_PKG_VERSION");
    std::iter::once(format!("focusstacker {version}, GPU verlangt: {fixed}"))
        .chain(adapters.iter().map(|adapter| {
            let info = adapter.get_info();
            format!(
                "{} {} {} {}",
                info.name, info.backend, info.driver, info.driver_info
            )
        }))
        .collect()
}

fn choice_file() -> Option<PathBuf> {
    let variable = |name| std::env::var_os(name).map(PathBuf::from);
    let directory = if cfg!(windows) {
        variable("LOCALAPPDATA")
    } else {
        variable("XDG_CACHE_HOME").or_else(|| Some(variable("HOME")?.join(".cache")))
    }?;
    Some(directory.join("FocusStacker").join("variante.json"))
}

/// The engine for the configuration. `note` receives messages for the user.
pub fn select(config: &Config, note: &mut dyn FnMut(String)) -> Result<Engine> {
    if config.gpu.backend == Backend::Cpu {
        return Ok(Engine::Cpu);
    }
    if let Some(option) = config.needs_cpu() {
        note(format!("Hinweis: {option} rechnet nur auf der CPU"));
        return Ok(Engine::Cpu);
    }
    let adapters = adapters(&config.gpu, false);
    let fixed = is_fixed(&config.gpu);
    if adapters.is_empty() {
        if fixed {
            return Err(Error::Gpu(
                "keine Grafikkarte passt zu gpu.backend und gpu.adapter".into(),
            ));
        }
        return Ok(Engine::Cpu);
    }
    if let ([adapter], true) = (&adapters[..], fixed) {
        return Gpu::open(adapter).map(|gpu| Engine::Gpu(Box::new(gpu)));
    }

    let system = system(&adapters, fixed);
    let known = choice_file()
        .and_then(|file| std::fs::read_to_string(file).ok())
        .and_then(|text| serde_json::from_str::<Choice>(&text).ok())
        .filter(|choice| choice.system == system);
    if let Some(choice) = known {
        if choice.name == Engine::Cpu.name() {
            return Ok(Engine::Cpu);
        }
        for adapter in &adapters {
            let info = adapter.get_info();
            if choice.name == format!("{} ({})", info.name, info.backend)
                && let Ok(gpu) = Gpu::open(adapter)
            {
                return Ok(Engine::Gpu(Box::new(gpu)));
            }
        }
    }

    note("Erster Start auf diesem System, die Varianten werden gemessen:".into());
    Ok(benchmark(config, note))
}

fn is_fixed(config: &GpuConfig) -> bool {
    config.backend != Backend::Auto || !config.adapter.eq_ignore_ascii_case("auto")
}

/// Measures all variants, reports them and keeps the choice for the next start.
pub fn benchmark(config: &Config, note: &mut dyn FnMut(String)) -> Engine {
    let adapters = adapters(&config.gpu, false);
    let fixed = is_fixed(&config.gpu);
    let (engine, measurements) = measure(&adapters, fixed);
    for (name, outcome) in &measurements {
        note(match outcome {
            Ok(seconds) => format!("  {name}: {seconds:.2} s"),
            Err(reason) => format!("  {name}: scheidet aus, {reason}"),
        });
    }
    if let Some(file) = choice_file() {
        let choice = Choice {
            system: system(&adapters, fixed),
            name: engine.name().into(),
        };
        // Without the file the next start measures again, which is no reason to fail.
        let _ = file.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(
            file,
            serde_json::to_string_pretty(&choice).expect("choice is always serialisable"),
        );
    }
    engine
}

/// Computes the test stack on the CPU and on every adapter. With `prefer_gpu` the CPU only
/// wins if no card gives a correct result.
fn measure(adapters: &[wgpu::Adapter], prefer_gpu: bool) -> (Engine, Vec<Measurement>) {
    // Large enough that the transfer to the card counts as much as in real stacks.
    let stack = generate(&SynthConfig {
        width: 2400,
        height: 1800,
        frames: 3,
        ..Default::default()
    });
    let (expected, seconds) = compute(&Engine::Cpu, &stack).expect("the CPU has no failures");
    let mut measurements = vec![(Engine::Cpu.name().to_string(), Ok(seconds))];
    let mut best = (
        Engine::Cpu,
        if prefer_gpu { f64::INFINITY } else { seconds },
    );
    for adapter in adapters {
        let info = adapter.get_info();
        let name = format!("{} ({})", info.name, info.backend);
        let attempt = Gpu::open(adapter)
            .map(|gpu| Engine::Gpu(Box::new(gpu)))
            .and_then(|engine| {
                // The first run includes the start of the card.
                compute(&engine, &stack)?;
                let (result, seconds) = compute(&engine, &stack)?;
                Ok((engine, difference(&result, &expected), seconds))
            });
        let outcome = match attempt {
            Ok((_, difference, _)) if difference > TOLERATED => {
                Err(format!("{:.2} % falsche Werte", 100.0 * difference))
            }
            Ok((engine, _, seconds)) => {
                if seconds < best.1 {
                    best = (engine, seconds);
                }
                Ok(seconds)
            }
            Err(error) => Err(error.to_string()),
        };
        measurements.push((name, outcome));
    }
    (best.0, measurements)
}

fn compute(engine: &Engine, stack: &SynthStack) -> Result<(Image, f64)> {
    let config = Config::default();
    let frames = stack.frames.clone();
    let start = Instant::now();
    let mut fusion = Fusion::new(engine, &stack.frames[1], frames.len(), &config)?;
    for (i, frame) in frames.into_iter().enumerate() {
        if i == 1 {
            fusion.add_reference(1, frame)?;
        } else {
            let transform = Transform::from(stack.transforms[i]).inverse();
            fusion.add(i as u32, frame, Some(&transform))?;
        }
    }
    let result = fusion.finish()?;
    Ok((result, start.elapsed().as_secs_f64()))
}

/// Share of the 16-bit values that differ by more than one step.
pub fn difference(a: &Image, b: &Image) -> f64 {
    let (a, b) = (a.to_u16(), b.to_u16());
    let wrong = a.iter().zip(&b).filter(|(a, b)| a.abs_diff(**b) > 1);
    wrong.count() as f64 / a.len() as f64
}
