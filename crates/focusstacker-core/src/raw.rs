//! Olympus ORF, Sony ARW and DNG files, decoded and developed by `rawler`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rawler::RawImage;
use rawler::decoders::{RawDecodeParams, RawMetadata};
use rawler::dng::convert::{ConvertParams, convert_raw_file};
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};
use rawler::rawsource::RawSource;

use crate::config::{OutputGamma, RawConfig};
use crate::image::{Image, MAX_VALUE};
use crate::input::{Frame, ImageReader};
use crate::metadata::{Metadata, color_profile};
use crate::timing::Times;
use crate::{Error, Result};

static DRIVE: Mutex<()> = Mutex::new(());

pub(crate) struct RawReader;

impl ImageReader for RawReader {
    fn extensions(&self) -> &'static [&'static str] {
        &["orf", "dng", "arw"]
    }

    fn read(&self, path: &Path, raw: &RawConfig, times: &Times) -> Result<Frame> {
        // In one go, so that a slow drive shows up in the measured times.
        // One file at a time, because hard disks are slow with several.
        let bytes = {
            let _drive = DRIVE.lock().unwrap_or_else(|e| e.into_inner());
            times.measure("Dateien lesen", || std::fs::read(path))
        }
        .map_err(|e| Error::io(path, e))?;
        let unpack = || -> rawler::Result<(RawImage, RawMetadata)> {
            let source = RawSource::new_from_shared_vec(Arc::new(bytes)).with_path(path);
            let decoder = rawler::get_decoder(&source)?;
            let image = decoder.raw_image(&source, &RawDecodeParams::default(), false)?;
            let metadata = decoder.raw_metadata(&source, &RawDecodeParams::default())?;
            Ok((image, metadata))
        };
        let develop = |mut image: RawImage| -> rawler::Result<Intermediate> {
            limit_highlights(&mut image)?;
            let mut develop = RawDevelop::default();
            if raw.output_gamma == OutputGamma::Linear {
                develop.steps.retain(|step| *step != ProcessingStep::SRgb);
            }
            develop.develop_intermediate(&image)
        };
        let fail = |message| Error::Decode {
            path: path.into(),
            message,
        };
        let (image, metadata) = times
            .measure("RAW entpacken", || guarded(path, unpack))
            .map_err(fail)?;
        let developed = times
            .measure("RAW entwickeln", || guarded(path, || develop(image)))
            .map_err(fail)?;
        let size = developed.dim();
        let data: Vec<f32> = match developed {
            Intermediate::ThreeColor(pixels) => pixels.data.iter().flatten().copied().collect(),
            Intermediate::Monochrome(pixels) => pixels.data.iter().flat_map(|&v| [v; 3]).collect(),
            Intermediate::FourColor(_) => {
                return Err(Error::Decode {
                    path: path.into(),
                    message: "Sensor mit vier Farben wird nicht unterstützt".into(),
                });
            }
        };
        let data = data.into_iter().map(|v| v * MAX_VALUE).collect();
        Ok(Frame {
            image: Image::from_data(size.w, size.h, data),
            metadata: Metadata {
                icc_profile: Some(color_profile(raw.output_gamma)),
                // `RawImage` always claims the normal orientation for ORF files.
                orientation: metadata.exif.orientation.unwrap_or(1).max(1),
                camera: Some(Box::new(metadata)),
            },
        })
    }
}

/// Limits every color to the brightness at which the first one saturates.
///
/// White balance amplifies red and blue. Where green is saturated they would exceed it, and
/// overexposed white areas would turn pink.
fn limit_highlights(image: &mut RawImage) -> rawler::Result<()> {
    let balance = image.wb_coeffs;
    let smallest = balance[..3].iter().copied().fold(f32::INFINITY, f32::min);
    if balance[..3].iter().any(|v| !v.is_finite()) || smallest <= 0.0 {
        return Ok(());
    }
    image.wb_coeffs = balance.map(|v| v / smallest);
    let limits = image.wb_coeffs.map(|v| 1.0 / v);
    // Black becomes 0 and white 1. Developing repeats this without effect.
    image.apply_scaling()?;
    let color_at: Box<dyn Fn(usize, usize) -> usize> = match &image.photometric {
        RawPhotometricInterpretation::Cfa(config) if config.cfa.is_rgb() => {
            let cfa = config.cfa.clone();
            Box::new(move |row, column| cfa.color_at(row, column))
        }
        RawPhotometricInterpretation::LinearRaw if image.cpp == 3 => {
            Box::new(|_, column| column % 3)
        }
        _ => return Ok(()),
    };
    if let RawImageData::Float(data) = &mut image.data {
        for (row, line) in data.chunks_mut(image.width * image.cpp).enumerate() {
            for (column, value) in line.iter_mut().enumerate() {
                *value = value.min(limits[color_at(row, column)]);
            }
        }
    }
    Ok(())
}

/// Converts a raw file to DNG with lossless compression.
pub fn convert_to_dng(source: &Path, target: &Path, raw: &RawConfig) -> Result<()> {
    let mut temporary = target.as_os_str().to_owned();
    temporary.push(".part");
    let temporary = PathBuf::from(temporary);
    let params = ConvertParams::default()
        .with_embedded(raw.dng_embed_original)
        .with_software(concat!("FocusStacker ", env!("CARGO_PKG_VERSION")).into());
    let write = || -> Result<()> {
        let file = File::create(&temporary).map_err(|e| Error::io(&temporary, e))?;
        let mut writer = BufWriter::new(file);
        guarded(source, || convert_raw_file(source, &mut writer, &params)).map_err(|message| {
            Error::Encode {
                path: target.into(),
                message,
            }
        })?;
        writer.flush().map_err(|e| Error::io(&temporary, e))?;
        drop(writer);
        std::fs::rename(&temporary, target).map_err(|e| Error::io(target, e))
    };
    let result = write();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// `rawler` panics on some damaged files. One bad file must not end a whole batch.
fn guarded<T>(
    path: &Path,
    work: impl FnOnce() -> rawler::Result<T>,
) -> std::result::Result<T, String> {
    match catch_unwind(AssertUnwindSafe(work)) {
        Ok(result) => result.map_err(|e| e.to_string()),
        Err(_) => Err(format!("{} ist beschädigt", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::read_frame;

    const WIDTH: usize = 64;
    const HEIGHT: usize = 48;

    enum Value {
        Short(Vec<u16>),
        Long(u32),
        Bytes(u16, Vec<u8>),
    }

    /// One little-endian TIFF directory at `start`. Data that does not fit into an entry follows
    /// the directory, with offsets relative to `base`.
    fn directory(entries: &[(u16, Value)], start: usize, base: usize) -> Vec<u8> {
        let mut head = (entries.len() as u16).to_le_bytes().to_vec();
        let mut tail: Vec<u8> = Vec::new();
        let tail_start = start + 2 + entries.len() * 12 + 4 - base;
        for (tag, value) in entries {
            let (kind, count, mut bytes) = match value {
                Value::Short(v) => (
                    3u16,
                    v.len(),
                    v.iter().flat_map(|s| s.to_le_bytes()).collect(),
                ),
                Value::Long(v) => (4, 1, v.to_le_bytes().to_vec()),
                Value::Bytes(kind, v) => (*kind, v.len(), v.clone()),
            };
            head.extend(tag.to_le_bytes());
            head.extend(kind.to_le_bytes());
            head.extend((count as u32).to_le_bytes());
            if bytes.len() <= 4 {
                bytes.resize(4, 0);
                head.extend(bytes);
            } else {
                head.extend(((tail_start + tail.len()) as u32).to_le_bytes());
                tail.extend(bytes);
            }
        }
        head.extend([0; 4]);
        head.extend(tail);
        head
    }

    /// A minimal uncompressed ORF of an E-M1 Mark III showing an evenly grey surface
    /// that reflects the share `light` of white: the red and
    /// blue pixels are darker by exactly the white balance factors 2.0 and 1.6.
    fn write_orf(path: &Path, orientation: u16, light: f64) {
        const BLACK: u16 = 256;
        let level = |fraction: f64| {
            (f64::from(BLACK) + fraction * f64::from(4000 - BLACK))
                .round()
                .min(4095.0) as u16
        };
        let pixels: Vec<u8> = (0..WIDTH * HEIGHT)
            .flat_map(|i| {
                let value = match (i / WIDTH % 2, i % WIDTH % 2) {
                    (0, 0) => level(light / 2.0),
                    (1, 1) => level(light / 1.6),
                    _ => level(light),
                };
                (value << 4).to_le_bytes()
            })
            .collect();

        let text = |s: &str| Value::Bytes(2, [s.as_bytes(), b"\0"].concat());
        let main = |exif: u32, strip: u32| {
            directory(
                &[
                    (0x0100, Value::Long(WIDTH as u32)),
                    (0x0101, Value::Long(HEIGHT as u32)),
                    (0x010f, text("OLYMPUS CORPORATION")),
                    (0x0110, text("E-M1MarkIII")),
                    (0x0111, Value::Long(strip)),
                    (0x0112, Value::Short(vec![orientation])),
                    (0x0117, Value::Long(pixels.len() as u32)),
                    (0x8769, Value::Long(exif)),
                ],
                8,
                0,
            )
        };
        let exif_start = 8 + main(0, 0).len();
        // The maker note follows the only entry of the EXIF directory.
        let note_start = exif_start + 2 + 12 + 4;
        let note_main = |processing: u32| {
            directory(
                &[
                    (0x1017, Value::Short(vec![512])),
                    (0x1018, Value::Short(vec![410])),
                    (0x2040, Value::Long(processing)),
                ],
                note_start + 12,
                0,
            )
        };
        let processing_start = 12 + note_main(0).len();
        let processing = directory(
            &[
                (0x0600, Value::Short(vec![BLACK; 4])),
                (0x0611, Value::Short(vec![12])),
            ],
            note_start + processing_start,
            note_start,
        );
        let note = [
            b"OLYMPUS\0II\x03\0".to_vec(),
            note_main(processing_start as u32),
            processing,
        ]
        .concat();
        let exif = directory(&[(0x927c, Value::Bytes(7, note))], exif_start, 0);
        let strip = exif_start + exif.len();
        let file = [
            b"IIRO\x08\0\0\0".to_vec(),
            main(exif_start as u32, strip as u32),
            exif,
            pixels,
        ]
        .concat();
        std::fs::write(path, file).unwrap();
    }

    fn centre(frame: &Frame) -> [f32; 3] {
        frame
            .image
            .pixel(frame.image.width() / 2, frame.image.height() / 2)
    }

    #[test]
    fn develops_an_orf_and_its_dng_copy_alike() {
        let dir = tempfile::tempdir().unwrap();
        let orf = dir.path().join("P1010001.ORF");
        write_orf(&orf, 6, 0.4);
        let raw = RawConfig::default();
        let frame = read_frame(&orf, &raw, &Times::default()).unwrap();
        assert_eq!(frame.metadata.orientation, 6);
        // sRGB value of 40 % linear light
        let expected = (1.055 * 0.4f32.powf(1.0 / 2.4) - 0.055) * MAX_VALUE;
        for value in centre(&frame) {
            assert!(
                (value - expected).abs() < 0.01 * expected,
                "{:?} instead of {expected}",
                centre(&frame)
            );
        }

        let linear = RawConfig {
            output_gamma: OutputGamma::Linear,
            ..raw.clone()
        };
        let value = centre(&read_frame(&orf, &linear, &Times::default()).unwrap())[1];
        assert!((value - 0.4 * MAX_VALUE).abs() < 300.0, "{value}");

        let dng = dir.path().join("P1010001.dng");
        convert_to_dng(&orf, &dng, &raw).unwrap();
        let copy = read_frame(&dng, &raw, &Times::default()).unwrap();
        assert_eq!(copy.metadata.orientation, 6);
        assert_eq!(
            (copy.image.width(), copy.image.height()),
            (frame.image.width(), frame.image.height())
        );
        let largest = copy
            .image
            .data()
            .iter()
            .zip(frame.image.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(largest < 20.0, "difference {largest}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn overexposed_areas_are_white() {
        let dir = tempfile::tempdir().unwrap();
        let orf = dir.path().join("a.orf");
        write_orf(&orf, 1, 1.7);
        let dng = dir.path().join("a.dng");
        convert_to_dng(&orf, &dng, &RawConfig::default()).unwrap();
        for path in [orf, dng] {
            let color =
                centre(&read_frame(&path, &RawConfig::default(), &Times::default()).unwrap());
            assert!(color.iter().all(|v| *v > 0.999 * MAX_VALUE), "{color:?}");
        }
    }

    #[test]
    fn damaged_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.orf");
        write_orf(&path, 1, 0.4);
        let bytes = std::fs::read(&path).unwrap();
        for length in [0, 10, 100, 250, 300, bytes.len() / 2] {
            std::fs::write(&path, &bytes[..length]).unwrap();
            assert!(
                read_frame(&path, &RawConfig::default(), &Times::default()).is_err(),
                "{length} bytes"
            );
            let target = dir.path().join("a.dng");
            assert!(convert_to_dng(&path, &target, &RawConfig::default()).is_err());
            assert!(!target.exists());
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
