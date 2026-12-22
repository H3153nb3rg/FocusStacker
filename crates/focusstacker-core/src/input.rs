//! Image readers. A new input format is one more `ImageReader` in `READERS`.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use crate::config::RawConfig;
use crate::image::Image;
use crate::metadata::Metadata;
use crate::raw::RawReader;
use crate::timing::Times;
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct Frame {
    pub image: Image,
    pub metadata: Metadata,
}

pub trait ImageReader: Sync {
    /// Lower-case extensions without the dot.
    fn extensions(&self) -> &'static [&'static str];
    fn read(&self, path: &Path, raw: &RawConfig, times: &Times) -> Result<Frame>;
}

static READERS: &[&dyn ImageReader] = &[&PngReader, &RawReader];

fn reader_for(path: &Path) -> Option<&'static dyn ImageReader> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    READERS
        .iter()
        .copied()
        .find(|reader| reader.extensions().contains(&extension.as_str()))
}

pub fn is_supported(path: &Path) -> bool {
    reader_for(path).is_some()
}

pub fn supported_extensions() -> Vec<&'static str> {
    READERS
        .iter()
        .flat_map(|reader| reader.extensions())
        .copied()
        .collect()
}

pub fn read_frame(path: &Path, raw: &RawConfig, times: &Times) -> Result<Frame> {
    reader_for(path)
        .ok_or_else(|| Error::UnsupportedFormat(path.into()))?
        .read(path, raw, times)
}

struct PngReader;

impl ImageReader for PngReader {
    fn extensions(&self) -> &'static [&'static str] {
        &["png"]
    }

    fn read(&self, path: &Path, _raw: &RawConfig, _times: &Times) -> Result<Frame> {
        let fail = |message: String| Error::Decode {
            path: path.into(),
            message,
        };
        let file = File::open(path).map_err(|e| Error::io(path, e))?;
        let mut decoder = png::Decoder::new(BufReader::new(file));
        // Palettes and 1 to 4 bit samples become 8 bit, 16 bit samples stay as they are.
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info().map_err(|e| fail(e.to_string()))?;
        let size = reader
            .output_buffer_size()
            .ok_or_else(|| fail("Bild ist zu groß".into()))?;
        let mut buffer = vec![0; size];
        let info = reader
            .next_frame(&mut buffer)
            .map_err(|e| fail(e.to_string()))?;
        buffer.truncate(info.buffer_size());

        let samples: Vec<f32> = match info.bit_depth {
            png::BitDepth::Sixteen => buffer
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from(u16::from_be_bytes(b)))
                .collect(),
            // 255 * 257 = 65535
            png::BitDepth::Eight => buffer.iter().map(|&b| f32::from(b) * 257.0).collect(),
            other => return Err(fail(format!("unerwartete Bittiefe {other:?}"))),
        };
        // Focus stacks have no transparency: an alpha channel is dropped.
        let data = match info.color_type {
            png::ColorType::Rgb => samples,
            png::ColorType::Rgba => samples
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect(),
            png::ColorType::Grayscale => samples.iter().flat_map(|&v| [v; 3]).collect(),
            png::ColorType::GrayscaleAlpha => samples
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|p| [p[0]; 3])
                .collect(),
            other => return Err(fail(format!("unerwarteter Farbtyp {other:?}"))),
        };
        let icc_profile = reader.info().icc_profile.as_ref().map(|icc| icc.to_vec());
        Ok(Frame {
            image: Image::from_data(info.width as usize, info.height as usize, data),
            metadata: Metadata {
                icc_profile,
                orientation: 1,
                camera: None,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(path: &Path, color: png::ColorType, depth: png::BitDepth, bytes: &[u8]) {
        let mut encoder = png::Encoder::new(File::create(path).unwrap(), 2, 1);
        encoder.set_color(color);
        encoder.set_depth(depth);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(bytes).unwrap();
    }

    #[test]
    fn reads_every_layout_on_the_16_bit_scale() {
        use png::{BitDepth::*, ColorType::*};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("Bild.PNG");
        let cases: [(png::ColorType, png::BitDepth, &[u8], [f32; 6]); 5] = [
            (
                Rgb,
                Sixteen,
                &[0, 1, 1, 0, 255, 255, 0, 2, 0, 3, 0, 4],
                [1.0, 256.0, 65535.0, 2.0, 3.0, 4.0],
            ),
            (
                Rgb,
                Eight,
                &[0, 1, 255, 2, 3, 4],
                [0.0, 257.0, 65535.0, 514.0, 771.0, 1028.0],
            ),
            (
                Rgba,
                Eight,
                &[1, 1, 1, 9, 2, 2, 2, 9],
                [257.0, 257.0, 257.0, 514.0, 514.0, 514.0],
            ),
            (
                Grayscale,
                Eight,
                &[1, 2],
                [257.0, 257.0, 257.0, 514.0, 514.0, 514.0],
            ),
            (
                GrayscaleAlpha,
                Eight,
                &[1, 9, 2, 9],
                [257.0, 257.0, 257.0, 514.0, 514.0, 514.0],
            ),
        ];
        for (color, depth, bytes, expected) in cases {
            write(&path, color, depth, bytes);
            assert_eq!(
                read_frame(&path, &RawConfig::default(), &Times::default())
                    .unwrap()
                    .image
                    .data(),
                expected,
                "{color:?}"
            );
        }
    }

    #[test]
    fn broken_and_unknown_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("kaputt.png");
        std::fs::write(&path, b"kein Bild").unwrap();
        assert!(matches!(
            read_frame(&path, &RawConfig::default(), &Times::default()),
            Err(Error::Decode { .. })
        ));
        assert!(matches!(
            read_frame(Path::new("a.jpg"), &RawConfig::default(), &Times::default()),
            Err(Error::UnsupportedFormat(_))
        ));
    }
}
