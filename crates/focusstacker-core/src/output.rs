use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use tiff::encoder::{Compression, DeflateLevel, TiffEncoder, colortype};
use tiff::tags::Tag;

use crate::image::Image;
use crate::{Error, Result};

/// Writes a 16-bit RGB TIFF. The file appears under its name only once it is complete, so an
/// interrupted run never leaves a result that looks finished.
pub fn write_tiff16(
    path: &Path,
    image: &Image,
    icc_profile: Option<&[u8]>,
    orientation: u16,
) -> Result<()> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".part");
    let temporary = PathBuf::from(temporary);
    let result = write(&temporary, image, icc_profile, orientation)
        .and_then(|()| std::fs::rename(&temporary, path).map_err(|e| Error::io(path, e)));
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

fn write(path: &Path, image: &Image, icc_profile: Option<&[u8]>, orientation: u16) -> Result<()> {
    let fail = |e: tiff::TiffError| Error::Encode {
        path: path.into(),
        message: e.to_string(),
    };
    let file = File::create(path).map_err(|e| Error::io(path, e))?;
    let mut buffer = BufWriter::new(file);
    {
        let mut encoder = TiffEncoder::new(&mut buffer)
            .map_err(fail)?
            .with_compression(Compression::Deflate(DeflateLevel::Balanced));
        let mut tiff = encoder
            .new_image::<colortype::RGB16>(image.width() as u32, image.height() as u32)
            .map_err(fail)?;
        tiff.encoder()
            .write_tag(Tag::Orientation, orientation)
            .map_err(fail)?;
        if let Some(icc) = icc_profile {
            tiff.encoder()
                .write_tag(Tag::IccProfile, icc)
                .map_err(fail)?;
        }
        tiff.write_data(&image.to_u16()).map_err(fail)?;
    }
    buffer.flush().map_err(|e| Error::io(path, e))
}

/// Writes a 16-bit PNG without metadata, for synthetic stacks.
pub fn write_png16(path: &Path, image: &Image) -> Result<()> {
    let fail = |e: png::EncodingError| Error::Encode {
        path: path.into(),
        message: e.to_string(),
    };
    let file = File::create(path).map_err(|e| Error::io(path, e))?;
    let mut encoder = png::Encoder::new(
        BufWriter::new(file),
        image.width() as u32,
        image.height() as u32,
    );
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder.set_compression(png::Compression::Fast);
    let bytes: Vec<u8> = image
        .to_u16()
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let mut writer = encoder.write_header().map_err(fail)?;
    writer.write_image_data(&bytes).map_err(fail)?;
    writer.finish().map_err(fail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiff::decoder::{Decoder, DecodingResult};

    #[test]
    fn round_trip_keeps_16_bits_and_profile() {
        let (w, h) = (130, 70);
        let data = (0..w * h * 3).map(|i| (i * 7 % 65536) as f32).collect();
        let image = Image::from_data(w, h, data);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("käfer.v2.tif");
        write_tiff16(&path, &image, Some(b"profil"), 6).unwrap();

        let mut decoder = Decoder::new(File::open(&path).unwrap()).unwrap();
        assert_eq!(decoder.dimensions().unwrap(), (w as u32, h as u32));
        assert_eq!(decoder.colortype().unwrap(), tiff::ColorType::RGB(16));
        assert_eq!(decoder.get_tag_u8_vec(Tag::IccProfile).unwrap(), b"profil");
        assert_eq!(decoder.get_tag_u32(Tag::Orientation).unwrap(), 6);
        let DecodingResult::U16(pixels) = decoder.read_image().unwrap() else {
            panic!("not 16 bit")
        };
        assert_eq!(pixels, image.to_u16());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn values_are_rounded_and_clipped() {
        let image = Image::from_data(1, 1, vec![-5.0, 1.6, 70000.0]);
        assert_eq!(image.to_u16(), [0, 2, 65535]);
    }
}
