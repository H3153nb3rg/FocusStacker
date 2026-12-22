use std::borrow::Cow;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};

use rawler::exif::Exif;
use rawler::tags::ExifTag;
use tiff::TiffResult;
use tiff::encoder::{
    Compression, DeflateLevel, DirectoryEncoder, TiffEncoder, TiffKindStandard, TiffValue,
    colortype,
};
use tiff::tags::{Tag, Type};

use crate::image::Image;
use crate::metadata::Metadata;
use crate::{Error, Result};

/// Writes a 16-bit RGB TIFF. The file appears under its name only once it is complete, so an
/// interrupted run never leaves a result that looks finished.
pub fn write_tiff16(path: &Path, image: &Image, metadata: &Metadata) -> Result<()> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".part");
    let temporary = PathBuf::from(temporary);
    let result = write(&temporary, image, metadata, false)
        .and_then(|()| std::fs::rename(&temporary, path).map_err(|e| Error::io(path, e)));
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// "ImageSourceData", where Photoshop keeps layers.
pub(crate) const LAYER_TAG: u16 = 37724;

/// Writes directly to `path`. The layer tag holds a placeholder that must be replaced.
pub(crate) fn write_tiff_with_layer_tag(
    path: &Path,
    image: &Image,
    metadata: &Metadata,
) -> Result<()> {
    write(path, image, metadata, true)
}

fn write(path: &Path, image: &Image, metadata: &Metadata, layers: bool) -> Result<()> {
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
        let exif = match &metadata.camera {
            Some(camera) => {
                let mut directory = encoder.extra_directory().map_err(fail)?;
                write_exif(&mut directory, &camera.exif).map_err(fail)?;
                Some(directory.finish_with_offsets().map_err(fail)?.offset)
            }
            None => None,
        };
        let mut tiff = encoder
            .new_image::<colortype::RGB16>(image.width() as u32, image.height() as u32)
            .map_err(fail)?;
        tiff.encoder()
            .write_tag(Tag::Orientation, metadata.orientation)
            .map_err(fail)?;
        tiff.encoder()
            .write_tag(
                Tag::Software,
                concat!("FocusStacker ", env!("CARGO_PKG_VERSION")),
            )
            .map_err(fail)?;
        if let (Some(camera), Some(exif)) = (&metadata.camera, exif) {
            let directory = tiff.encoder();
            directory
                .write_tag(Tag::ExifDirectory, exif)
                .map_err(fail)?;
            for (tag, value) in [
                (Tag::Make, Some(&camera.make)),
                (Tag::Model, Some(&camera.model)),
                (Tag::Artist, camera.exif.artist.as_ref()),
                (Tag::Copyright, camera.exif.copyright.as_ref()),
                (Tag::DateTime, camera.exif.modify_date.as_ref()),
            ] {
                write_text(directory, tag, value).map_err(fail)?;
            }
        }
        if let Some(icc) = &metadata.icc_profile {
            tiff.encoder()
                .write_tag(Tag::IccProfile, &icc[..])
                .map_err(fail)?;
        }
        if layers {
            // Longer than four bytes, so that the entry holds a position.
            tiff.encoder()
                .write_tag(Tag::Unknown(LAYER_TAG), Undefined([0; 8]))
                .map_err(fail)?;
        }
        tiff.write_data(&image.to_u16()).map_err(fail)?;
    }
    buffer.flush().map_err(|e| Error::io(path, e))
}

struct Undefined<const N: usize>([u8; N]);

impl<const N: usize> TiffValue for Undefined<N> {
    const BYTE_LEN: u8 = 1;
    const FIELD_TYPE: Type = Type::UNDEFINED;

    fn count(&self) -> usize {
        self.0.len()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.0)
    }
}

struct Rationals([[u32; 2]; 4]);

impl TiffValue for Rationals {
    const BYTE_LEN: u8 = 8;
    const FIELD_TYPE: Type = Type::RATIONAL;

    fn count(&self) -> usize {
        self.0.len()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(bytemuck::cast_slice(&self.0))
    }
}

type Directory<'a, W> = DirectoryEncoder<'a, W, TiffKindStandard>;

/// The format only allows ASCII. Empty fields are left out.
fn write_text<W: Write + Seek>(
    directory: &mut Directory<W>,
    tag: Tag,
    value: Option<&String>,
) -> TiffResult<()> {
    let text: String = value
        .map(|value| value.trim_matches(['\0', ' ']))
        .unwrap_or_default()
        .chars()
        .map(|c| if c.is_ascii() && c != '\0' { c } else { '?' })
        .collect();
    if text.is_empty() {
        return Ok(());
    }
    directory.write_tag(tag, &text[..])
}

/// Exposure, time and lens. The position is not included, and neither are values that no
/// longer hold for the result, such as the distance.
fn write_exif<W: Write + Seek>(directory: &mut Directory<W>, exif: &Exif) -> TiffResult<()> {
    let tag = |tag: ExifTag| Tag::Unknown(tag.into());
    directory.write_tag(Tag::ExifVersion, Undefined(*b"0231"))?;
    for (name, value) in [
        (ExifTag::ExposureTime, &exif.exposure_time),
        (ExifTag::FNumber, &exif.fnumber),
        (ExifTag::MaxApertureValue, &exif.max_aperture_value),
        (ExifTag::FocalLength, &exif.focal_length),
    ] {
        if let Some(value) = value {
            let value = tiff::encoder::Rational {
                n: value.n,
                d: value.d,
            };
            directory.write_tag(tag(name), value)?;
        }
    }
    if let Some(value) = &exif.exposure_bias {
        let value = tiff::encoder::SRational {
            n: value.n,
            d: value.d,
        };
        directory.write_tag(tag(ExifTag::ExposureBiasValue), value)?;
    }
    for (name, value) in [
        (ExifTag::ISOSpeedRatings, exif.iso_speed_ratings),
        (ExifTag::SensitivityType, exif.sensitivity_type),
        (ExifTag::ExposureProgram, exif.exposure_program),
        (ExifTag::MeteringMode, exif.metering_mode),
        (ExifTag::LightSource, exif.light_source),
        (ExifTag::Flash, exif.flash),
        (ExifTag::ExposureMode, exif.exposure_mode),
        (ExifTag::WhiteBalance, exif.white_balance),
    ] {
        if let Some(value) = value {
            directory.write_tag(tag(name), value)?;
        }
    }
    for (name, value) in [
        (ExifTag::DateTimeOriginal, &exif.date_time_original),
        (ExifTag::CreateDate, &exif.create_date),
        (ExifTag::OffsetTime, &exif.offset_time),
        (ExifTag::OffsetTimeOriginal, &exif.offset_time_original),
        (ExifTag::OffsetTimeDigitized, &exif.offset_time_digitized),
        (ExifTag::SerialNumber, &exif.serial_number),
        (ExifTag::LensMake, &exif.lens_make),
        (ExifTag::LensModel, &exif.lens_model),
        (ExifTag::LensSerialNumber, &exif.lens_serial_number),
    ] {
        write_text(directory, tag(name), value.as_ref())?;
    }
    if let Some(range) = &exif.lens_spec {
        let value = Rationals(range.map(|v| [v.n, v.d]));
        directory.write_tag(tag(ExifTag::LensSpecification), value)?;
    }
    Ok(())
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
    use rawler::decoders::RawMetadata;
    use rawler::formats::tiff::Rational;
    use tiff::decoder::{Decoder, DecodingResult};

    #[test]
    fn round_trip_keeps_16_bits_and_profile() {
        let (w, h) = (130, 70);
        let data = (0..w * h * 3).map(|i| (i * 7 % 65536) as f32).collect();
        let image = Image::from_data(w, h, data);
        let camera = RawMetadata {
            make: "Olympus".into(),
            model: "E-M1 Mark III".into(),
            exif: Exif {
                artist: Some("Käfer".into()),
                fnumber: Some(Rational::new(35, 10)),
                iso_speed_ratings: Some(200),
                lens_spec: Some(
                    [(60, 1), (60, 1), (28, 10), (28, 10)].map(|(n, d)| Rational::new(n, d)),
                ),
                ..Default::default()
            },
            ..Default::default()
        };
        let metadata = Metadata {
            icc_profile: Some(b"profil".to_vec()),
            orientation: 6,
            camera: Some(Box::new(camera)),
        };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("käfer.v2.tif");
        write_tiff16(&path, &image, &metadata).unwrap();

        let mut decoder = Decoder::new(File::open(&path).unwrap()).unwrap();
        assert_eq!(decoder.dimensions().unwrap(), (w as u32, h as u32));
        assert_eq!(decoder.colortype().unwrap(), tiff::ColorType::RGB(16));
        assert_eq!(decoder.get_tag_u8_vec(Tag::IccProfile).unwrap(), b"profil");
        assert_eq!(decoder.get_tag_u32(Tag::Orientation).unwrap(), 6);
        assert_eq!(decoder.get_tag_ascii_string(Tag::Artist).unwrap(), "K?fer");
        assert_eq!(
            decoder.get_tag_ascii_string(Tag::Model).unwrap(),
            "E-M1 Mark III"
        );
        let exif = decoder
            .get_tag(Tag::ExifDirectory)
            .unwrap()
            .into_ifd_pointer()
            .unwrap();
        let exif = decoder.read_directory(exif).unwrap();
        let mut tags = decoder.read_directory_tags(&exif);
        let mut number = |tag: ExifTag| {
            let value = tags.find_tag(Tag::Unknown(tag.into())).unwrap().unwrap();
            format!("{value:?}")
        };
        assert!(number(ExifTag::ISOSpeedRatings).contains("200"));
        assert!(number(ExifTag::FNumber).contains("35"));
        assert!(number(ExifTag::LensSpecification).contains("60"));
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
