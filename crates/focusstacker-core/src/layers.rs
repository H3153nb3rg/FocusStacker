//! Writes the result and the aligned frames as layers of one TIFF for retouching.
//!
//! The file is an ordinary TIFF with the result. The layers are in the tag "ImageSourceData",
//! in the format of Photoshop documents. Compressed frames wait in a temporary file, because
//! together they are larger than the memory.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use rayon::prelude::*;

use crate::image::{CHANNELS, Image};
use crate::metadata::Metadata;
use crate::output::{LAYER_TAG, write_tiff_with_layer_tag};
use crate::{Error, Result};

/// A TIFF ends at 4 GiB.
const LARGEST_FILE: u64 = u32::MAX as u64;

struct Layer {
    index: usize,
    name: String,
    /// Position in the temporary file.
    start: u64,
    /// Bytes for transparency, red, green and blue.
    sizes: [u64; CHANNELS + 1],
}

impl Layer {
    fn size(&self) -> u64 {
        self.sizes.iter().sum()
    }
}

pub struct LayerFile {
    path: PathBuf,
    temporary: PathBuf,
    file: BufWriter<File>,
    layers: Vec<Layer>,
    end: u64,
    largest: u64,
}

impl Drop for LayerFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.temporary);
    }
}

impl LayerFile {
    pub fn create(path: PathBuf) -> Result<Self> {
        let mut temporary = path.as_os_str().to_owned();
        temporary.push(".frames.part");
        let temporary = PathBuf::from(temporary);
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&temporary)
            .map_err(|e| Error::io(&temporary, e))?;
        Ok(Self {
            path,
            temporary,
            file: BufWriter::new(file),
            layers: Vec::new(),
            end: 0,
            largest: LARGEST_FILE,
        })
    }

    /// Adds a frame that is already aligned. `index` is its place in the stack.
    pub fn add(&mut self, index: usize, name: &str, image: &Image, orientation: u16) -> Result<()> {
        let channels = compress(&image.upright(orientation)).map_err(|e| self.fail(e))?;
        let mut sizes = [0; CHANNELS + 1];
        for (size, channel) in sizes.iter_mut().zip(&channels) {
            *size = channel.len() as u64;
            self.file.write_all(channel).map_err(|e| self.fail(e))?;
        }
        self.layers.push(Layer {
            index,
            name: name.into(),
            start: self.end,
            sizes,
        });
        self.end += sizes.iter().sum::<u64>();
        Ok(())
    }

    fn fail(&self, error: std::io::Error) -> Error {
        Error::io(&self.temporary, error)
    }

    /// Writes the file with the result as the top layer. Returns the number of frames in it
    /// and the number added. If not all fit, every second, third and so on is kept.
    pub fn finish(mut self, result: &Image, metadata: &Metadata) -> Result<(usize, usize)> {
        const TOP: usize = usize::MAX;
        let result = result.upright(metadata.orientation);
        self.add(TOP, "Ergebnis", &result, 1)?;
        self.file.flush().map_err(|e| self.fail(e))?;
        // Photoshop lists the lowest layer first. The first frame lies below the result.
        self.layers
            .sort_by_key(|layer| std::cmp::Reverse(layer.index));
        let top = self.layers.remove(0);
        self.layers.reverse();

        let mut temporary = self.path.as_os_str().to_owned();
        temporary.push(".part");
        let temporary = PathBuf::from(temporary);
        let metadata = Metadata {
            orientation: 1,
            ..metadata.clone()
        };
        let written = write_tiff_with_layer_tag(&temporary, &result, &metadata)
            .and_then(|()| self.append(&temporary, &top, (result.width(), result.height())))
            .and_then(|count| {
                std::fs::rename(&temporary, &self.path).map_err(|e| Error::io(&self.path, e))?;
                Ok((count, self.layers.len()))
            });
        if written.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        written
    }

    fn append(&mut self, path: &Path, top: &Layer, size: (usize, usize)) -> Result<usize> {
        let fail = |e| Error::io(path, e);
        let mut file = File::options()
            .read(true)
            .write(true)
            .open(path)
            .map_err(fail)?;
        let start = file.seek(SeekFrom::End(0)).map_err(fail)?;
        // Values must start at an even position.
        let start = start + start % 2;
        let room = self.largest.saturating_sub(start + top.size() + MARGIN);
        let fits = |step: usize| {
            let frames = self.layers.iter().step_by(step);
            frames.map(|layer| layer.size() + MARGIN).sum::<u64>() <= room
        };
        let step = (1..=self.layers.len()).find(|step| fits(*step));
        let mut chosen: Vec<&Layer> = match step {
            Some(step) => self.layers.iter().step_by(step).collect(),
            None => Vec::new(),
        };
        let count = chosen.len();
        // From the lowest to the highest.
        chosen.reverse();
        chosen.push(top);

        let head = records(&chosen, size);
        let data: u64 = chosen.iter().map(|layer| layer.size()).sum();
        let length = head.len() as u64 + data;
        let length_even = length + length % 2;
        let mut target = BufWriter::new(&mut file);
        target.seek(SeekFrom::Start(start)).map_err(fail)?;
        let mut block = b"Adobe Photoshop Document Data Block\0MIB861rL".to_vec();
        block.extend((length_even as u32).to_le_bytes());
        block.extend(head);
        target.write_all(&block).map_err(fail)?;
        let source = self.file.get_mut();
        for layer in &chosen {
            source.seek(SeekFrom::Start(layer.start)).map_err(fail)?;
            let copied = std::io::copy(&mut source.take(layer.size()), &mut target);
            if copied.map_err(fail)? != layer.size() {
                return Err(fail(std::io::ErrorKind::UnexpectedEof.into()));
            }
        }
        let mut tail = vec![0; (length_even - length + (4 - length_even % 4) % 4) as usize];
        // Color of the masks, no patterns and the color of the filter mask: red at 50 %.
        let red = [0u16, 65535, 0, 0, 0, 50].map(u16::to_le_bytes).concat();
        tail.extend(b"MIB8ksML");
        tail.extend(14u32.to_le_bytes());
        tail.extend(&red);
        tail.extend([128, 0, 0, 0]);
        tail.extend(b"MIB8ttaP");
        tail.extend(0u32.to_le_bytes());
        tail.extend(b"MIB8ksMF");
        tail.extend(12u32.to_le_bytes());
        tail.extend(&red);
        target.write_all(&tail).map_err(fail)?;
        target.flush().map_err(fail)?;
        drop(target);
        let total = block.len() as u64 + data + tail.len() as u64;
        patch(&mut file, start as u32, total as u32).map_err(fail)?;
        Ok(count)
    }
}

/// More than the description of a layer needs.
const MARGIN: u64 = 1024;

/// Points the layer tag, which holds only a placeholder, to the block at `start`.
fn patch(file: &mut File, start: u32, size: u32) -> std::io::Result<()> {
    // The TIFF has the byte order of the computer.
    let mut read = |position: u64, bytes: &mut [u8]| {
        file.seek(SeekFrom::Start(position))?;
        file.read_exact(bytes)
    };
    let mut four = [0; 4];
    read(4, &mut four)?;
    let directory = u64::from(u32::from_ne_bytes(four));
    let mut two = [0; 2];
    read(directory, &mut two)?;
    for i in 0..u64::from(u16::from_ne_bytes(two)) {
        let entry = directory + 2 + 12 * i;
        read(entry, &mut two)?;
        if u16::from_ne_bytes(two) == LAYER_TAG {
            file.seek(SeekFrom::Start(entry + 4))?;
            file.write_all(&size.to_ne_bytes())?;
            return file.write_all(&start.to_ne_bytes());
        }
    }
    Err(std::io::ErrorKind::InvalidData.into())
}

/// Number of layers and the description of each.
fn records(layers: &[&Layer], (width, height): (usize, usize)) -> Vec<u8> {
    let mut bytes = (layers.len() as i16).to_le_bytes().to_vec();
    for layer in layers {
        for edge in [0, 0, height as u32, width as u32] {
            bytes.extend(edge.to_le_bytes());
        }
        bytes.extend((layer.sizes.len() as u16).to_le_bytes());
        for (channel, size) in (-1i16..).zip(layer.sizes) {
            bytes.extend(channel.to_le_bytes());
            bytes.extend((size as u32).to_le_bytes());
        }
        // Normal mode, opaque, visible.
        bytes.extend(b"MIB8mron");
        bytes.extend([255, 0, 8, 0]);
        let mut extra = vec![0; 8];
        // The short name only allows ASCII and 31 characters here, the long one follows.
        let short: Vec<u8> = layer
            .name
            .chars()
            .take(31)
            .map(|c| if c.is_ascii() { c as u8 } else { b'?' })
            .collect();
        extra.push(short.len() as u8);
        extra.extend(&short);
        extra.resize(extra.len().next_multiple_of(4), 0);
        let long: Vec<u16> = layer.name.encode_utf16().collect();
        extra.extend(b"MIB8inul");
        let size = 4 + 2 * long.len();
        extra.extend((size.next_multiple_of(4) as u32).to_le_bytes());
        extra.extend((long.len() as u32).to_le_bytes());
        extra.extend(long.iter().flat_map(|c| c.to_le_bytes()));
        extra.resize(extra.len() + size.next_multiple_of(4) - size, 0);
        bytes.extend((extra.len() as u32).to_le_bytes());
        bytes.extend(extra);
    }
    bytes
}

/// Transparency, red, green and blue, each with the number of the method in front: differences
/// between neighbours, then zlib.
fn compress(image: &Image) -> std::io::Result<Vec<Vec<u8>>> {
    let (width, values) = (image.width(), image.to_u16());
    (0..=CHANNELS)
        .into_par_iter()
        .map(|channel| {
            let mut bytes = 3u16.to_le_bytes().to_vec();
            let mut encoder = ZlibEncoder::new(&mut bytes, Compression::new(4));
            let mut line = Vec::with_capacity(2 * width);
            for row in values.chunks(CHANNELS * width) {
                line.clear();
                let mut previous = 0u16;
                for pixel in row.chunks(CHANNELS) {
                    let value = channel.checked_sub(1).map_or(u16::MAX, |c| pixel[c]);
                    line.extend(value.wrapping_sub(previous).to_be_bytes());
                    previous = value;
                }
                encoder.write_all(&line)?;
            }
            encoder.finish()?;
            Ok(bytes)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiff::decoder::{Decoder, DecodingResult};
    use tiff::tags::Tag;

    fn plain(value: u16) -> Image {
        let data = (0..7 * 5 * 3).map(|i| f32::from(value) + i as f32);
        Image::from_data(7, 5, data.collect())
    }

    /// Names of the layers and the red values of the topmost one.
    fn read(path: &Path) -> (Vec<String>, Vec<u16>) {
        let mut decoder = Decoder::new(File::open(path).unwrap()).unwrap();
        let block = decoder.get_tag_u8_vec(Tag::Unknown(LAYER_TAG)).unwrap();
        let DecodingResult::U16(image) = decoder.read_image().unwrap() else {
            panic!("not 16 bit")
        };
        assert_eq!(image, plain(500).to_u16());
        let number = |at: usize, size: usize| {
            let bytes = block[at..at + size].iter().rev();
            bytes.fold(0usize, |sum, byte| sum << 8 | usize::from(*byte))
        };
        assert_eq!(&block[36..44], b"MIB861rL");
        let count = number(48, 2);
        let mut at = 50;
        let (mut names, mut data, mut sizes) = (Vec::new(), 0, Vec::new());
        for _ in 0..count {
            assert_eq!((number(at + 8, 4), number(at + 12, 4)), (5, 7));
            data += sizes.iter().sum::<usize>();
            sizes = (0..4).map(|c| number(at + 20 + 6 * c, 4)).collect();
            let extra = at + 18 + 4 * 6 + 12;
            let name = extra + 4 + 8;
            let end = name + 1 + usize::from(block[name]);
            names.push(String::from_utf8(block[name + 1..end].to_vec()).unwrap());
            at = extra + 4 + number(extra, 4);
        }
        let red = at + data + sizes[0];
        assert_eq!(number(red, 2), 3);
        let mut bytes = Vec::new();
        flate2::read::ZlibDecoder::new(&block[red + 2..red + sizes[1]])
            .read_to_end(&mut bytes)
            .unwrap();
        let mut values: Vec<u16> = bytes
            .chunks(2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
            .collect();
        for row in values.chunks_mut(7) {
            for x in 1..7 {
                row[x] = row[x].wrapping_add(row[x - 1]);
            }
        }
        (names, values)
    }

    #[test]
    fn layers_can_be_read_again_and_are_thinned_out_if_too_large() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("a-layers.tif");
        let metadata = Metadata {
            icc_profile: None,
            orientation: 1,
            camera: None,
        };
        let red: Vec<u16> = plain(500).to_u16().into_iter().step_by(3).collect();
        let write = |largest: Option<u64>| {
            let mut file = LayerFile::create(path.clone()).unwrap();
            // The order in which the pipeline works.
            for index in [2, 3, 4, 1, 0] {
                let image = plain(100 * index as u16);
                file.add(index, &format!("käfer{index}"), &image, 1)
                    .unwrap();
            }
            file.largest = largest.unwrap_or(file.largest);
            let counts = file.finish(&plain(500), &metadata).unwrap();
            let left = std::fs::read_dir(directory.path()).unwrap().count();
            assert_eq!(left, 1, "temporary files must be removed");
            counts
        };
        assert_eq!(write(None), (5, 5));
        let (names, values) = read(&path);
        assert_eq!(
            names,
            ["k?fer4", "k?fer3", "k?fer2", "k?fer1", "k?fer0", "Ergebnis"]
        );
        assert_eq!(values, red);

        assert_eq!(write(Some(6000)), (3, 5));
        assert_eq!(read(&path).0, ["k?fer4", "k?fer2", "k?fer0", "Ergebnis"]);
        assert_eq!(write(Some(0)), (0, 5));
        assert_eq!(read(&path).0, ["Ergebnis"]);
    }
}
