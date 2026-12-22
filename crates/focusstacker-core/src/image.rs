use std::borrow::Cow;

use rayon::prelude::*;

use crate::filter::Real;

/// Interleaved RGB image. Values use the 16-bit scale (0 to 65535) in floating point, so that
/// intermediate steps neither round nor clip.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

pub const CHANNELS: usize = 3;
pub const MAX_VALUE: f32 = 65535.0;

impl Image {
    pub fn new(width: usize, height: usize) -> Self {
        Self::from_data(width, height, vec![0.0; width * height * CHANNELS])
    }

    pub fn from_data(width: usize, height: usize, data: Vec<f32>) -> Self {
        assert!(width > 0 && height > 0, "image must not be empty");
        assert_eq!(data.len(), width * height * CHANNELS);
        Self {
            width,
            height,
            data,
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn pixel(&self, x: usize, y: usize) -> [f32; CHANNELS] {
        let i = (y * self.width + x) * CHANNELS;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn set_pixel(&mut self, x: usize, y: usize, value: [f32; CHANNELS]) {
        let i = (y * self.width + x) * CHANNELS;
        self.data[i..i + CHANNELS].copy_from_slice(&value);
    }

    /// Turns and mirrors the image, so that the EXIF orientation becomes 1.
    pub fn upright(&self, orientation: u16) -> Cow<'_, Image> {
        let (w, h) = (self.width, self.height);
        let (width, height) = if (5..=8).contains(&orientation) {
            (h, w)
        } else {
            (w, h)
        };
        // Where the pixel at x, y of the upright image lies in this one.
        let source: fn(usize, usize, usize, usize) -> (usize, usize) = match orientation {
            2 => |x, y, w, _| (w - 1 - x, y),
            3 => |x, y, w, h| (w - 1 - x, h - 1 - y),
            4 => |x, y, _, h| (x, h - 1 - y),
            5 => |x, y, _, _| (y, x),
            6 => |x, y, _, h| (y, h - 1 - x),
            7 => |x, y, w, h| (w - 1 - y, h - 1 - x),
            8 => |x, y, w, _| (w - 1 - y, x),
            _ => return Cow::Borrowed(self),
        };
        let mut result = Self::new(width, height);
        let rows = result.data.par_chunks_mut(width * CHANNELS);
        rows.enumerate().for_each(|(y, row)| {
            for (x, pixel) in row.chunks_mut(CHANNELS).enumerate() {
                let (x, y) = source(x, y, w, h);
                pixel.copy_from_slice(&self.pixel(x, y));
            }
        });
        Cow::Owned(result)
    }

    /// Rounded and clipped to 16 bits.
    pub fn to_u16(&self) -> Vec<u16> {
        self.data
            .iter()
            .map(|v| v.round().clamp(0.0, MAX_VALUE) as u16)
            .collect()
    }

    pub fn luminance(&self) -> Vec<f32> {
        luminance(&self.data)
    }
}

/// Luminance of interleaved RGB with the weights that OpenCV uses for grayscale conversion.
pub fn luminance<T: Real>(data: &[T]) -> Vec<T> {
    data.as_chunks::<CHANNELS>()
        .0
        .par_iter()
        .with_min_len(4096)
        .map(gray)
        .collect()
}

pub fn gray<T: Real>(p: &[T; CHANNELS]) -> T {
    T::from_f64(0.299) * p[0] + T::from_f64(0.587) * p[1] + T::from_f64(0.114) * p[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn images_are_turned_upright() {
        // 1 2 3
        // 4 5 6
        let data = (1..=6).flat_map(|v| [v as f32; 3]).collect();
        let image = Image::from_data(3, 2, data);
        for (orientation, width, expected) in [
            (1, 3, [1, 2, 3, 4, 5, 6]),
            (2, 3, [3, 2, 1, 6, 5, 4]),
            (3, 3, [6, 5, 4, 3, 2, 1]),
            (4, 3, [4, 5, 6, 1, 2, 3]),
            (5, 2, [1, 4, 2, 5, 3, 6]),
            (6, 2, [4, 1, 5, 2, 6, 3]),
            (7, 2, [6, 3, 5, 2, 4, 1]),
            (8, 2, [3, 6, 2, 5, 1, 4]),
        ] {
            let upright = image.upright(orientation);
            assert_eq!(upright.width(), width);
            let values: Vec<u16> = upright.to_u16().into_iter().step_by(3).collect();
            assert_eq!(values, expected, "{orientation}");
        }
    }
}
