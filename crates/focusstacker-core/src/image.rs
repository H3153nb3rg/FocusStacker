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
