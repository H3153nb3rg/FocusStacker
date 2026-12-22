//! What a result keeps from its reference frame besides the pixels.

use rawler::decoders::RawMetadata;

use crate::config::OutputGamma;

#[derive(Debug, Clone)]
pub struct Metadata {
    pub icc_profile: Option<Vec<u8>>,
    /// TIFF orientation tag. The pixels are not rotated: a camera that points down may report a
    /// different orientation for single frames of one stack.
    pub orientation: u16,
    /// Camera, lens and exposure of a raw file.
    pub camera: Option<Box<RawMetadata>>,
}

/// Color profile of developed raw files: the sRGB primaries with the chosen gamma.
pub fn color_profile(gamma: OutputGamma) -> Vec<u8> {
    let (name, curve) = match gamma {
        OutputGamma::Srgb => {
            // ((X + 0.055) / 1.055) ^ 2.4, and X / 12.92 up to 0.04045
            let values = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045];
            let mut curve = b"para\0\0\0\0\0\x03\0\0".to_vec();
            curve.extend(values.iter().flat_map(|v| fixed(*v)));
            ("sRGB", curve)
        }
        OutputGamma::Linear => ("sRGB linear", b"curv\0\0\0\0\0\0\0\0".to_vec()),
    };
    // Adapted to D50, as the format demands.
    let xyz = |values: [f64; 3]| [b"XYZ \0\0\0\0".to_vec(), numbers(&values)].concat();
    let adaptation = numbers(&[
        1.047_882, 0.022_919, -0.050_216, 0.029_587, 0.990_479, -0.017_059, -0.009_232, 0.015_076,
        0.751_678,
    ]);
    let tags: [(&[u8; 4], Vec<u8>); 10] = [
        (b"desc", text(name)),
        (b"cprt", text("CC0")),
        (b"wtpt", xyz([0.964_203, 1.0, 0.824_905])),
        (b"chad", [b"sf32\0\0\0\0".to_vec(), adaptation].concat()),
        (b"rXYZ", xyz([0.436_066, 0.222_488, 0.013_916])),
        (b"gXYZ", xyz([0.385_147, 0.716_873, 0.097_076])),
        (b"bXYZ", xyz([0.143_066, 0.060_608, 0.714_096])),
        (b"rTRC", curve.clone()),
        (b"gTRC", curve.clone()),
        (b"bTRC", curve),
    ];

    const HEADER: usize = 128;
    let mut table = (tags.len() as u32).to_be_bytes().to_vec();
    let mut data = Vec::new();
    let start = HEADER + 4 + 12 * tags.len();
    for (tag, mut value) in tags {
        table.extend(tag);
        table.extend(((start + data.len()) as u32).to_be_bytes());
        table.extend((value.len() as u32).to_be_bytes());
        value.resize(value.len().next_multiple_of(4), 0);
        data.extend(value);
    }
    let mut profile = vec![0; HEADER];
    let mut set = |at: usize, value: &[u8]| profile[at..at + value.len()].copy_from_slice(value);
    set(0, &((start + data.len()) as u32).to_be_bytes());
    set(8, &[4, 0x30, 0, 0]);
    set(12, b"mntrRGB XYZ ");
    // 1 January 2026
    set(24, &[0x07, 0xea, 0, 1, 0, 1]);
    set(36, b"acsp");
    set(68, &numbers(&[0.964_203, 1.0, 0.824_905]));
    [profile, table, data].concat()
}

fn fixed(value: f64) -> [u8; 4] {
    ((value * 65536.0).round() as i32).to_be_bytes()
}

fn numbers(values: &[f64]) -> Vec<u8> {
    values.iter().flat_map(|v| fixed(*v)).collect()
}

fn text(value: &str) -> Vec<u8> {
    let encoded: Vec<u8> = value.encode_utf16().flat_map(u16::to_be_bytes).collect();
    let mut result = b"mluc\0\0\0\0\0\0\0\x01\0\0\0\x0cenUS".to_vec();
    result.extend((encoded.len() as u32).to_be_bytes());
    result.extend(28u32.to_be_bytes());
    result.extend(encoded);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_are_consistent() {
        for gamma in [OutputGamma::Srgb, OutputGamma::Linear] {
            let profile = color_profile(gamma);
            let number =
                |at: usize| u32::from_be_bytes(profile[at..at + 4].try_into().unwrap()) as usize;
            assert_eq!(number(0), profile.len());
            assert_eq!(&profile[36..40], b"acsp");
            for i in 0..number(128) {
                let (start, length) = (number(136 + 12 * i), number(140 + 12 * i));
                assert!(start % 4 == 0 && start + length <= profile.len());
            }
        }
    }
}
