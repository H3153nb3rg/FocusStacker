//! When and how a photo was taken, read from the start of the file without decoding the image.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Place of a photo in the series of the camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Series {
    /// The camera does not tell.
    Unknown,
    /// Certainly not part of focus bracketing.
    Other,
    /// Number of the photo within focus bracketing, starting at 1.
    FocusBracketing(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Shot {
    pub camera: String,
    /// Seconds in the time of the camera. Only differences have a meaning.
    pub time: Option<f64>,
    pub exposure: f64,
    pub series: Series,
}

/// None if the file has no readable header.
pub fn read_shot(path: &Path) -> Option<Shot> {
    let mut file = Header::new(BufReader::new(File::open(path).ok()?))?;
    let start = file.number(4, 4)?;
    let main = file.directory(0, start)?;
    let text = |file: &mut Header<_>, entry: Option<Entry>| entry.and_then(|e| file.text(&e));
    let make = text(&mut file, find(&main, 0x010F)).unwrap_or_default();
    let model = text(&mut file, find(&main, 0x0110)).unwrap_or_default();
    // DNG keeps the EXIF entries in the same place.
    let exif = match find(&main, 0x8769) {
        Some(entry) => {
            let start = file.value(&entry, 0)?;
            file.directory(0, start)?
        }
        None => Vec::new(),
    };
    let time = text(&mut file, find(&exif, 0x9003)).and_then(|text| seconds(&text));
    let fraction = text(&mut file, find(&exif, 0x9291))
        .and_then(|text| format!("0.{}", text.trim()).parse::<f64>().ok())
        .unwrap_or(0.0);
    let exposure = find(&exif, 0x829A)
        .and_then(|entry| {
            let (over, under) = (
                file.number(entry.start, 4)?,
                file.number(entry.start + 4, 4)?,
            );
            (under > 0).then(|| over as f64 / under as f64)
        })
        .unwrap_or(0.0);
    let series = find(&exif, 0x927C)
        .and_then(|entry| olympus_series(&mut file, entry.start))
        .unwrap_or(Series::Unknown);
    Some(Shot {
        camera: format!("{make} {model}"),
        time: time.map(|time| time + fraction),
        exposure,
        series,
    })
}

/// Reads "DriveMode" from the camera settings in the notes of Olympus and OM System: the mode,
/// the number of the photo and a set of bits with the kinds of bracketing.
fn olympus_series<R: Read + Seek>(file: &mut Header<R>, notes: u64) -> Option<Series> {
    const CAMERA_SETTINGS: u16 = 0x2020;
    const DRIVE_MODE: u16 = 0x0600;
    const BRACKETING: u64 = 5;
    const FOCUS: u64 = 1 << 6;
    let name = file.bytes(notes, 9)?;
    let start = if name.starts_with(b"OLYMPUS\0") {
        12
    } else if name == b"OM SYSTEM" {
        16
    } else {
        return None;
    };
    // Offsets count from the start of the notes.
    let directory = file.directory(notes, start)?;
    let settings = file.value(&find(&directory, CAMERA_SETTINGS)?, 0)?;
    let settings = file.directory(notes, settings)?;
    let drive = find(&settings, DRIVE_MODE)?;
    let mode = file.value(&drive, 0)?;
    let focus = drive.count >= 3 && file.value(&drive, 2)? & FOCUS != 0;
    if mode != BRACKETING || !focus {
        return Some(Series::Other);
    }
    Some(Series::FocusBracketing(file.value(&drive, 1)? as u32))
}

/// Entry of a TIFF directory. `start` is the position of its values in the file.
#[derive(Clone, Copy)]
struct Entry {
    tag: u16,
    size: usize,
    count: u64,
    start: u64,
}

fn find(directory: &[Entry], tag: u16) -> Option<Entry> {
    directory.iter().copied().find(|entry| entry.tag == tag)
}

struct Header<R> {
    file: R,
    little_endian: bool,
}

impl<R: Read + Seek> Header<R> {
    fn new(mut file: R) -> Option<Self> {
        let mut order = [0; 2];
        file.read_exact(&mut order).ok()?;
        let little_endian = match &order {
            b"II" => true,
            b"MM" => false,
            _ => return None,
        };
        Some(Self {
            file,
            little_endian,
        })
    }

    fn bytes(&mut self, start: u64, count: usize) -> Option<Vec<u8>> {
        let mut bytes = vec![0; count];
        self.file.seek(SeekFrom::Start(start)).ok()?;
        self.file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    }

    fn number(&mut self, start: u64, size: usize) -> Option<u64> {
        let mut bytes = self.bytes(start, size)?;
        if self.little_endian {
            bytes.reverse();
        }
        Some(
            bytes
                .iter()
                .fold(0, |sum, byte| sum << 8 | u64::from(*byte)),
        )
    }

    fn value(&mut self, entry: &Entry, index: u64) -> Option<u64> {
        self.number(entry.start + index * entry.size as u64, entry.size)
    }

    fn text(&mut self, entry: &Entry) -> Option<String> {
        let bytes = self.bytes(entry.start, entry.count.min(256) as usize)?;
        let text = String::from_utf8_lossy(&bytes);
        Some(text.trim_end_matches('\0').trim().to_string())
    }

    fn directory(&mut self, base: u64, start: u64) -> Option<Vec<Entry>> {
        let start = base + start;
        let count = self.number(start, 2)?;
        (0..count)
            .map(|i| {
                let position = start + 2 + 12 * i;
                let size = match self.number(position + 2, 2)? {
                    3 | 8 => 2,
                    4 | 9 | 11 | 13 => 4,
                    5 | 10 | 12 => 8,
                    _ => 1,
                };
                let count = self.number(position + 4, 4)?;
                let place = position + 8;
                Some(Entry {
                    tag: self.number(position, 2)? as u16,
                    size,
                    count,
                    start: if size as u64 * count > 4 {
                        base + self.number(place, 4)?
                    } else {
                        place
                    },
                })
            })
            .collect()
    }
}

/// Seconds since 1970 for "2026:08:16 07:28:20", as if it were UTC.
fn seconds(text: &str) -> Option<f64> {
    let numbers: Vec<i64> = text
        .split([':', ' '])
        .map(|part| part.parse().ok())
        .collect::<Option<_>>()?;
    let [year, month, day, hour, minute, second] = numbers[..] else {
        return None;
    };
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    // Years that start in March have the leap day at their end.
    let (year, month) = if month > 2 {
        (year, month - 3)
    } else {
        (year - 1, month + 9)
    };
    let days = 365 * year + year.div_euclid(4) - year.div_euclid(100)
        + year.div_euclid(400)
        + (153 * month + 2) / 5
        + day
        - 719_469;
    Some((86_400 * days + 3600 * hour + 60 * minute + second) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_become_seconds() {
        assert_eq!(seconds("1970:01:01 00:00:00"), Some(0.0));
        assert_eq!(seconds("2026:08:16 07:28:20"), Some(1_786_865_300.0));
        let gap = seconds("2024:03:01 00:00:01").unwrap() - seconds("2024:02:29 23:59:59").unwrap();
        assert_eq!(gap, 2.0);
        for text in ["", "0000:00:00 00:00:00", "    :  :     :  :  "] {
            assert_eq!(seconds(text), None);
        }
    }

    /// A little-endian directory whose entries hold up to four bytes or a position.
    fn directory(entries: &[(u16, u16, u32, u32)]) -> Vec<u8> {
        let mut bytes = (entries.len() as u16).to_le_bytes().to_vec();
        for (tag, kind, count, value) in entries {
            bytes.extend(tag.to_le_bytes());
            bytes.extend(kind.to_le_bytes());
            bytes.extend(count.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn the_counter_of_olympus_is_found() {
        let shot = |maker: &[u8], first: u32, drive: [u16; 5]| {
            // Exif directory at 100, its values at 200, the notes at 300.
            let mut bytes = vec![0; 600];
            let mut put = |start: usize, data: &[u8]| {
                bytes[start..start + data.len()].copy_from_slice(data);
            };
            put(0, b"IIRO\x08\0\0\0");
            put(
                8,
                &directory(&[(0x0110, 2, 3, 0x4B31), (0x8769, 4, 1, 100)]),
            );
            put(
                100,
                &directory(&[
                    (0x829A, 5, 1, 220),
                    (0x9003, 2, 20, 200),
                    (0x927C, 7, 300, 300),
                ]),
            );
            put(200, b"2026:08:16 07:28:20\0");
            put(220, &[1, 0, 0, 0, 50, 0, 0, 0]);
            put(300, maker);
            put(300 + first as usize, &directory(&[(0x2020, 13, 1, 100)]));
            put(400, &directory(&[(0x0600, 3, 5, 150)]));
            put(450, &drive.map(u16::to_le_bytes).concat());
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), bytes).unwrap();
            read_shot(file.path()).unwrap()
        };
        let olympus = b"OLYMPUS\0II\x03\0";
        let found = shot(olympus, 12, [5, 17, 64, 0, 4]);
        assert_eq!(found.series, Series::FocusBracketing(17));
        assert_eq!(found.time, Some(1_786_865_300.0));
        assert_eq!((found.exposure, found.camera.as_str()), (0.02, " 1K"));
        // Exposure bracketing, single photos and other cameras.
        assert_eq!(shot(olympus, 12, [5, 2, 1, 0, 4]).series, Series::Other);
        assert_eq!(shot(olympus, 12, [0; 5]).series, Series::Other);
        assert_eq!(
            shot(b"SONY DSC \0\0\0", 12, [5, 1, 64, 0, 4]).series,
            Series::Unknown
        );
        let system = b"OM SYSTEM\0\0\0II\x04\0";
        assert_eq!(
            shot(system, 16, [5, 3, 64, 0, 4]).series,
            Series::FocusBracketing(3)
        );
    }

    #[test]
    fn unreadable_headers_are_no_shot() {
        let directory = tempfile::tempdir().unwrap();
        for bytes in [&b""[..], b"II", b"IIRO\xFF\xFF\xFF\xFF", b"\x89PNG0000"] {
            let path = directory.path().join("a");
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(read_shot(&path), None);
        }
    }
}
