//! Feature search and matching with OpenCV.

use opencv::core::{DMatch, KeyPoint, Mat, NORM_HAMMING, Ptr, Vector, no_array};
use opencv::features2d;
use opencv::flann::{IndexParams, SearchParams};
use opencv::prelude::*;

use crate::config::{AlignConfig, Descriptor, Detector, MatchMethod};

// OpenCV needs this Windows library when it is linked statically, but vcpkg does not name it.
#[cfg(windows)]
#[link(name = "ole32")]
unsafe extern "system" {}

pub struct Features {
    points: Vec<[f32; 2]>,
    descriptors: Mat,
}

/// Position in the frame and position in the target.
pub type Pair = ([f32; 2], [f32; 2]);

impl Features {
    pub fn find(
        gray: &[u8],
        width: usize,
        height: usize,
        detector: Detector,
        descriptor: Descriptor,
    ) -> Result<Self, String> {
        debug_assert_eq!(gray.len(), width * height);
        find(gray, height, detector, descriptor).map_err(|e| e.to_string())
    }
}

fn find(
    gray: &[u8],
    height: usize,
    detector: Detector,
    descriptor: Descriptor,
) -> opencv::Result<Features> {
    let image = Mat::from_slice(gray)?;
    let image = image.reshape(1, height as i32)?;
    let mask = no_array();
    let mut points = Vector::<KeyPoint>::new();
    let mut descriptors = Mat::default();
    match (detector, descriptor) {
        (Detector::Sift, Descriptor::Sift) => features2d::SIFT::create_def()?
            .detect_and_compute_def(&image, &mask, &mut points, &mut descriptors)?,
        (Detector::Orb, Descriptor::Orb) => features2d::ORB::create_def()?.detect_and_compute_def(
            &image,
            &mask,
            &mut points,
            &mut descriptors,
        )?,
        (Detector::Akaze, Descriptor::Akaze) => features2d::AKAZE::create_def()?
            .detect_and_compute_def(&image, &mask, &mut points, &mut descriptors)?,
        (Detector::Brisk, Descriptor::Brisk) => features2d::BRISK::create_def()?
            .detect_and_compute_def(&image, &mask, &mut points, &mut descriptors)?,
        _ => {
            match detector {
                Detector::Sift => {
                    features2d::SIFT::create_def()?.detect_def(&image, &mut points)?
                }
                Detector::Orb => features2d::ORB::create_def()?.detect_def(&image, &mut points)?,
                // shinestacker calls the FAST detector "SURF".
                Detector::Surf => features2d::FastFeatureDetector::create_def()?
                    .detect_def(&image, &mut points)?,
                Detector::Akaze => {
                    features2d::AKAZE::create_def()?.detect_def(&image, &mut points)?;
                }
                Detector::Brisk => {
                    features2d::BRISK::create_def()?.detect_def(&image, &mut points)?;
                }
            }
            match descriptor {
                Descriptor::Sift => features2d::SIFT::create_def()?.compute(
                    &image,
                    &mut points,
                    &mut descriptors,
                )?,
                Descriptor::Orb => {
                    features2d::ORB::create_def()?.compute(&image, &mut points, &mut descriptors)?
                }
                Descriptor::Akaze => features2d::AKAZE::create_def()?.compute(
                    &image,
                    &mut points,
                    &mut descriptors,
                )?,
                Descriptor::Brisk => features2d::BRISK::create_def()?.compute(
                    &image,
                    &mut points,
                    &mut descriptors,
                )?,
            }
        }
    }
    Ok(Features {
        points: points.iter().map(|p| [p.pt().x, p.pt().y]).collect(),
        descriptors,
    })
}

pub fn matches(
    frame: &Features,
    target: &Features,
    method: MatchMethod,
    config: &AlignConfig,
) -> Result<Vec<Pair>, String> {
    // The nearest neighbour search needs two candidates.
    if frame.points.len() < 2 || target.points.len() < 2 {
        return Ok(Vec::new());
    }
    let found = match method {
        MatchMethod::NormHamming => mutual_best(frame, target),
        MatchMethod::Knn => ratio_test(frame, target, config),
    }
    .map_err(|e| e.to_string())?;
    Ok(found
        .iter()
        .map(|m| {
            (
                frame.points[m.query_idx as usize],
                target.points[m.train_idx as usize],
            )
        })
        .collect())
}

fn mutual_best(frame: &Features, target: &Features) -> opencv::Result<Vec<DMatch>> {
    let mut found = Vector::<DMatch>::new();
    features2d::BFMatcher::create(NORM_HAMMING, true)?.train_match_def(
        &frame.descriptors,
        &target.descriptors,
        &mut found,
    )?;
    Ok(found.to_vec())
}

fn ratio_test(
    frame: &Features,
    target: &Features,
    config: &AlignConfig,
) -> opencv::Result<Vec<DMatch>> {
    let mut index = IndexParams::default()?;
    index.set_algorithm(config.flann_idx_kdtree as i32)?;
    index.set_int("trees", config.flann_trees as i32)?;
    let mut search = SearchParams::new_def()?;
    search.set_int("checks", config.flann_checks as i32)?;
    let matcher = features2d::FlannBasedMatcher::new(&Ptr::new(index), &Ptr::new(search))?;
    let mut found = Vector::<Vector<DMatch>>::new();
    matcher.knn_train_match_def(&frame.descriptors, &target.descriptors, &mut found, 2)?;
    let mut good = Vec::new();
    for pair in found {
        if pair.len() == 2 {
            let (first, second) = (pair.get(0)?, pair.get(1)?);
            if f64::from(first.distance) < config.threshold * f64::from(second.distance) {
                good.push(first);
            }
        }
    }
    Ok(good)
}
