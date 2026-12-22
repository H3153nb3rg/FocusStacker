use opencv::{calib3d, core, features2d, imgproc, prelude::*};

fn main() -> opencv::Result<()> {
    let mut a = Mat::new_rows_cols_with_default(480, 640, core::CV_8UC1, core::Scalar::all(90.0))?;
    core::set_rng_seed(1)?;
    core::randu(&mut a, &core::Scalar::all(0.0), &core::Scalar::all(255.0))?;
    let mut smooth = Mat::default();
    imgproc::gaussian_blur_def(&a, &mut smooth, core::Size::new(9, 9), 2.0)?;
    let mut a = Mat::default();
    core::normalize(&smooth, &mut a, 0.0, 255.0, core::NORM_MINMAX, -1, &core::no_array())?;
    let m = imgproc::get_rotation_matrix_2d(core::Point2f::new(320.0, 240.0), 1.0, 1.02, )?;
    let mut b = Mat::default();
    imgproc::warp_affine_def(&a, &mut b, &m, core::Size::new(640, 480))?;
    let mut orb = features2d::ORB::create_def()?;
    let mut sift = features2d::SIFT::create_def()?;
    let (mut ka, mut kb) = (core::Vector::<core::KeyPoint>::new(), core::Vector::<core::KeyPoint>::new());
    let (mut da, mut db) = (Mat::default(), Mat::default());
    sift.detect_and_compute_def(&a, &core::no_array(), &mut ka, &mut da)?;
    println!("SIFT {}", ka.len());
    orb.detect_and_compute_def(&a, &core::no_array(), &mut ka, &mut da)?;
    orb.detect_and_compute_def(&b, &core::no_array(), &mut kb, &mut db)?;
    let matcher = features2d::BFMatcher::create(core::NORM_HAMMING, true)?;
    let mut matches = core::Vector::<core::DMatch>::new();
    matcher.train_match_def(&da, &db, &mut matches)?;
    let from: core::Vector<core::Point2f> = matches.iter().map(|m| ka.get(m.query_idx as usize).unwrap().pt()).collect();
    let to: core::Vector<core::Point2f> = matches.iter().map(|m| kb.get(m.train_idx as usize).unwrap().pt()).collect();
    let mut inliers = Mat::default();
    let t = calib3d::estimate_affine_partial_2d(&from, &to, &mut inliers, calib3d::RANSAC, 3.0, 2000, 0.999, 10)?;
    println!("ORB {} Treffer, Transformation {:?}, Soll {:?}", matches.len(), t.data_typed::<f64>()?, m.data_typed::<f64>()?);
    println!("OpenCV {}", core::get_version_string()?);
    Ok(())
}
