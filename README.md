# FocusStacker

Focus stacking for batch processing, written in Rust with GPU support. Every input directory holds the images of one stack and becomes one 16-bit TIFF named after the directory. FocusStacker can also separate a whole memory card into stacks by itself.

The functional model is [shinestacker](https://github.com/lucalista/shinestacker) by Luca Lista.

- [Quick start](#quick-start)
- [Command line](#command-line)
- [Separating stacks automatically](#separating-stacks-automatically)
- [TIFF with layers](#tiff-with-layers)
- [Input formats](#input-formats)
- [Graphics cards](#graphics-cards)
- [Configuration file](#configuration-file) with [all parameters](#parameters)
- [Development](#development)

## Status

FocusStacker aligns the frames of a stack, matches their brightness and fuses them with a Laplacian pyramid, on the graphics card or the CPU, or with a depth map on the CPU.

Tested with:

- **Cameras:** Olympus E-M1 Mark III (ORF), and DNG files converted from its photos. Sony ARW files are accepted but have not been tested with real photos.
- **Graphics cards:** AMD Radeon 780M and NVIDIA GeForce RTX 4060 Ti, both with DirectX 12. An early version needed 36.5 s for 36 ORF files with 20 megapixels on the Radeon 780M, reading and developing included.

The messages of the program are in German.

## Quick start

```
focusstacker -o results photos/beetle photos/flower
```

This writes `results/beetle.tif` and `results/flower.tif`. To change settings, create a configuration file, edit it and use it with `-c`:

```
focusstacker --init-config macro.json
focusstacker -c macro.json -o results photos/beetle
```

## Command line

```
focusstacker [OPTIONS] <DIRECTORIES>...
```

| Option | Meaning |
|---|---|
| `-c`, `--config <FILE>` | JSON file with the settings. Without it, the default values apply. |
| `-o`, `--output <DIRECTORY>` | Where the TIFF files go. Default: the current directory. |
| `-r`, `--recursive` | Every subdirectory with images is a stack of its own. |
| `--split` | Separate the photos of each directory into stacks. Same as `input.split.enabled`. |
| `--layers` | Also write a TIFF with the result and the frames as layers. Same as `layers.enabled`. |
| `--overwrite` | Replace existing files. |
| `--dry-run` | Only show what would be processed. |
| `--save-dng` | Also save every ORF photo as DNG. Same as `raw.save_dng`. |
| `--dng-only` | Only convert ORF to DNG, without stacking. |
| `--timings` | Show how much time each step takes. |
| `--benchmark` | Measure the CPU and all graphics cards again, remember the fastest and exit. |
| `--init-config <FILE>` | Write a configuration file with all default values and exit. |
| `--schema <FILE>` | Write the JSON schema of the configuration and exit. |

The exit code is 0 on success, 1 after an error, and 2 if all results were written but frames are missing in some of them.

### How a batch behaves

- Without `--recursive`, each given directory is exactly one stack and its subdirectories are ignored.
- Numbers in file names are sorted by value: `image9` comes before `image10`.
- A frame that cannot be read or aligned is left out, with a warning. If the reference frame is unreadable, the next readable frame takes its place.
- A failed stack does not stop the others. A run with several stacks ends with a list of those that failed or are incomplete.
- If two stacks would get the same file name, the program stops before it starts any work.

### Resuming an interrupted run

Run the same command again. Stacks whose result already exists are skipped. A TIFF only gets its final name once it is complete, so an interrupted run never leaves half a result behind.

## Separating stacks automatically

```
focusstacker --split -o results D:\DCIM\100OLYMP
```

`--split` finds the stacks among all photos of a directory. The photos are neither moved nor renamed. Try it with `--dry-run` first to see which stacks are found.

- **Olympus and OM System (ORF):** the camera counts the photos of focus bracketing in the metadata. A new stack begins where the counter starts again. Photos without this counter belong to no stack.
- **Other cameras and DNG:** a new stack begins after a pause of more than 5 seconds (`input.split.max_gap`).
- For stacks that were taken by hand with an Olympus camera, set `input.split.method` to `"time"`.
- Fewer than 3 photos in a row (`input.split.min_frames`) are not a stack.
- The result is named after the first photo, for example `Stack-P8160391.tif`.

## TIFF with layers

```
focusstacker --layers -o results photos/beetle
```

In addition to `beetle.tif`, this writes `beetle-layers.tif` for retouching. The result is the top layer (named `Ergebnis`), and below it are the frames, already aligned and matched in brightness. To repair a spot, pick the frame that is sharp there and paint it into the result with a layer mask.

- The layers use the format of Photoshop. Krita 5.2 opens them. GIMP 2.10 only shows the result. Photoshop itself has not been tested.
- The frames are stored without loss. 36 frames with 20 megapixels and a white background took 515 MB. Detailed backgrounds need more.
- A TIFF cannot be larger than 4 GiB. If the frames do not fit, only every second or third one is kept, and the program says so. `layers.every` makes this choice yourself.
- An existing result counts as finished, even without the file with layers. Use `--overwrite` to add layers to it.

## Input formats

ORF, DNG, ARW (Sony, untested) and PNG. Raw files are read directly, there is no need to convert them first. JPEG files are ignored.

A stack may only contain one format, because ORF and DNG files of the same photo would count twice.

- Raw development is neutral, without the picture styles of the camera, so results look flatter than a JPEG from the camera. Overexposed areas become white.
- The TIFF keeps camera, lens, exposure, time, author and color profile of the reference frame. GPS data is not copied.
- DNG files go to `<output>/<stack>_dng`.

## Graphics cards

At the first start, the CPU and every graphics card compute the same small stack, with DirectX 12 and with Vulkan. Variants with a wrong result are ruled out, and the fastest one is remembered. This is repeated when the card, the driver or the program version changes, or with `--benchmark`.

- Warping, brightness correction and pyramid fusion run on the card. Reading, alignment and sharpening always run on the CPU.
- These settings run on the CPU only: `stack.stacker` = `"depth_map"`, `float_type` = `"float-64"`, and `balance.channel` = `"HSV"`, `"HLS"` or `"LAB"`.
- If the memory of the card is too small or the card fails, the CPU computes the stack and the program reports the reason.
- A stack with 20 megapixels needs about 1.6 GiB of graphics memory (calculated, not measured), regardless of the number of frames.

## Configuration file

The file is JSON. Missing entries keep their default value, so a file only needs the settings that differ. Unknown names and values outside their range are reported before any work starts. Options given on the command line switch features on in addition to the file.

```json
{
  "$schema": "schema/focusstacker.schema.json",
  "balance": { "enabled": false },
  "stack": { "sharpen_amount_percent": 40 }
}
```

The entry `$schema` is optional. It points to the [JSON schema](schema/focusstacker.schema.json) and gives you completion and checks in editors such as Visual Studio Code.

### Recommendations

- **Same manual exposure for all frames:** set `balance.enabled` to `false`. Matching the brightness can otherwise darken a pure white background by up to one percent.
- **Halos around edges:** try `stack.pyramid.halo_reduction`.
- **Pyramid or depth map:** the pyramid is the default and usually the better choice. If you use the depth map, set `stack.depth_map.energy_gauss_sigma` to 2 to 3, which makes it much smoother.
- **Noise:** start with a `stack.denoise_amount` of 1 to 3.

### Parameters

Names and most default values come from the code of shinestacker. "Number" allows decimals, "integer" does not. `true`/`false` values are called "boolean".

#### Top level

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `$schema` | text | none | Path or address of the JSON schema. Only used by editors. |
| `version` | `1` | `1` | Version of the configuration format. |

#### `input`: choice and order of the frames

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `resample` | integer ≥ 1 | `1` | Use only every n-th frame. |
| `reverse_order` | boolean | `false` | Reverse the order of the frames. |
| `reference_index` | integer ≥ -1 | `0` | Frame that all others are aligned to: `0` is the middle one, `-1` the last one, `1` to N a certain one. A stack with fewer frames than this number is an error. |
| `step_process` | boolean | `true` | Align each frame to its neighbour and add up the steps. With `false`, each frame is aligned directly to the reference, which is harder if their focus differs a lot. |

#### `input.split`: separating stacks

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Separate the photos of each directory into stacks. |
| `method` | `"auto"`, `"time"` | `"auto"` | `"auto"` uses the focus bracketing counter of Olympus and OM System cameras, and the time for all others. `"time"` always uses the time. |
| `max_gap` | number ≥ 0 | `5.0` | Longest pause within a stack in seconds, in addition to the exposure time. Only used when the time decides. |
| `min_frames` | integer ≥ 1 | `3` | Shorter series are not stacks and are ignored. |
| `name_prefix` | text without `/ \ : * ? " < > \|` | `"Stack-"` | Text in front of the name of the first photo. |

#### `raw`: development of raw files

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `output_gamma` | `"sRGB"`, `"linear"` | `"sRGB"` | Brightness curve of the result. `"linear"` looks dark without color management and is meant for further processing. |
| `save_dng` | boolean | `false` | Also save every ORF photo as DNG. |
| `dng_embed_original` | boolean | `false` | Embed the unchanged ORF file in the DNG. The file becomes much larger. |

#### `gpu`: graphics card

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `backend` | `"auto"`, `"dx12"`, `"vulkan"`, `"metal"`, `"cpu"` | `"auto"` | `"auto"` takes the fastest variant. `"cpu"` does not use a graphics card. |
| `adapter` | text | `"auto"` | Part of the name of the card, such as `"Radeon"`, or `"auto"`. |
| `memory_limit` | number > 0, or `null` | `null` | Largest amount of graphics memory in GiB. Stacks that need more are computed on the CPU. `null` sets no limit. |

#### `align`: alignment

Alignment has two stages: matching features (such as corners) between two frames, then a refinement on the image content itself. If the chosen detector is ORB and finds too little, SIFT is tried as well.

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `true` | Align the frames. Use `false` only if nothing moved and the magnification is constant. |
| `detector` | `"SIFT"`, `"ORB"`, `"SURF"`, `"AKAZE"`, `"BRISK"` | `"ORB"` | Method that finds features. ORB is the fastest, SIFT the most thorough. SURF found nothing in our tests. |
| `descriptor` | `"SIFT"`, `"ORB"`, `"AKAZE"`, `"BRISK"` | `"ORB"` | Method that describes features. See the combinations below. |
| `match_method` | `"KNN"`, `"NORM_HAMMING"` | `"NORM_HAMMING"` | Method that compares features. See the combinations below. |
| `threshold` | number > 0 to 1 | `0.75` | KNN only: how much better the best match must be than the second best. Smaller is stricter. |
| `flann_idx_kdtree` | integer ≥ 0 | `2` | KNN only: number of the search method in the FLANN library. |
| `flann_trees` | integer ≥ 0 | `5` | KNN only: number of search trees. |
| `flann_checks` | integer ≥ 0 | `50` | KNN only: search effort. Higher is more accurate and slower. |
| `min_good_matches` | integer ≥ 0 | `20` | Matches needed to accept an alignment from features. At least 3 (rigid) or 4 (homography) are always required. |
| `transform` | `"ALIGN_RIGID"`, `"ALIGN_HOMOGRAPHY"` | `"ALIGN_RIGID"` | `"ALIGN_RIGID"` allows shift, rotation and scale. `"ALIGN_HOMOGRAPHY"` also allows perspective. |
| `align_method` | `"RANSAC"`, `"LMEDS"` | `"RANSAC"` | Method that sorts out wrong matches. |
| `rans_threshold` | number > 0 | `3.0` | RANSAC only: largest error of a correct match, in pixels of the image used for the search. |
| `max_iters` | integer ≥ 1 | `2000` | Rigid only: largest number of attempts to find the transformation. |
| `align_confidence` | number between 0 and 100 | `99.9` | Rigid only: confidence in percent at which the attempts end early. |
| `refine_iters` | integer ≥ 0 | `100` | Rigid only: steps that improve the transformation from the correct matches. |
| `refit` | `"NONE"`, `"IRLS"` | `"NONE"` | Rigid only: `"IRLS"` fits the transformation once more and gives less weight to inaccurate matches. |
| `refit_threshold` | number > 0 | `1.5` | Error in pixels from which IRLS lowers the weight. |
| `subsample` | integer ≥ 0 | `0` | Factor by which images are shrunk for the alignment. `0` chooses it automatically, `1` uses the full size. |
| `resolution_target` | number > 0 | `2.0` | Size in megapixels that the automatic choice aims at. |
| `fast_subsampling` | boolean | `false` | Shrink by leaving out pixels instead of averaging them. Faster, but noisier. |
| `direct_refine` | boolean | `true` | Refine the alignment on the brightness of all pixels. Not available in shinestacker. |
| `phase_corr_fallback` | boolean | `false` | If no features match, estimate the shift with phase correlation. It only finds a shift, `direct_refine` adds rotation and scale. |
| `abort_abnormal` | boolean | `false` | Stop the stack if a frame cannot be aligned, instead of leaving the frame out. |
| `compute_rans_quality` | boolean | `false` | Warn if the matches fit poorly. The following three limits apply. |
| `rans_inlier_fraction_threshold` | number | `0.75` | Warn if the share of correct matches (0 to 1) is not above this. |
| `rans_avg_error_threshold` | number | `1.0` | Warn if the average error in pixels is not below this. |
| `rans_max_error_threshold` | number | `30.0` | Warn if the largest error in pixels is not below this. |
| `interpolation` | `"INTER_LINEAR"`, `"INTER_CUBIC"`, `"INTER_LANCZOS4"` | `"INTER_CUBIC"` | How pixels are computed when a frame is moved, from soft and fast to sharp and slow. |
| `border_mode` | `"BORDER_CONSTANT"`, `"BORDER_REPLICATE"`, `"BORDER_REPLICATE_BLUR"` | `"BORDER_REPLICATE_BLUR"` | How areas outside a moved frame are filled: with one color, with the pixels at the edge, or with those pixels blurred. |
| `border_value` | 4 numbers | `[0, 0, 0, 0]` | Color for `"BORDER_CONSTANT"`: red, green and blue from 0 to 65535. The fourth number has no effect. |
| `border_blur` | number ≥ 0 | `50.0` | Strength of the blur for `"BORDER_REPLICATE_BLUR"` in pixels. |

Valid combinations of detector, descriptor and match method:

| `detector` | `descriptor` | `match_method` |
|---|---|---|
| any | `"SIFT"` | `"KNN"` |
| any except `"SIFT"` | `"ORB"` or `"BRISK"` | `"NORM_HAMMING"` |
| `"AKAZE"` | `"AKAZE"` | `"NORM_HAMMING"` |

#### `balance`: brightness

Matches the brightness of every frame to the reference frame.

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `true` | Match the brightness. |
| `corr_map` | `"LINEAR"`, `"GAMMA"`, `"MATCH_HIST"` | `"LINEAR"` | `"LINEAR"` multiplies by a factor, `"GAMMA"` changes the curve, `"MATCH_HIST"` adopts the whole distribution of brightness. |
| `channel` | `"LUMI"`, `"RGB"`, `"HSV"`, `"HLS"`, `"LAB"` | `"LUMI"` | `"LUMI"` corrects the overall brightness, `"RGB"` each color separately. The others work in that color space, on the CPU only. |
| `mask_size` | number 0 to 1 | `0.0` | Measure only within a circle in the centre. The value is its diameter relative to the shorter side. `0` measures the whole image. |
| `intensity_interval.min` | integer 0 to 65535 | `0` | Darker pixels are not measured. No effect on `"MATCH_HIST"`. |
| `intensity_interval.max` | integer up to 65535 and above `min`, or `-1` | `-1` | Brighter pixels are not measured. `-1` sets no limit. No effect on `"MATCH_HIST"`. |
| `subsample` | integer ≥ 0 | `0` | Factor by which images are shrunk for measuring. `0` chooses it automatically. |
| `resolution_target` | number > 0 | `2.0` | Size in megapixels that the automatic choice aims at. |
| `fast_subsampling` | boolean | `false` | Shrink by leaving out pixels instead of averaging them. |

#### `stack`: fusion and finishing

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `stacker` | `"pyramid"`, `"depth_map"` | `"pyramid"` | Method of fusion. The depth map reads the stack twice and runs on the CPU only. |
| `denoise_amount` | number ≥ 0 | `0.0` | Noise reduction of the result. The value is the difference that still counts as noise, on a scale of 0 to 255. `0` switches it off. |
| `sharpen_amount_percent` | number ≥ 0 | `0.0` | Strength of the unsharp mask in percent. `0` switches it off. |
| `sharpen_radius` | number > 0 | `1.0` | Radius of the unsharp mask in pixels. |
| `sharpen_threshold` | number ≥ 0 | `0.0` | Smallest difference that is sharpened, on a scale of 0 to 255. |

#### `stack.pyramid`: pyramid

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `float_type` | `"float-32"`, `"float-64"` | `"float-32"` | Accuracy of the arithmetic. `"float-64"` runs on the CPU only and made no visible difference in our tests. |
| `min_size` | integer ≥ 4 | `32` | Shorter side of the smallest pyramid level in pixels. |
| `kernel_size` | odd integer ≥ 3 | `5` | Neighbourhood that decides about sharpness at the smallest level, in pixels. |
| `gen_kernel` | number between 0 and 1 | `0.4` | Shape of the filter that builds the pyramid. Larger values blur less. |
| `halo_reduction` | boolean | `false` | Let the sharpness of the finest level decide about coarser levels too. This reduces halos around edges. |
| `halo_min_level` | integer ≥ 0 | `1` | First level that is guided in this way. `0` is the finest. |
| `halo_smoothing` | number ≥ 0 | `8.0` | How far the guidance is smoothed, in pixels of the level. |

#### `stack.depth_map`: depth map

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `float_type` | `"float-32"`, `"float-64"` | `"float-32"` | Accuracy of the arithmetic. |
| `map_type` | `"max"`, `"average"` | `"max"` | `"max"` takes the sharpest frame for each pixel, `"average"` mixes all frames by their sharpness. |
| `energy` | `"laplacian"`, `"mod_laplacian"`, `"sobel"`, `"tenengrad"`, `"variance"` | `"laplacian"` | How sharpness is measured. |
| `kernel_size` | odd integer 1 to 31 | `5` | Size of the filter for `"laplacian"` in pixels. |
| `blur_size` | odd integer ≥ 1 | `5` | Blur before `"laplacian"` against noise, in pixels. `1` switches it off. |
| `energy_gauss_sigma` | number ≥ 0 | `0.0` | Smooths the sharpness evenly, in pixels. `0` switches it off, 2 to 3 is recommended. |
| `energy_smooth_size` | integer ≥ 0 | `1` | Smooths the sharpness but keeps edges: diameter in pixels. `0` switches it off, values below 4 have the same small effect. |
| `energy_sigma_color` | number > 0 | `0.8` | Difference in sharpness that this smoothing still evens out. |
| `energy_sigma_space` | number > 0 | `2.0` | How fast the influence of this smoothing drops with distance, in pixels. |
| `temperature` | number ≥ 0 | `0.0` | `"max"` only: softens the choice between frames. `0` takes only the sharpest one. The value is in units of the measured sharpness. |
| `weight_power` | number > 0 | `1.0` | Larger values favour sharper frames more. With `"max"` it only matters if `temperature` is above 0. |
| `pyramid_levels` | integer 1 to 16 | `5` | Number of scales at which the frames are blended. |
| `pyramid_smooth_size` | integer ≥ 0 | `1` | Smooths the weights before blending, in pixels. `0` and `1` switch it off. |

#### `layers`: TIFF with layers

| Parameter | Values | Default | Meaning |
|---|---|---|---|
| `enabled` | boolean | `false` | Also write `<name>-layers.tif`. |
| `every` | integer ≥ 1 | `1` | Store only every n-th frame as a layer. All frames still go into the result. |

### Differences from shinestacker

- `align.direct_refine`, `input.split` and `layers.every` do not exist in shinestacker.
- The smallest pyramid level measures entropy with 256 classes of brightness instead of 65,536. There, almost every value occurs only once, so that rounding errors would otherwise decide which frame wins.
- Not available: sub-stacks (bunches), masks for noisy pixels and correction of vignetting.

## Development

Building needs OpenCV 4 and Clang. On Ubuntu, install `libopencv-dev`, `clang` and `libclang-dev`. On Windows, OpenCV comes from vcpkg and is linked statically, see [ci.yml](.github/workflows/ci.yml) for the steps.

```
cargo test --workspace
cargo run --release --example make_stack -p focusstacker-core -- test/beetle 9 1920 1280
```

The second command creates a synthetic stack. The sharp original is then in `test/beetle/soll`.

## License

[LGPL-3.0](LICENSE), like shinestacker. The LGPL supplements the [GPL-3.0](COPYING). Raw files are processed by [rawler](https://github.com/dnglab/dnglab) under LGPL-2.1, features by [OpenCV](https://opencv.org) under Apache-2.0.
