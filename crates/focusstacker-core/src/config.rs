//! JSON configuration.
//!
//! Option names and defaults follow `config/defaults.py` of shinestacker, whose documentation
//! disagrees with its code in places. Options for its GUI and plots are left out.

use std::path::Path;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{Error, Result};

pub const CONFIG_VERSION: u32 = 1;

/// Einstellungen für einen Lauf. Fehlende Einträge erhalten den Standardwert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Verweis auf das JSON-Schema, nur für den Editor.
    #[serde(rename = "$schema", skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// Version des Konfigurationsformats.
    pub version: u32,
    pub input: InputConfig,
    pub raw: RawConfig,
    pub gpu: GpuConfig,
    pub align: AlignConfig,
    pub balance: BalanceConfig,
    pub stack: StackConfig,
    pub layers: LayersConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            schema: None,
            version: CONFIG_VERSION,
            input: InputConfig::default(),
            raw: RawConfig::default(),
            gpu: GpuConfig::default(),
            align: AlignConfig::default(),
            balance: BalanceConfig::default(),
            stack: StackConfig::default(),
            layers: LayersConfig::default(),
        }
    }
}

/// Zusätzliches TIFF mit dem Ergebnis und den ausgerichteten Aufnahmen als Ebenen, zum
/// Retuschieren.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct LayersConfig {
    pub enabled: bool,
    /// Nur jede n-te Aufnahme als Ebene speichern.
    pub every: u32,
}

impl Default for LayersConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            every: 1,
        }
    }
}

/// Auswahl und Reihenfolge der Bilder eines Stapels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct InputConfig {
    /// Nur jedes n-te Bild verwenden.
    pub resample: u32,
    /// Reihenfolge der Bilder umkehren.
    pub reverse_order: bool,
    /// Referenzbild: 1 bis N, 0 für das mittlere und -1 für das letzte Bild.
    pub reference_index: i32,
    /// Jedes Bild am Nachbarn statt direkt am Referenzbild ausrichten.
    pub step_process: bool,
    pub split: SplitConfig,
}

/// Aufnahmen eines Verzeichnisses in mehrere Stapel trennen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct SplitConfig {
    pub enabled: bool,
    pub method: SplitMethod,
    /// Ohne Zähler: längste Pause in Sekunden zwischen zwei Aufnahmen eines Stapels, zusätzlich
    /// zur Belichtungszeit.
    pub max_gap: f64,
    /// Weniger Aufnahmen hintereinander gelten als Einzelbilder und bleiben unbeachtet.
    pub min_frames: u32,
    /// Das Ergebnis heißt wie die erste Aufnahme mit diesem Text davor.
    pub name_prefix: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SplitMethod {
    /// Der Zähler für Focus Bracketing bei Olympus und OM System, sonst die Zeit.
    Auto,
    /// Immer die Zeit, auch für von Hand aufgenommene Stapel mit Olympus.
    Time,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            method: SplitMethod::Auto,
            max_gap: 5.0,
            min_frames: 3,
            name_prefix: "Stack-".into(),
        }
    }
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            resample: 1,
            reverse_order: false,
            reference_index: 0,
            step_process: true,
            split: SplitConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum OutputGamma {
    #[serde(rename = "sRGB")]
    Srgb,
    #[serde(rename = "linear")]
    Linear,
}

/// Entwicklung von RAW-Aufnahmen (ORF, ARW und DNG).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct RawConfig {
    pub output_gamma: OutputGamma,
    /// Zusätzlich jede ORF-Aufnahme als DNG speichern.
    pub save_dng: bool,
    /// Die ORF-Datei unverändert in das DNG einbetten. Das vergrößert die Datei deutlich.
    pub dng_embed_original: bool,
}

impl Default for RawConfig {
    fn default() -> Self {
        Self {
            output_gamma: OutputGamma::Srgb,
            save_dng: false,
            dng_embed_original: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    /// Beste Variante zur Laufzeit bestimmen.
    Auto,
    Dx12,
    Vulkan,
    Metal,
    Cpu,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct GpuConfig {
    pub backend: Backend,
    /// Teil des Kartennamens, etwa "Radeon", oder "auto".
    pub adapter: String,
    /// Obergrenze für den Grafikspeicher in GiB. Ohne Angabe wird sie ermittelt.
    pub memory_limit: Option<f64>,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            backend: Backend::Auto,
            adapter: "auto".into(),
            memory_limit: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum Detector {
    Sift,
    Orb,
    Surf,
    Akaze,
    Brisk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum Descriptor {
    Sift,
    Orb,
    Akaze,
    Brisk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MatchMethod {
    Knn,
    NormHamming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum Transform {
    /// Verschiebung, Drehung und Skalierung.
    AlignRigid,
    /// Volle Perspektive.
    AlignHomography,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum AlignMethod {
    Ransac,
    Lmeds,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum Refit {
    None,
    Irls,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum BorderMode {
    BorderConstant,
    BorderReplicate,
    BorderReplicateBlur,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Interpolation {
    #[serde(rename = "INTER_LINEAR")]
    Linear,
    #[serde(rename = "INTER_CUBIC")]
    Cubic,
    #[serde(rename = "INTER_LANCZOS4")]
    Lanczos4,
}

/// Ausrichtung der Bilder.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct AlignConfig {
    pub enabled: bool,
    pub detector: Detector,
    pub descriptor: Descriptor,
    pub match_method: MatchMethod,
    pub flann_idx_kdtree: u32,
    pub flann_trees: u32,
    pub flann_checks: u32,
    /// Verhältnisschwelle für gute Treffer bei KNN.
    pub threshold: f64,
    pub transform: Transform,
    pub align_method: AlignMethod,
    /// Größter Fehler eines passenden Treffers in Pixeln.
    pub rans_threshold: f64,
    pub refine_iters: u32,
    pub refit: Refit,
    pub refit_threshold: f64,
    /// Vertrauensniveau in Prozent.
    pub align_confidence: f64,
    pub max_iters: u32,
    pub border_mode: BorderMode,
    pub border_value: [f64; 4],
    pub border_blur: f64,
    pub interpolation: Interpolation,
    /// Verkleinerungsfaktor für die Merkmalssuche, 0 für automatisch.
    pub subsample: u32,
    pub fast_subsampling: bool,
    /// Zielgröße der Merkmalssuche in Megapixeln bei automatischer Verkleinerung.
    pub resolution_target: f64,
    pub min_good_matches: u32,
    /// Ausrichtung nach der Merkmalssuche direkt auf den Helligkeitswerten verfeinern. Das
    /// hilft vor allem, wenn Merkmale fehlen oder ungenau sind (keine Option von shinestacker).
    pub direct_refine: bool,
    pub phase_corr_fallback: bool,
    /// Bei einer unplausiblen Transformation abbrechen, statt das Bild zu überspringen.
    pub abort_abnormal: bool,
    pub compute_rans_quality: bool,
    pub rans_inlier_fraction_threshold: f64,
    pub rans_avg_error_threshold: f64,
    pub rans_max_error_threshold: f64,
}

impl Default for AlignConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            detector: Detector::Orb,
            descriptor: Descriptor::Orb,
            match_method: MatchMethod::NormHamming,
            flann_idx_kdtree: 2,
            flann_trees: 5,
            flann_checks: 50,
            threshold: 0.75,
            transform: Transform::AlignRigid,
            align_method: AlignMethod::Ransac,
            rans_threshold: 3.0,
            refine_iters: 100,
            refit: Refit::None,
            refit_threshold: 1.5,
            align_confidence: 99.9,
            max_iters: 2000,
            border_mode: BorderMode::BorderReplicateBlur,
            border_value: [0.0; 4],
            border_blur: 50.0,
            interpolation: Interpolation::Cubic,
            subsample: 0,
            fast_subsampling: false,
            resolution_target: 2.0,
            min_good_matches: 20,
            direct_refine: true,
            phase_corr_fallback: false,
            abort_abnormal: false,
            compute_rans_quality: false,
            rans_inlier_fraction_threshold: 0.75,
            rans_avg_error_threshold: 1.0,
            rans_max_error_threshold: 30.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CorrectionMap {
    Linear,
    Gamma,
    MatchHist,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum BalanceChannel {
    Lumi,
    Rgb,
    Hsv,
    Hls,
    Lab,
}

/// Berücksichtigter Helligkeitsbereich auf der 16-Bit-Skala.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct IntensityInterval {
    pub min: i32,
    /// -1 für keine Obergrenze.
    pub max: i32,
}

impl Default for IntensityInterval {
    fn default() -> Self {
        Self { min: 0, max: -1 }
    }
}

/// Abgleich der Helligkeit mit dem Referenzbild.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct BalanceConfig {
    pub enabled: bool,
    pub corr_map: CorrectionMap,
    pub channel: BalanceChannel,
    /// Durchmesser der Kreismaske relativ zur kürzeren Bildseite, 0 für keine Maske.
    pub mask_size: f64,
    pub intensity_interval: IntensityInterval,
    pub subsample: u32,
    pub fast_subsampling: bool,
    pub resolution_target: f64,
}

impl Default for BalanceConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            corr_map: CorrectionMap::Linear,
            channel: BalanceChannel::Lumi,
            mask_size: 0.0,
            intensity_interval: IntensityInterval::default(),
            subsample: 0,
            fast_subsampling: false,
            resolution_target: 2.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Stacker {
    Pyramid,
    DepthMap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum FloatType {
    #[serde(rename = "float-32")]
    Float32,
    /// Rechnet nur auf der CPU.
    #[serde(rename = "float-64")]
    Float64,
}

/// Verschmelzen der Bilder und Nachbearbeitung.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct StackConfig {
    pub stacker: Stacker,
    pub pyramid: PyramidConfig,
    pub depth_map: DepthMapConfig,
    pub denoise_amount: f64,
    pub sharpen_amount_percent: f64,
    pub sharpen_radius: f64,
    pub sharpen_threshold: f64,
}

impl Default for StackConfig {
    fn default() -> Self {
        Self {
            stacker: Stacker::Pyramid,
            pyramid: PyramidConfig::default(),
            depth_map: DepthMapConfig::default(),
            denoise_amount: 0.0,
            sharpen_amount_percent: 0.0,
            sharpen_radius: 1.0,
            sharpen_threshold: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct PyramidConfig {
    pub float_type: FloatType,
    /// Kürzere Seite der kleinsten Pyramidenebene in Pixeln.
    pub min_size: u32,
    pub kernel_size: u32,
    pub gen_kernel: f64,
    pub halo_reduction: bool,
    pub halo_min_level: u32,
    pub halo_smoothing: f64,
}

impl Default for PyramidConfig {
    fn default() -> Self {
        Self {
            float_type: FloatType::Float32,
            min_size: 32,
            kernel_size: 5,
            gen_kernel: 0.4,
            halo_reduction: false,
            halo_min_level: 1,
            halo_smoothing: 8.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MapType {
    Average,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Energy {
    Tenengrad,
    Variance,
    Laplacian,
    ModLaplacian,
    Sobel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct DepthMapConfig {
    pub float_type: FloatType,
    pub map_type: MapType,
    pub energy: Energy,
    pub kernel_size: u32,
    pub blur_size: u32,
    pub weight_power: f64,
    pub pyramid_levels: u32,
    pub energy_smooth_size: u32,
    pub energy_sigma_color: f64,
    pub energy_sigma_space: f64,
    pub energy_gauss_sigma: f64,
    pub pyramid_smooth_size: u32,
    pub temperature: f64,
}

impl Default for DepthMapConfig {
    fn default() -> Self {
        Self {
            float_type: FloatType::Float32,
            map_type: MapType::Max,
            energy: Energy::Laplacian,
            kernel_size: 5,
            blur_size: 5,
            weight_power: 1.0,
            pyramid_levels: 5,
            energy_smooth_size: 1,
            energy_sigma_color: 0.8,
            energy_sigma_space: 2.0,
            energy_gauss_sigma: 0.0,
            pyramid_smooth_size: 1,
            temperature: 0.0,
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::io(path, e))?;
        // Editors on Windows like to write a byte order mark, which serde_json rejects.
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let config: Config = serde_json::from_str(text).map_err(|e| Error::ConfigSyntax {
            path: path.into(),
            message: e.to_string(),
        })?;
        config.validate()?;
        Ok(config)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("configuration is always serialisable") + "\n"
    }

    pub fn json_schema() -> String {
        serde_json::to_string_pretty(&schemars::schema_for!(Config))
            .expect("schema is always serialisable")
            + "\n"
    }

    /// The option that rules out the graphics card, if there is one.
    pub fn needs_cpu(&self) -> Option<&'static str> {
        let color = !matches!(
            self.balance.channel,
            BalanceChannel::Lumi | BalanceChannel::Rgb
        );
        if self.stack.stacker == Stacker::DepthMap {
            Some("stack.stacker = \"depth_map\"")
        } else if self.stack.pyramid.float_type == FloatType::Float64 {
            Some("stack.pyramid.float_type = \"float-64\"")
        } else if self.balance.enabled && color {
            Some("balance.channel = HSV, HLS oder LAB")
        } else {
            None
        }
    }

    /// Checks everything at once, so that one run shows all mistakes.
    pub fn validate(&self) -> Result<()> {
        let mut errors = Vec::new();
        let mut check = |ok: bool, message: &str| {
            if !ok {
                errors.push(message.to_string());
            }
        };

        check(
            self.version == CONFIG_VERSION,
            "version: unterstützt wird nur 1",
        );
        check(self.input.resample >= 1, "input.resample: mindestens 1");
        check(
            self.input.reference_index >= -1,
            "input.reference_index: -1, 0 oder eine Bildnummer ab 1",
        );
        check(self.layers.every >= 1, "layers.every: mindestens 1");
        let split = &self.input.split;
        check(split.max_gap >= 0.0, "input.split.max_gap: nicht negativ");
        check(
            split.min_frames >= 1,
            "input.split.min_frames: mindestens 1",
        );
        check(
            !split
                .name_prefix
                .contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|']),
            "input.split.name_prefix: nur Zeichen, die in Dateinamen erlaubt sind",
        );
        check(
            self.gpu.memory_limit.is_none_or(|gib| gib > 0.0),
            "gpu.memory_limit: größer als 0",
        );
        check(
            !self.gpu.adapter.trim().is_empty(),
            "gpu.adapter: \"auto\" oder Teil des Kartennamens",
        );

        let a = &self.align;
        check(
            (0.0..=1.0).contains(&a.threshold) && a.threshold > 0.0,
            "align.threshold: größer als 0 bis 1",
        );
        check(a.rans_threshold > 0.0, "align.rans_threshold: größer als 0");
        check(
            a.refit_threshold > 0.0,
            "align.refit_threshold: größer als 0",
        );
        check(
            a.align_confidence > 0.0 && a.align_confidence < 100.0,
            "align.align_confidence: zwischen 0 und 100",
        );
        check(a.max_iters >= 1, "align.max_iters: mindestens 1");
        check(a.border_blur >= 0.0, "align.border_blur: nicht negativ");
        check(
            a.resolution_target > 0.0,
            "align.resolution_target: größer als 0",
        );
        if let Some(message) = invalid_matching(a.detector, a.descriptor, a.match_method) {
            check(false, message);
        }

        let b = &self.balance;
        check(
            (0.0..=1.0).contains(&b.mask_size),
            "balance.mask_size: 0 bis 1",
        );
        check(
            b.resolution_target > 0.0,
            "balance.resolution_target: größer als 0",
        );
        let i = b.intensity_interval;
        check(
            (0..=65535).contains(&i.min) && (i.max == -1 || (i.min < i.max && i.max <= 65535)),
            "balance.intensity_interval: 0 <= min < max <= 65535, oder max = -1",
        );

        let s = &self.stack;
        check(
            s.denoise_amount >= 0.0,
            "stack.denoise_amount: nicht negativ",
        );
        check(
            s.sharpen_amount_percent >= 0.0,
            "stack.sharpen_amount_percent: nicht negativ",
        );
        check(s.sharpen_radius > 0.0, "stack.sharpen_radius: größer als 0");
        check(
            s.sharpen_threshold >= 0.0,
            "stack.sharpen_threshold: nicht negativ",
        );
        let p = &s.pyramid;
        check(p.min_size >= 4, "stack.pyramid.min_size: mindestens 4");
        check(
            odd(p.kernel_size) && p.kernel_size >= 3,
            "stack.pyramid.kernel_size: ungerade und mindestens 3",
        );
        check(
            p.gen_kernel > 0.0 && p.gen_kernel < 1.0,
            "stack.pyramid.gen_kernel: zwischen 0 und 1",
        );
        check(
            p.halo_smoothing >= 0.0,
            "stack.pyramid.halo_smoothing: nicht negativ",
        );
        let d = &s.depth_map;
        check(
            odd(d.kernel_size) && d.kernel_size <= 31,
            "stack.depth_map.kernel_size: ungerade und höchstens 31",
        );
        check(odd(d.blur_size), "stack.depth_map.blur_size: ungerade");
        check(
            d.weight_power > 0.0,
            "stack.depth_map.weight_power: größer als 0",
        );
        check(
            (1..=16).contains(&d.pyramid_levels),
            "stack.depth_map.pyramid_levels: 1 bis 16",
        );
        check(
            d.energy_sigma_color > 0.0 && d.energy_sigma_space > 0.0,
            "stack.depth_map.energy_sigma_*: größer als 0",
        );
        check(
            d.energy_gauss_sigma >= 0.0,
            "stack.depth_map.energy_gauss_sigma: nicht negativ",
        );
        check(
            d.temperature >= 0.0,
            "stack.depth_map.temperature: nicht negativ",
        );

        if errors.is_empty() {
            Ok(())
        } else {
            Err(Error::ConfigInvalid(errors))
        }
    }
}

fn odd(n: u32) -> bool {
    n % 2 == 1
}

/// The combinations that OpenCV can match, as in `validate_align_config` of shinestacker.
fn invalid_matching(
    detector: Detector,
    descriptor: Descriptor,
    method: MatchMethod,
) -> Option<&'static str> {
    if detector == Detector::Sift && descriptor != Descriptor::Sift {
        return Some("align.descriptor: der Detektor SIFT braucht den Deskriptor SIFT");
    }
    if descriptor == Descriptor::Akaze && detector != Detector::Akaze {
        return Some("align.descriptor: AKAZE braucht den Detektor AKAZE");
    }
    match (descriptor, method) {
        (Descriptor::Sift, MatchMethod::NormHamming) => {
            Some("align.match_method: der Deskriptor SIFT braucht KNN")
        }
        (Descriptor::Orb | Descriptor::Akaze | Descriptor::Brisk, MatchMethod::Knn) => {
            Some("align.match_method: dieser Deskriptor braucht NORM_HAMMING")
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> std::result::Result<Config, String> {
        let config: Config = serde_json::from_str(json).map_err(|e| e.to_string())?;
        config.validate().map_err(|e| e.to_string())?;
        Ok(config)
    }

    #[test]
    fn defaults_are_valid_and_round_trip() {
        let config = Config::default();
        config.validate().unwrap();
        assert_eq!(parse(&config.to_json()).unwrap(), config);
        assert_eq!(parse("{}").unwrap(), config);
    }

    #[test]
    fn partial_section_keeps_other_defaults() {
        let config = parse(r#"{"align": {"rans_threshold": 2.5}}"#).unwrap();
        assert_eq!(config.align.rans_threshold, 2.5);
        assert_eq!(config.align.min_good_matches, 20);
    }

    #[test]
    fn unknown_names_are_rejected() {
        let error = parse(r#"{"stack": {"pyramid": {"pyramid_min_size": 64}}}"#).unwrap_err();
        assert!(error.contains("pyramid_min_size"), "{error}");
    }

    #[test]
    fn all_mistakes_are_reported_together() {
        let error =
            parse(r#"{"input": {"resample": 0}, "align": {"rans_threshold": -1}}"#).unwrap_err();
        assert!(error.contains("resample") && error.contains("rans_threshold"));
    }

    #[test]
    fn matching_combinations() {
        for (json, ok) in [
            (
                r#"{"detector":"SIFT","descriptor":"SIFT","match_method":"KNN"}"#,
                true,
            ),
            (r#"{"detector":"SIFT","descriptor":"SIFT"}"#, false),
            (r#"{"detector":"SIFT"}"#, false),
            (
                r#"{"detector":"SURF","descriptor":"SIFT","match_method":"KNN"}"#,
                true,
            ),
            (r#"{"detector":"AKAZE","descriptor":"AKAZE"}"#, true),
            (r#"{"detector":"ORB","descriptor":"AKAZE"}"#, false),
            (r#"{"match_method":"KNN"}"#, false),
        ] {
            let result = parse(&format!(r#"{{"align": {json}}}"#));
            assert_eq!(result.is_ok(), ok, "{json}: {result:?}");
        }
    }

    #[test]
    fn byte_order_mark_is_accepted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bom.json");
        std::fs::write(&path, "\u{feff}{}").unwrap();
        assert_eq!(Config::load(&path).unwrap(), Config::default());
    }

    #[test]
    fn committed_schema_is_current() {
        let committed = include_str!("../../../schema/focusstacker.schema.json");
        assert_eq!(
            committed,
            Config::json_schema(),
            "neu erzeugen: cargo run -- --schema schema/focusstacker.schema.json --overwrite"
        );
    }

    #[test]
    fn the_readme_lists_every_option_with_its_default() {
        fn collect(value: &serde_json::Value, path: &str, rows: &mut Vec<(String, String)>) {
            for (name, value) in value.as_object().unwrap() {
                let path = format!("{path}{name}");
                if value.is_object() {
                    collect(value, &format!("{path}."), rows);
                } else {
                    rows.push((path, value.to_string().replace(".0", "")));
                }
            }
        }
        let readme = include_str!("../../../README.md");
        let mut listed = Vec::new();
        let mut section = String::new();
        for line in readme.lines() {
            if let Some(heading) = line.strip_prefix("#### ") {
                let name = heading.split('`').nth(1);
                section = name.map(|name| format!("{name}.")).unwrap_or_default();
            }
            // Name, values, default and meaning.
            let cells: Vec<&str> = line.trim_matches('|').split(" | ").collect();
            if let [name, .., default, _] = cells[..] {
                let default = default
                    .trim_matches('`')
                    .replace(".0", "")
                    .replace(", ", ",");
                listed.push((
                    format!("{section}{}", name.trim().trim_matches('`')),
                    default,
                ));
            }
        }
        let mut options = Vec::new();
        let config = serde_json::to_value(Config::default()).unwrap();
        collect(&config, "", &mut options);
        assert!(options.len() > 50);
        for option in options {
            assert!(listed.contains(&option), "README.md: {option:?}");
        }
    }
}
