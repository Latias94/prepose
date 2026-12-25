use baozi::postprocess::{PostProcessDiagnostic, PostProcessReport};
use baozi::{
    BakeEulerRotations, ClipSplitSpec, NormalizeVrm, PassStage, Pipeline, ReorderSkinPalette,
    SanitizeAnimations, Scene, SceneSpace, SplitAnimationClips,
};

use crate::BridgeError;

/// Configuration for the minimal, lossless animation-conditioning pipeline built on
/// [`Pipeline::new`] (no GPU vertex narrowing or 4-weight bone truncation).
#[derive(Clone, Debug)]
pub struct ConditioningConfig {
    /// Target coordinate system, length unit, and UV convention.
    /// Defaults to [`SceneSpace::GLTF`] (right-handed, Y-up, meters).
    pub target_space: SceneSpace,
    /// Run [`NormalizeVrm`] before coordinate conversion (upgrades VRM 0.x facing and
    /// materializes explicit 7 cm `_vrm_tail` leaf nodes; no-op on non-VRM scenes).
    pub normalize_vrm: bool,
    /// Animation sanitization settings. Defaults to
    /// `SanitizeAnimations::for_character().with_min_key_interval_sec(0.0).with_sort_and_dedup_markers(false)`
    /// so non-Euler `Bezier` tracks are lowered losslessly to `CubicSpline` while preserving all
    /// distinct `f64` keyframes and authored markers for downstream [`crate::ClockCheck`].
    pub sanitize_animations: SanitizeAnimations,
    /// Euler rotation baking configuration. Defaults to
    /// `BakeEulerRotations::default().with_approximate_extrapolation(true)` (approximates
    /// non-`Clamp` Euler extrapolation when present).
    pub bake_euler_rotations: BakeEulerRotations,
    /// Optional single-timeline clip splitting specifications executed in [`PassStage::Animation`].
    pub split_clips: Vec<ClipSplitSpec>,
    /// Optional GPU skin palette DFS reordering. Disabled (`None`) by default because
    /// `prepose-baozi` extracts a unified skeleton from `scene.nodes_preorder()`.
    pub reorder_skin_palette: Option<ReorderSkinPalette>,
}

impl Default for ConditioningConfig {
    fn default() -> Self {
        Self {
            target_space: SceneSpace::GLTF,
            normalize_vrm: true,
            sanitize_animations: SanitizeAnimations::for_character()
                .with_min_key_interval_sec(0.0)
                .with_sort_and_dedup_markers(false),
            bake_euler_rotations: BakeEulerRotations::default()
                .with_approximate_extrapolation(true),
            split_clips: Vec::new(),
            reorder_skin_palette: None,
        }
    }
}

impl ConditioningConfig {
    /// Creates a conditioning configuration targeting `target_space`.
    pub fn for_space(target_space: SceneSpace) -> Self {
        Self {
            target_space,
            ..Self::default()
        }
    }

    /// Sets the target coordinate space.
    #[must_use]
    pub fn with_target_space(mut self, target_space: SceneSpace) -> Self {
        self.target_space = target_space;
        self
    }

    /// Enables or disables VRM 0.x -> 1.0 normalization.
    #[must_use]
    pub fn with_normalize_vrm(mut self, enabled: bool) -> Self {
        self.normalize_vrm = enabled;
        self
    }

    /// Replaces the animation sanitization pass configuration.
    #[must_use]
    pub fn with_sanitize_animations(mut self, sanitize: SanitizeAnimations) -> Self {
        self.sanitize_animations = sanitize;
        self
    }

    /// Replaces the Euler baking pass configuration.
    #[must_use]
    pub fn with_bake_euler_rotations(mut self, bake: BakeEulerRotations) -> Self {
        self.bake_euler_rotations = bake;
        self
    }

    /// Controls whether non-`Clamp` (`Linear`) Euler extrapolation is approximated by
    /// [`BakeEulerRotations`].
    #[must_use]
    pub fn with_approximate_extrapolation(mut self, allow: bool) -> Self {
        self.bake_euler_rotations = self
            .bake_euler_rotations
            .with_approximate_extrapolation(allow);
        self
    }

    /// Configures clip splitting specs applied at the end of [`PassStage::Animation`].
    #[must_use]
    pub fn with_split_clips(mut self, specs: Vec<ClipSplitSpec>) -> Self {
        self.split_clips = specs;
        self
    }

    /// Optionally enables [`ReorderSkinPalette`] alongside animation conditioning.
    #[must_use]
    pub fn with_reorder_skin_palette(mut self, reorder: ReorderSkinPalette) -> Self {
        self.reorder_skin_palette = Some(reorder);
        self
    }
}

/// Summary of diagnostics returned by [`condition_scene`].
#[derive(Clone, Debug, Default)]
pub struct ConditioningReport {
    /// Post-processing diagnostics emitted by `baozi`.
    pub diagnostics: Vec<PostProcessDiagnostic>,
    /// Whether `baozi`'s diagnostic cap omitted any diagnostics.
    pub diagnostics_truncated: bool,
}

/// Builds a minimal animation-conditioning [`baozi::Pipeline`] starting from [`Pipeline::new`].
///
/// Unlike `Pipeline::for_gpu` / `Pipeline::for_character`, this pipeline performs only VRM
/// normalization, space conversion, animation sanitization (with non-Euler `Bezier -> CubicSpline`
/// lowering), Euler baking (`with_approximate_extrapolation(true)` by default), and optional clip
/// splitting / skin palette reordering — leaving original vertex precision and bone weights
/// untouched.
pub fn conditioning_pipeline(config: &ConditioningConfig) -> Pipeline {
    let mut pipeline = Pipeline::new();
    if config.normalize_vrm {
        pipeline = pipeline.with_normalize_vrm(NormalizeVrm::default());
    }
    pipeline = pipeline
        .with_target_space(config.target_space)
        .with_sanitize_animations(config.sanitize_animations)
        .with_bake_euler_rotations(config.bake_euler_rotations);
    if !config.split_clips.is_empty() {
        pipeline = pipeline.with_stage(
            PassStage::Animation,
            SplitAnimationClips::new(config.split_clips.clone()),
        );
    }
    if let Some(reorder) = config.reorder_skin_palette {
        pipeline = pipeline.with_reorder_skin_palette(reorder);
    }
    pipeline
}

/// Runs [`conditioning_pipeline`] in place on `scene` after validating structural integrity,
/// retaining all diagnostics.
pub fn condition_scene(
    scene: &mut Scene,
    config: &ConditioningConfig,
) -> Result<ConditioningReport, BridgeError> {
    scene
        .validate()
        .map_err(|e| BridgeError::InvalidScene(e.to_string()))?;
    let pipeline = conditioning_pipeline(config);
    let report: PostProcessReport = pipeline.run_report(scene)?;
    let diagnostics_truncated = report.dropped_diagnostics() > 0;
    let diagnostics = report.into_diagnostics();
    Ok(ConditioningReport {
        diagnostics,
        diagnostics_truncated,
    })
}
