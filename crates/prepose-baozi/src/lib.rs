//! Thin bridge between [`baozi`] scenes and [`prepose_cook`] offline animation inputs.
//!
//! This crate keeps [`prepose`] and [`prepose_cook`] free of any DCC/asset parser dependencies
//! while translating conditioned [`baozi::Scene`] hierarchies, animations, morph tracks, and
//! timeline markers into [`prepose_cook::RawSkeleton`] and [`prepose_cook::RawClip`].
//!
//! # Whole-scene DFS bone-indexing contract
//!
//! [`extract_skeleton`] (and its sibling `afterpose-baozi::extract_skeleton`) strictly indexes
//! every reachable scene node in [`baozi::Scene::nodes_preorder`] order (`0..N`, `parent < child`).
//! Do **not** build a skin-local bone subset from a single `baozi::Skin` when feeding cooked clips
//! into `prepose` or handing poses off to `afterpose` — skinning palettes should remap via
//! [`ExtractedSkeleton::joint_of`] / [`ExtractedSkeleton::node_of`] against this unified
//! whole-scene skeleton so `prepose`, `afterpose`, and host mesh skinning share one exact joint
//! index space.
//!
//! # Recommended workflow
//!
//! 1. Build an animation-only conditioning pipeline with [`conditioning_pipeline`] (built on
//!    [`baozi::Pipeline::new`] so mesh vertex precision and skin influence counts are preserved)
//!    and attach it to [`baozi::Importer::with_postprocess`], or run [`condition_scene`] directly
//!    on an already-loaded [`baozi::Scene`].
//! 2. Inspect [`baozi::ImportReport::diagnostics`] (or pass the report into [`extract_from_report`]).
//! 3. Feed the resulting [`ExtractedSkeleton::raw`] and [`ExtractedClip::raw`] into
//!    [`prepose_cook::diagnose_clip`] and [`prepose_cook::cook`] (for closed-loop clips with
//!    `looping = true`, set `CookConfig::deduplicate_loop_end_frame = true` so the runtime loop
//!    period matches [`ExtractedClip::duration_sec`] and [`ExtractedClip::markers`]).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod clip;
mod conditioning;
mod error;
mod skeleton;

pub use clip::{
    ClipDiagnostic, ClipDiagnosticKind, ClipExtractConfig, ClockCheck, ExtractedClip,
    ExtrapolationPolicy, PointerPolicy, QuaternionPolicy, RootJointSelector, RootMotionPolicy,
    ScalarChannelBinding, extract_clip, extract_clips,
};
pub use conditioning::{
    ConditioningConfig, ConditioningReport, condition_scene, conditioning_pipeline,
};
pub use error::BridgeError;
pub use skeleton::{
    ExtractedSkeleton, LossyTransformReport, SkeletonConfig, TransformDecomposePolicy,
    extract_skeleton,
};

use baozi::{Diagnostic, ImportReport, Scene, Severity};

/// Combined configuration for [`extract_scene`] and [`extract_from_report`].
#[derive(Clone, Debug)]
pub struct ExtractConfig {
    /// Skeleton hierarchy and rest-pose extraction settings.
    pub skeleton: SkeletonConfig,
    /// Per-clip channel, clock, morph, and root-motion extraction settings.
    pub clip: ClipExtractConfig,
    /// Reject an [`ImportReport`] if it contains error-severity diagnostics or dropped
    /// error diagnostics due to truncation. Defaults to `true`.
    pub reject_import_errors: bool,
}

impl Default for ExtractConfig {
    fn default() -> Self {
        Self {
            skeleton: SkeletonConfig::default(),
            clip: ClipExtractConfig::default(),
            reject_import_errors: true,
        }
    }
}

/// Complete scene extraction output ready for [`prepose_cook::cook`] or
/// [`prepose_cook::build_database`].
#[derive(Clone, Debug)]
pub struct ExtractedScene {
    /// DFS pre-order skeleton (`parent < child`) plus `NodeId <-> u16` mappings.
    pub skeleton: ExtractedSkeleton,
    /// Extracted animation clips with preserved markers and scalar target bindings.
    pub clips: Vec<ExtractedClip>,
    /// Retained import diagnostics when extracted via [`extract_from_report`].
    pub import_diagnostics: Vec<Diagnostic>,
}

/// Extracts a unified [`ExtractedSkeleton`] and all [`ExtractedClip`]s from a conditioned
/// [`baozi::Scene`].
pub fn extract_scene(scene: &Scene, config: &ExtractConfig) -> Result<ExtractedScene, BridgeError> {
    let skeleton = extract_skeleton(scene, &config.skeleton)?;
    let clips = extract_clips(scene, &skeleton, &config.clip)?;
    Ok(ExtractedScene {
        skeleton,
        clips,
        import_diagnostics: Vec::new(),
    })
}

/// Validates [`ImportReport::diagnostics`] and extracts [`ExtractedSkeleton`] and all
/// [`ExtractedClip`]s from [`ImportReport::scene`], retaining all diagnostics on the result.
pub fn extract_from_report(
    report: &ImportReport,
    config: &ExtractConfig,
) -> Result<ExtractedScene, BridgeError> {
    if config.reject_import_errors {
        let truncated_error = report.max_dropped_diagnostic_severity() == Some(Severity::Error);
        if report.has_errors() || truncated_error {
            let messages = report
                .errors()
                .map(|d| format!("[{}] {}", d.code, d.message))
                .collect::<Vec<_>>();
            return Err(BridgeError::ImportReportHasErrors {
                error_count: messages.len(),
                truncated_error,
                messages,
            });
        }
    }
    let mut extracted = extract_scene(&report.scene, config)?;
    extracted.import_diagnostics = report.diagnostics.clone();
    Ok(extracted)
}
