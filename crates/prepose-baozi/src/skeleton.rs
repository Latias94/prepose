use baozi::Scene;
use baozi::scene::{AuthoredTransform, AuthoredTransform64, NodeId};
use glam::{Quat, Vec3};
use prepose::math::sqrt_f64;
use prepose::{NO_PARENT, Transform};
use prepose_cook::RawSkeleton;

use crate::BridgeError;

/// Maximum joint count supported by `prepose` (`u16::MAX` is reserved for `NO_PARENT`).
const MAX_JOINTS: usize = prepose::format::MAX_JOINTS;

/// Policy for converting authored matrix local transforms into rest-pose TRS.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum TransformDecomposePolicy {
    /// Strictly require shear-free TRS-decomposable transforms (`try_to_trs()`).
    #[default]
    Strict,
    /// Fall back to `decompose_trs_lossy()` on sheared matrices, recording reconstruction
    /// errors in [`ExtractedSkeleton::lossy_transforms`] and optionally rejecting errors
    /// exceeding `max_reconstruction_error`.
    Lossy {
        /// Optional maximum allowed elementwise `f64` matrix reconstruction error.
        max_reconstruction_error: Option<f64>,
    },
}

/// Configuration for [`extract_skeleton`].
#[derive(Clone, Debug)]
pub struct SkeletonConfig {
    /// How to handle authored matrix transforms when extracting rest-pose TRS.
    pub transform_policy: TransformDecomposePolicy,
    /// Reject scenes that contain nodes unreachable from `scene.roots`, duplicate/out-of-range
    /// child links, mismatched parent pointers, or cyclic links. Defaults to `true`.
    pub reject_unreachable_nodes: bool,
    /// Populate [`ExtractedSkeleton::canonical_paths`] via [`Scene::canonical_node_paths`].
    /// Defaults to `true`. Disable for very deep anonymous hierarchies to avoid quadratic
    /// path-string memory growth.
    pub collect_canonical_paths: bool,
    /// Optional explicit skeleton hash override copied into [`RawSkeleton::skeleton_hash`].
    pub skeleton_hash: Option<u64>,
}

impl Default for SkeletonConfig {
    fn default() -> Self {
        Self {
            transform_policy: TransformDecomposePolicy::Strict,
            reject_unreachable_nodes: true,
            collect_canonical_paths: true,
            skeleton_hash: None,
        }
    }
}

/// Reconstruction error record emitted when [`TransformDecomposePolicy::Lossy`] removes
/// static matrix shear from a node.
#[derive(Clone, Debug, PartialEq)]
pub struct LossyTransformReport {
    /// Source scene node ID.
    pub node: NodeId,
    /// Assigned DFS joint index in [`ExtractedSkeleton::raw`].
    pub joint: u16,
    /// Optional authored node name.
    pub name: Option<String>,
    /// Maximum absolute elementwise difference between the authored `f64` affine matrix and
    /// the matrix recomposed from the lossily decomposed TRS.
    pub max_matrix_error: f64,
}

/// Extracted unified DFS pre-order skeleton (`parent < child`) plus deterministic bidirectional
/// node/joint mappings.
#[derive(Clone, Debug)]
pub struct ExtractedSkeleton {
    /// `prepose-cook` skeleton ready for `cook` or `diagnose_clip`.
    pub raw: RawSkeleton,
    /// Reachable scene nodes in joint index order (`joint -> NodeId`).
    pub preorder_nodes: Vec<NodeId>,
    /// Deterministic `O(1)` lookup indexed by `NodeId::index()` (`NodeId -> Option<u16>`).
    node_to_joint: Vec<Option<u16>>,
    /// Authored node names in joint index order.
    pub joint_names: Vec<Option<String>>,
    /// Format-agnostic canonical paths from [`Scene::canonical_node_paths`] in joint index order
    /// (empty when [`SkeletonConfig::collect_canonical_paths`] is `false`).
    pub canonical_paths: Vec<String>,
    /// Physical unit scale (`meters per scene unit`) applied to convert translations to meters.
    pub unit_scale_to_meters: f64,
    /// Nodes whose static matrix transforms required lossy TRS decomposition.
    pub lossy_transforms: Vec<LossyTransformReport>,
}

impl ExtractedSkeleton {
    /// Returns the assigned `prepose` joint index (`0..len`) for a scene [`NodeId`].
    #[inline]
    pub fn joint_of(&self, node: NodeId) -> Option<u16> {
        self.node_to_joint.get(node.index()).copied().flatten()
    }

    /// Returns the scene [`NodeId`] corresponding to a `prepose` joint index.
    #[inline]
    pub fn node_of(&self, joint: u16) -> Option<NodeId> {
        self.preorder_nodes.get(joint as usize).copied()
    }

    /// Resolves a VRM humanoid bone name (such as `"hips"` or `"leftHand"`) to its joint index.
    pub fn humanoid_joint(&self, scene: &Scene, vrm_bone_name: &str) -> Option<u16> {
        let node = scene.vrm.as_deref()?.human_bone(vrm_bone_name)?;
        self.joint_of(node)
    }

    /// Number of joints in the extracted skeleton.
    #[inline]
    pub fn len(&self) -> usize {
        self.preorder_nodes.len()
    }

    /// Returns `true` if the skeleton has no joints.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.preorder_nodes.is_empty()
    }
}

/// Extracts a unified DFS pre-order [`RawSkeleton`] over all reachable scene nodes in
/// [`Scene::nodes_preorder`] order.
///
/// Every parent joint index is strictly smaller than all of its descendant indices
/// (`parent < child`), and root nodes use [`prepose::NO_PARENT`].
///
/// # Indexing contract
///
/// Joint indices (`0..len`) always correspond to the whole-scene DFS pre-order rather than a
/// single `baozi::Skin` joint subset, matching `afterpose-baozi::extract_skeleton` 1:1. Host
/// engines must keep this unified whole-scene skeleton for runtime sampling and remap per-skin
/// inverse-bind palettes through [`ExtractedSkeleton::joint_of`] instead of re-indexing per skin.
pub fn extract_skeleton(
    scene: &Scene,
    config: &SkeletonConfig,
) -> Result<ExtractedSkeleton, BridgeError> {
    if let TransformDecomposePolicy::Lossy {
        max_reconstruction_error: Some(limit),
    } = config.transform_policy
        && (!limit.is_finite() || limit < 0.0)
    {
        return Err(BridgeError::InvalidLossyErrorLimit(limit));
    }

    let unit_scale_to_meters = match scene.space.unit_scale_to_meters {
        Some(s) if s.is_finite() && s > 0.0 => s,
        Some(_) => {
            return Err(BridgeError::UnsupportedUnitScale {
                unit_scale_to_meters: scene.space.unit_scale_to_meters,
            });
        }
        None => 1.0,
    };

    if config.reject_unreachable_nodes {
        validate_strict_hierarchy(scene)?;
    }

    let preorder_nodes = scene.nodes_preorder();
    if preorder_nodes.is_empty() {
        return Err(BridgeError::EmptySkeleton);
    }
    if config.reject_unreachable_nodes && preorder_nodes.len() != scene.nodes.len() {
        return Err(BridgeError::UnreachableNodes {
            total_nodes: scene.nodes.len(),
            reachable_nodes: preorder_nodes.len(),
        });
    }
    if preorder_nodes.len() > MAX_JOINTS {
        return Err(BridgeError::TooManyJoints {
            count: preorder_nodes.len(),
            max: MAX_JOINTS,
        });
    }

    let mut node_to_joint = vec![None; scene.nodes.len()];
    let mut parents = Vec::with_capacity(preorder_nodes.len());
    let mut rest_pose = Vec::with_capacity(preorder_nodes.len());
    let mut joint_names = Vec::with_capacity(preorder_nodes.len());
    let mut all_paths = if config.collect_canonical_paths {
        scene.canonical_node_paths()
    } else {
        Vec::new()
    };
    let mut canonical_paths = if config.collect_canonical_paths {
        Vec::with_capacity(preorder_nodes.len())
    } else {
        Vec::new()
    };
    let mut lossy_transforms = Vec::new();

    for (joint_idx, &node_id) in preorder_nodes.iter().enumerate() {
        let joint = u16::try_from(joint_idx).map_err(|_| BridgeError::TooManyJoints {
            count: preorder_nodes.len(),
            max: MAX_JOINTS,
        })?;
        let node = &scene[node_id];
        let parent_joint = match node.parent {
            None => NO_PARENT,
            Some(parent_node) => {
                let p = node_to_joint
                    .get(parent_node.index())
                    .copied()
                    .flatten()
                    .ok_or(BridgeError::UnreachableNodes {
                        total_nodes: scene.nodes.len(),
                        reachable_nodes: preorder_nodes.len(),
                    })?;
                debug_assert!(
                    p < joint,
                    "nodes_preorder violated parent < child invariant"
                );
                p
            }
        };

        let local64 = node.local_transform_f64();
        let is_matrix = matches!(node.transform, AuthoredTransform::Matrix(_));
        let (t64, r64, s64) = match local64.try_to_trs() {
            Some(trs) => {
                if let TransformDecomposePolicy::Lossy {
                    max_reconstruction_error,
                } = config.transform_policy
                    && is_matrix
                {
                    let err = matrix_reconstruction_error(&local64, trs);
                    if let Some(limit) = max_reconstruction_error
                        && (!err.is_finite() || err > limit)
                    {
                        return Err(BridgeError::LossyTransformErrorExceeded {
                            node: node_id,
                            name: node.name.clone(),
                            max_matrix_error: err,
                            limit,
                        });
                    }
                    if err > 1e-12 {
                        lossy_transforms.push(LossyTransformReport {
                            node: node_id,
                            joint,
                            name: node.name.clone(),
                            max_matrix_error: err,
                        });
                    }
                }
                trs
            }
            None => match config.transform_policy {
                TransformDecomposePolicy::Strict => {
                    if !local64.is_valid() {
                        return Err(BridgeError::NonFiniteTransform {
                            node: node_id,
                            name: node.name.clone(),
                        });
                    }
                    return Err(BridgeError::ShearedOrNonTrsTransform {
                        node: node_id,
                        name: node.name.clone(),
                    });
                }
                TransformDecomposePolicy::Lossy {
                    max_reconstruction_error,
                } => {
                    if !local64.is_valid() {
                        return Err(BridgeError::NonFiniteTransform {
                            node: node_id,
                            name: node.name.clone(),
                        });
                    }
                    let trs = local64.decompose_trs_lossy().ok_or_else(|| {
                        BridgeError::ShearedOrNonTrsTransform {
                            node: node_id,
                            name: node.name.clone(),
                        }
                    })?;
                    let err = matrix_reconstruction_error(&local64, trs);
                    if let Some(limit) = max_reconstruction_error
                        && (!err.is_finite() || err > limit)
                    {
                        return Err(BridgeError::LossyTransformErrorExceeded {
                            node: node_id,
                            name: node.name.clone(),
                            max_matrix_error: err,
                            limit,
                        });
                    }
                    lossy_transforms.push(LossyTransformReport {
                        node: node_id,
                        joint,
                        name: node.name.clone(),
                        max_matrix_error: err,
                    });
                    trs
                }
            },
        };

        let t64_meters = t64.map(|v| v * unit_scale_to_meters);
        let transform =
            narrow_trs(t64_meters, r64, s64).ok_or_else(|| BridgeError::NonFiniteTransform {
                node: node_id,
                name: node.name.clone(),
            })?;

        node_to_joint[node_id.index()] = Some(joint);
        parents.push(parent_joint);
        rest_pose.push(transform);
        joint_names.push(node.name.clone());
        if config.collect_canonical_paths {
            let path = all_paths
                .get_mut(node_id.index())
                .map(core::mem::take)
                .unwrap_or_default();
            canonical_paths.push(path);
        }
    }

    Ok(ExtractedSkeleton {
        raw: RawSkeleton {
            parents,
            rest_pose,
            bone_shell_radii: None,
            skeleton_hash: config.skeleton_hash,
        },
        preorder_nodes,
        node_to_joint,
        joint_names,
        canonical_paths,
        unit_scale_to_meters,
        lossy_transforms,
    })
}

fn validate_strict_hierarchy(scene: &Scene) -> Result<(), BridgeError> {
    let n = scene.nodes.len();
    let mut seen_root = vec![false; n];
    for &root in &scene.roots {
        let idx = root.index();
        if idx >= n {
            return Err(BridgeError::InvalidScene(format!(
                "root {root:?} out of bounds for {n} nodes"
            )));
        }
        if seen_root[idx] {
            return Err(BridgeError::InvalidScene(format!(
                "duplicate root {root:?}"
            )));
        }
        seen_root[idx] = true;
        if scene.nodes[idx].parent.is_some() {
            return Err(BridgeError::InvalidScene(format!(
                "root {root:?} has non-None parent"
            )));
        }
    }
    let mut seen_child = vec![false; n];
    for (p_idx, node) in scene.nodes.iter().enumerate() {
        let p_id = NodeId::new(p_idx as u32);
        if let Some(parent) = node.parent
            && parent.index() >= n
        {
            return Err(BridgeError::InvalidScene(format!(
                "node {p_id:?} parent {parent:?} out of bounds"
            )));
        }
        for &child in &node.children {
            let c_idx = child.index();
            if c_idx >= n {
                return Err(BridgeError::InvalidScene(format!(
                    "node {p_id:?} child {child:?} out of bounds"
                )));
            }
            if seen_child[c_idx] || seen_root[c_idx] {
                return Err(BridgeError::InvalidScene(format!(
                    "node {child:?} has duplicate parent or cycle link from {p_id:?}"
                )));
            }
            seen_child[c_idx] = true;
            if scene.nodes[c_idx].parent != Some(p_id) {
                return Err(BridgeError::InvalidScene(format!(
                    "node {child:?} parent {:?} does not match parent {p_id:?}",
                    scene.nodes[c_idx].parent
                )));
            }
        }
    }
    Ok(())
}

fn matrix_reconstruction_error(
    local64: &AuthoredTransform64,
    trs: ([f64; 3], [f64; 4], [f64; 3]),
) -> f64 {
    let orig_mat = local64.to_matrix_f64();
    let recomp_mat = AuthoredTransform64::Trs {
        translation: trs.0,
        rotation: trs.1,
        scale: trs.2,
    }
    .to_matrix_f64();
    max_matrix_diff(orig_mat, recomp_mat)
}

fn narrow_trs(t: [f64; 3], r: [f64; 4], s: [f64; 3]) -> Option<Transform> {
    let norm = sqrt_f64(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
    if !norm.is_finite() || norm == 0.0 {
        return None;
    }
    let ru = r.map(|v| (v / norm) as f32);
    let tr = Transform::new(
        Vec3::from_array(t.map(|v| v as f32)),
        Quat::from_array(ru),
        Vec3::from_array(s.map(|v| v as f32)),
    );
    if !tr.is_finite() || tr.rotation.length_squared() == 0.0 {
        return None;
    }
    Some(tr)
}

fn max_matrix_diff(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> f64 {
    let mut max_err = 0.0_f64;
    for col in 0..4 {
        for row in 0..4 {
            let d = (a[col][row] - b[col][row]).abs();
            if d.is_nan() {
                return f64::NAN;
            }
            if d > max_err {
                max_err = d;
            }
        }
    }
    max_err
}
