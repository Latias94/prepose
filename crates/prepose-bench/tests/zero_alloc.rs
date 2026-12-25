//! Strict zero-allocation gate for every `prepose` runtime hot path.
//!
//! Runs in its own test binary with a counting `#[global_allocator]` so any accidental `Vec`/`Box`
//! allocation inside `parse`, `sample_*`, `PoseBlender` (including scale promotion & negative
//! additive preflight), `validate_binding_ref`, or `local_to_*` fails immediately.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::alloc::System;

use glam::{Affine3A, Mat4, Quat, Vec3};
use prepose::{
    AccumulatorMeta, AdditivePose, AdditivePoseRef, BlendLayer, BlendModeConfig, ClipBinding,
    ClipBindingRef, ClipView, CompiledLodMask, DualQuat, JointVelocity, LocalPose, LocalPoseMut,
    MissingJointPolicy, PoseAccumulator, PoseAccumulatorMut, PoseBlender, PoseWriter,
    RootMotionDelta, RootTime, RootTranslationBlend, SampleTime, ScaleBlock8, ScaleInheritance,
    SkeletonView, TrBlock8, Transform, blend_root_motion, local_to_dual_quats, local_to_model,
    local_to_model_lod, local_to_skinning_affines_mapped, local_to_skinning_matrices,
    local_to_skinning_matrices_mapped, validate_binding_ref,
};
use prepose_bench::{cook_fixture, make_humanoid_fixture};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegates directly to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: delegates directly to the system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegates directly to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegates directly to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn assert_zero_alloc<R>(label: &str, f: impl FnOnce() -> R) -> R {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let out = f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(count, 0, "{label} performed {count} heap allocations!");
    out
}

struct SliceWriter<'a>(&'a mut [Transform]);

impl PoseWriter for SliceWriter<'_> {
    fn write_rotation(&mut self, joint: usize, rotation: Quat) {
        self.0[joint].rotation = rotation;
    }
    fn write_translation(&mut self, joint: usize, translation: Vec3) {
        self.0[joint].translation = translation;
    }
    fn write_scale(&mut self, joint: usize, scale: Vec3) {
        self.0[joint].scale = scale;
    }
}

#[test]
fn all_runtime_hot_paths_perform_zero_heap_allocations() {
    let fixture = make_humanoid_fixture(65, 96, 0x1234_5678, false);
    let scaled_fixture = make_humanoid_fixture(65, 64, 0x5678_1234, true);
    let bytes = cook_fixture(&fixture).bytes;
    let scaled_bytes = cook_fixture(&scaled_fixture).bytes;
    let rest_pose = LocalPose::from_transforms(&fixture.skeleton.rest_pose);
    let sk = SkeletonView {
        parents: &fixture.skeleton.parents,
        rest_pose: rest_pose.as_ref(),
        skeleton_hash: ClipView::parse(&bytes).unwrap().header().skeleton_hash,
    };

    let clip_pre = ClipView::parse(&bytes).unwrap();
    let scaled_clip = ClipView::parse(&scaled_bytes).unwrap();
    let id_binding = ClipBinding::try_identity(&clip_pre, &sk).unwrap();
    let mapped_indices: Vec<u16> = (0..65).rev().collect();
    let mapped_binding = ClipBinding::try_mapped(
        &clip_pre,
        &sk,
        &mapped_indices,
        MissingJointPolicy::FillRest,
    )
    .unwrap();
    let lod_mask = CompiledLodMask::compile(&fixture.skeleton.parents, &[10, 14, 18]).unwrap();

    let mut pose_a = LocalPose::identity(65, true);
    let mut pose_b = LocalPose::identity(65, true);
    let mut pose_scaled = LocalPose::identity(65, true);
    let mut pose_out = LocalPose::identity(65, true);
    let mut additive = AdditivePose::identity(65, true);
    scaled_clip
        .sample_pose(
            SampleTime::new(7, 0),
            ClipBindingRef::Identity { joint_count: 65 },
            Some(rest_pose.as_ref()),
            &mut additive.as_mut(),
        )
        .unwrap();
    let mut acc = PoseAccumulator::new(65, true);
    let mut aos_out = vec![Transform::IDENTITY; 65];
    let mut vel_out = vec![JointVelocity::ZERO; 65];
    let mut scalar_out = vec![0.0_f32; 5];
    let mut models = vec![Affine3A::IDENTITY; 65];
    let mut skin_mats = vec![Mat4::IDENTITY; 65];
    let mut skin_affines = vec![Affine3A::IDENTITY; 16];
    let mut dqs = vec![DualQuat::IDENTITY; 16];
    let mut rot_scratch = vec![Quat::IDENTITY; 65];
    let palette: Vec<u16> = (0..16).collect();
    let palette_inv_bind: Vec<Affine3A> = fixture.inverse_bind[..16].to_vec();
    let joint_mask = vec![0.8_f32; 65];
    let blend_cfg = BlendModeConfig::default();

    let mut stack_tr = [TrBlock8::IDENTITY; 9];
    let mut stack_scale = [ScaleBlock8::IDENTITY; 9];
    let mut stack_out_tr = [TrBlock8::IDENTITY; 9];
    let mut stack_out_scale = [ScaleBlock8::IDENTITY; 9];
    let mut stack_w = [[0.0_f32; 8]; 9];
    let mut stack_meta = AccumulatorMeta::default();
    let mut stack_unit = true;

    let t0 = SampleTime::new(17, 24_576);
    let t1 = SampleTime::new(53, 49_152);

    // Keep this in the same test as the other gates. The counting allocator
    // is process-wide, so concurrent test setup would contaminate the count.
    let bank = prepose_cook::build_database(
        &[(
            &scaled_fixture.skeleton,
            &scaled_fixture.clip,
            &scaled_fixture.config,
        )],
        &prepose_cook::DatabaseConfig {
            max_chunk_bytes: 8192,
            ..Default::default()
        },
    )
    .unwrap();
    let hot = ClipView::parse(&bank.hot_clips[0]).unwrap();
    let db = assert_zero_alloc("PDB0 parse", || {
        prepose::DatabaseView::parse(&bank.database_header).unwrap()
    });
    let pages: Vec<_> = bank
        .chunks
        .iter()
        .map(|page| {
            Some(assert_zero_alloc("PBCK parse", || {
                prepose::BulkChunkView::parse(&page.bytes).unwrap()
            }))
        })
        .collect();
    for (provider, tier) in [
        (pages.as_slice(), prepose::SampleTier::FullResident),
        (&[][..], prepose::SampleTier::HotFallback),
    ] {
        assert_zero_alloc("database pose, writer, joint and velocity", || {
            let binding = ClipBindingRef::Identity { joint_count: 65 };
            let rest = Some(rest_pose.as_ref());
            assert_eq!(
                db.sample_pose(0, hot, t0, binding, rest, provider, &mut pose_a.as_mut())
                    .unwrap(),
                tier
            );
            assert_eq!(
                db.sample_pose_writer(
                    0,
                    hot,
                    t0,
                    binding,
                    rest,
                    provider,
                    &mut SliceWriter(&mut aos_out)
                )
                .unwrap(),
                tier
            );
            assert_eq!(
                db.sample_joint(
                    0,
                    hot,
                    t0,
                    32,
                    Some(scaled_fixture.skeleton.rest_pose[32]),
                    provider
                )
                .unwrap()
                .1,
                tier
            );
            assert_eq!(
                db.sample_with_velocity(
                    0,
                    hot,
                    t0,
                    binding,
                    rest,
                    provider,
                    &mut pose_b.as_mut(),
                    vel_out.as_mut_slice()
                )
                .unwrap(),
                tier
            );
        });
    }

    // Evict only the second page at a seam, then refill it on the next query.
    let boundary = (1..hot.header().segment_count)
        .find(|&i| db.segment_chunk_id(0, i) == Some(1))
        .unwrap();
    let seam = SampleTime::new((boundary << hot.header().segment_shift) - 1, 32768);
    let mut snapshot = pages.clone();
    assert_zero_alloc("PBCK eviction and remount at a segment boundary", || {
        for (a, b, tier) in [
            (true, false, prepose::SampleTier::Mixed),
            (false, false, prepose::SampleTier::HotFallback),
            (true, true, prepose::SampleTier::FullResident),
        ] {
            snapshot[0] = if a { pages[0] } else { None };
            snapshot[1] = if b { pages[1] } else { None };
            let actual = db
                .sample_pose(
                    0,
                    hot,
                    seam,
                    ClipBindingRef::Identity { joint_count: 65 },
                    Some(rest_pose.as_ref()),
                    snapshot.as_slice(),
                    &mut pose_out.as_mut(),
                )
                .unwrap();
            assert_eq!(actual, tier);
        }
    });

    assert_zero_alloc("ClipView::parse", || ClipView::parse(&bytes).unwrap());

    let clip = ClipView::parse(&bytes).unwrap();
    scaled_clip
        .sample_pose(
            t0,
            ClipBindingRef::Identity { joint_count: 65 },
            Some(rest_pose.as_ref()),
            &mut pose_scaled.as_mut(),
        )
        .unwrap();

    assert_zero_alloc("validate_binding_ref", || {
        validate_binding_ref(&clip, &sk, id_binding.as_ref()).unwrap();
        validate_binding_ref(&clip, &sk, mapped_binding.as_ref()).unwrap();
    });

    assert_zero_alloc("sample_pose (Identity + Mapped)", || {
        clip.sample_pose(
            t0,
            id_binding.as_ref(),
            Some(rest_pose.as_ref()),
            &mut pose_a.as_mut(),
        )
        .unwrap();
        clip.sample_pose(
            t1,
            mapped_binding.as_ref(),
            Some(rest_pose.as_ref()),
            &mut pose_b.as_mut(),
        )
        .unwrap();
    });

    assert_zero_alloc("sample_pose (no_alloc stack view)", || {
        let mut view = LocalPoseMut::try_new_tracked(
            65,
            &mut stack_tr,
            Some(&mut stack_scale),
            &mut stack_unit,
        )
        .unwrap();
        clip.sample_pose(
            t0,
            ClipBindingRef::Identity { joint_count: 65 },
            Some(rest_pose.as_ref()),
            &mut view,
        )
        .unwrap();
    });

    assert_zero_alloc("sample_pose_writer (AoS)", || {
        let mut writer = SliceWriter(&mut aos_out);
        clip.sample_pose_writer(
            t0,
            id_binding.as_ref(),
            Some(rest_pose.as_ref()),
            &mut writer,
        )
        .unwrap();
    });

    assert_zero_alloc("sample_joint O(1)", || {
        for j in [0, 7, 15, 32, 64] {
            let _ = clip
                .sample_joint(t0, j, Some(fixture.skeleton.rest_pose[j]))
                .unwrap();
        }
    });

    assert_zero_alloc("sample_with_velocity + sample_smoothed_velocity", || {
        clip.sample_with_velocity(
            t0,
            id_binding.as_ref(),
            Some(rest_pose.as_ref()),
            &mut pose_a.as_mut(),
            vel_out.as_mut_slice(),
        )
        .unwrap();
        clip.sample_smoothed_velocity(
            t0,
            2,
            id_binding.as_ref(),
            Some(rest_pose.as_ref()),
            vel_out.as_mut_slice(),
        )
        .unwrap();
    });

    assert_zero_alloc("sample_root + sample_root_delta", || {
        let _ = clip.sample_root(t0).unwrap();
        let _ = clip
            .sample_root_delta(RootTime::new(-1, t0), RootTime::new(2, t1))
            .unwrap();
    });

    assert_zero_alloc("sample_scalars + sample_scalar", || {
        clip.sample_scalars(t0, &mut scalar_out).unwrap();
        let _ = clip.sample_scalar(t0, 4).unwrap();
    });

    assert_zero_alloc(
        "PoseBlender scale promotion + negative additive + full stack accumulator + root blend",
        || {
            let layers = [
                BlendLayer {
                    pose: pose_a.as_ref(),
                    weight: 0.65,
                    joint_mask: None,
                    coverage_mask: None,
                },
                BlendLayer {
                    pose: pose_scaled.as_ref(),
                    weight: 0.35,
                    joint_mask: Some(&joint_mask),
                    coverage_mask: None,
                },
            ];
            PoseBlender::blend_layers(
                &layers,
                rest_pose.as_ref(),
                &blend_cfg,
                &mut acc.as_mut(),
                &mut pose_out.as_mut(),
            )
            .unwrap();

            // Full borrowed stack accumulator lifecycle (non-unit -> unit order)
            let mut stack_acc = PoseAccumulatorMut::try_new_zeroed(
                65,
                &mut stack_tr,
                Some(&mut stack_scale),
                &mut stack_w,
                &mut stack_meta,
            )
            .unwrap();
            let mut stack_out = LocalPoseMut::try_new_tracked(
                65,
                &mut stack_out_tr,
                Some(&mut stack_out_scale),
                &mut stack_unit,
            )
            .unwrap();
            PoseBlender::accumulate_layer(&mut stack_acc, layers[1], blend_cfg.simd_mode).unwrap();
            PoseBlender::accumulate_layer(
                &mut stack_acc,
                BlendLayer {
                    pose: pose_b.as_ref(),
                    weight: 0.4,
                    joint_mask: None,
                    coverage_mask: None,
                },
                blend_cfg.simd_mode,
            )
            .unwrap();
            PoseBlender::finalize(&stack_acc, rest_pose.as_ref(), &blend_cfg, &mut stack_out)
                .unwrap();

            // Positive + negative (subtractive scale preflight) additive local & mesh-space
            PoseBlender::apply_additive_local(
                &mut pose_out.as_mut(),
                AdditivePoseRef::from_local_ref(additive.as_ref().as_local_ref()),
                0.35,
                Some(&joint_mask),
                None,
                &blend_cfg,
            )
            .unwrap();
            PoseBlender::apply_additive_local(
                &mut pose_out.as_mut(),
                AdditivePoseRef::from_local_ref(additive.as_ref().as_local_ref()),
                -0.25,
                Some(&joint_mask),
                None,
                &blend_cfg,
            )
            .unwrap();
            PoseBlender::apply_additive_mesh_space(
                &sk,
                &mut pose_out.as_mut(),
                additive.as_ref(),
                0.25,
                Some(&joint_mask),
                None,
                &blend_cfg,
                &mut rot_scratch,
            )
            .unwrap();
            let _ = blend_root_motion(
                &[
                    (RootMotionDelta::IDENTITY, 0.5),
                    (
                        RootMotionDelta {
                            translation: Vec3::Z,
                            rotation: Quat::IDENTITY,
                        },
                        0.5,
                    ),
                ],
                RootTranslationBlend::default(),
            );
        },
    );

    // Restore rigid unit-scale pose before rigid DualQuat export
    clip.sample_pose(
        t0,
        id_binding.as_ref(),
        Some(rest_pose.as_ref()),
        &mut pose_out.as_mut(),
    )
    .unwrap();

    assert_zero_alloc("FK + skinning + LOD + dual quats", || {
        local_to_model(
            &sk,
            pose_out.as_ref(),
            Affine3A::IDENTITY,
            ScaleInheritance::FullAffine,
            &mut models,
        )
        .unwrap();
        local_to_model_lod(
            &sk,
            pose_out.as_ref(),
            lod_mask.active_joints(),
            Affine3A::IDENTITY,
            ScaleInheritance::IgnoreParentScale,
            &mut models,
        )
        .unwrap();
        local_to_skinning_matrices(
            &sk,
            pose_out.as_ref(),
            Affine3A::IDENTITY,
            Affine3A::IDENTITY,
            ScaleInheritance::FullAffine,
            &fixture.inverse_bind,
            &mut models,
            &mut skin_mats,
        )
        .unwrap();
        local_to_skinning_matrices_mapped(
            &sk,
            pose_out.as_ref(),
            Affine3A::IDENTITY,
            Affine3A::IDENTITY,
            ScaleInheritance::FullAffine,
            &palette,
            &palette_inv_bind,
            &mut models,
            &mut skin_mats[..16],
        )
        .unwrap();
        local_to_skinning_affines_mapped(
            &sk,
            pose_out.as_ref(),
            Affine3A::IDENTITY,
            Affine3A::IDENTITY,
            ScaleInheritance::FullAffine,
            &palette,
            &palette_inv_bind,
            &mut models,
            &mut skin_affines,
        )
        .unwrap();
        local_to_dual_quats(
            &sk,
            pose_out.as_ref(),
            Affine3A::IDENTITY,
            Affine3A::IDENTITY,
            &palette,
            &palette_inv_bind,
            &mut models,
            &mut dqs,
        )
        .unwrap();
    });
}
