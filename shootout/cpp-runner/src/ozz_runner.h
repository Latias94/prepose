#pragma once

#include "bench.h"
#include <ozz/animation/offline/animation_builder.h>
#include <ozz/animation/offline/animation_optimizer.h>
#include <ozz/animation/offline/raw_animation.h>
#include <ozz/animation/offline/raw_skeleton.h>
#include <ozz/animation/offline/skeleton_builder.h>
#include <ozz/animation/runtime/animation.h>
#include <ozz/animation/runtime/blending_job.h>
#include <ozz/animation/runtime/local_to_model_job.h>
#include <ozz/animation/runtime/sampling_job.h>
#include <ozz/animation/runtime/skeleton.h>
#include <ozz/base/maths/soa_transform.h>

namespace anim = ozz::animation;
namespace offline = anim::offline;
using SoaPose = std::vector<ozz::math::SoaTransform>;

inline ozz::math::Transform unpack(const Trs& v) {
  return {{v[0], v[1], v[2]}, {v[3], v[4], v[5], v[6]}, {v[7], v[8], v[9]}};
}
inline void build_joint(const Clip& c, uint32_t j, offline::RawSkeleton::Joint& dst) {
  dst.name = ("j" + std::to_string(j)).c_str();
  dst.transform = unpack(c.rest[j]);
  for (uint32_t k = j + 1; k < c.n; ++k) {
    if (c.parents[k] == j) {
      dst.children.emplace_back();
      build_joint(c, k, dst.children.back());
    }
  }
}
inline Trs unpack_lane(const ozz::math::SoaTransform& v, int lane) {
  auto get = [lane](ozz::math::SimdFloat4 value) {
    float a[4];
    ozz::math::StorePtrU(value, a);
    return a[lane];
  };
  return {get(v.translation.x), get(v.translation.y), get(v.translation.z), get(v.rotation.x),
          get(v.rotation.y),    get(v.rotation.z),    get(v.rotation.w),    get(v.scale.x),
          get(v.scale.y),       get(v.scale.z)};
}

inline Metrics run_ozz(const Clip& c, const Schedule& s, const fs::path& dir) {
  offline::RawSkeleton raw_skeleton;
  raw_skeleton.roots.resize(1);
  build_joint(c, 0, raw_skeleton.roots[0]);
  auto sk = offline::SkeletonBuilder{}(raw_skeleton);
  check(sk && sk->num_joints() == int(c.n), "Bad ozz skeleton");
  std::vector<uint32_t> canonical(c.n);
  std::vector<int> dfs(c.n, -1);
  offline::RawAnimation raw;
  raw.duration = float(c.frames - 1) / c.rate;
  raw.tracks.resize(c.n);
  offline::AnimationOptimizer optimizer;
  optimizer.setting = {tolerance, 0.1f};
  for (uint32_t j = 0; j < c.n; ++j) {
    auto k = std::stoul(sk->joint_names()[j] + 1);
    check(k < c.n && dfs[k] == -1, "Bad ozz joint mapping");
    canonical[j] = uint32_t(k);
    dfs[k] = int(j);
    check(sk->joint_parents()[j] == (k ? dfs[c.parents[k]] : -1), "Bad ozz parent mapping");
    optimizer.joints_setting_override[int(j)] = {tolerance, c.radii[k]};
    auto& track = raw.tracks[j];
    for (uint32_t f = 0; f < c.frames; ++f) {
      const auto v = unpack(c.keys[f * c.n + k]);
      const float t = float(f) / c.rate;
      track.translations.push_back({t, v.translation});
      track.rotations.push_back({t, v.rotation});
      track.scales.push_back({t, v.scale});
    }
  }
  Metrics m;
  auto animation = s.cook(
      [&] {
        offline::RawAnimation optimized;
        check(optimizer(raw, *sk, &optimized), "ozz optimizer failed");
        auto result = offline::AnimationBuilder{}(optimized);
        check(bool(result), "ozz builder failed");
        return result;
      },
      m.cook);
  m.bytes = animation->size();
  SoaPose pose(sk->num_soa_joints());
  anim::SamplingJob::Context context(c.n);
  anim::SamplingJob job;
  job.animation = animation.get();
  job.context = &context;
  job.output = ozz::make_span(pose);
  auto sample = [&](float t) {
    job.ratio = std::clamp(t / raw.duration, 0.f, 1.f);
    check(job.Run(), "ozz sampling failed");
  };
  c.dump(dir, "ozz", [&](float t, std::vector<Trs>& out) {
    sample(t);
    for (uint32_t j = 0; j < c.n; ++j) out[canonical[j]] = unpack_lane(pose[j / 4], j % 4);
  });
  auto decode = [&](float t) {
    sample(t);
    consume(pose.data());
  };
  m.seq = s.time(s.sequential, decode);
  m.random = s.time(s.random, decode);

  SoaPose inputs[4];
  anim::BlendingJob::Layer layers[4];
  constexpr float weights[] = {0.4f, 0.3f, 0.2f, 0.1f};
  for (int i = 0; i < 4; ++i) {
    sample(s.random[i]);
    inputs[i] = pose;
    layers[i].transform = ozz::make_span(inputs[i]);
    layers[i].weight = weights[i];
  }
  anim::BlendingJob blend;
  blend.layers = layers;
  blend.rest_pose = sk->joint_rest_poses();
  blend.output = ozz::make_span(pose);
  m.blend = s.time(s.random, [&](float) {
    check(blend.Run(), "ozz blend failed");
    consume(pose.data());
  });
  std::vector<ozz::math::Float4x4> models(c.n);
  anim::LocalToModelJob fk;
  fk.skeleton = sk.get();
  fk.input = ozz::make_span(pose);
  fk.output = ozz::make_span(models);
  m.fk = s.time(s.random, [&](float t) {
    sample(t);
    check(fk.Run(), "ozz FK failed");
    consume(models.data());
  });
  return m;
}
