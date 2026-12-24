#pragma once

#include "bench.h"
#include <acl/core/ansi_allocator.h>
#include <acl/compression/track_array.h>
#include <acl/compression/compress.h>
#include <acl/compression/output_stats.h>
#include <acl/decompression/decompress.h>
#include <rtm/matrix3x4f.h>
#include <rtm/vqvf.h>
#include <memory>

inline rtm::vqvf vqv(const Trs& v) {
  return rtm::vqv_set(rtm::quat_load(v.data() + 3), rtm::vector_load3(v.data()),
                      rtm::vector_load3(v.data() + 7));
}
struct Writer : acl::track_writer {
  using Mode = acl::default_sub_track_mode;
  static constexpr Mode get_default_rotation_mode() { return Mode::variable; }
  static constexpr Mode get_default_translation_mode() { return Mode::variable; }
  static constexpr Mode get_default_scale_mode() { return Mode::variable; }
  const rtm::vqvf* rest;
  rtm::vqvf* pose;
  rtm::quatf RTM_SIMD_CALL get_variable_default_rotation(uint32_t j) const {
    return rest[j].rotation;
  }
  rtm::vector4f RTM_SIMD_CALL get_variable_default_translation(uint32_t j) const {
    return rest[j].translation;
  }
  rtm::vector4f RTM_SIMD_CALL get_variable_default_scale(uint32_t j) const { return rest[j].scale; }
  void RTM_SIMD_CALL write_rotation(uint32_t j, rtm::quatf_arg0 v) { pose[j].rotation = v; }
  void RTM_SIMD_CALL write_translation(uint32_t j, rtm::vector4f_arg0 v) {
    pose[j].translation = v;
  }
  void RTM_SIMD_CALL write_scale(uint32_t j, rtm::vector4f_arg0 v) { pose[j].scale = v; }
};
struct ReleaseTracks {
  acl::ansi_allocator* allocator;
  void operator()(acl::compressed_tracks* tracks) const {
    allocator->deallocate(tracks, tracks->get_size());
  }
};

inline auto clamped_acl_settings() {
  auto settings = acl::get_default_compression_settings();
  settings.optimize_loops = false;
  return settings;
}

inline Metrics run_acl(const Clip& c, const Schedule& s, const fs::path& dir) {
  acl::ansi_allocator allocator;
  acl::track_array_vqvf tracks(allocator, c.n);
  std::vector<rtm::vqvf> rest(c.n), pose(c.n);
  for (uint32_t j = 0; j < c.n; ++j) {
    acl::track_desc_transformf desc;
    desc.output_index = j;
    desc.parent_index = j ? c.parents[j] : acl::k_invalid_track_index;
    desc.precision = tolerance;
    desc.shell_distance = c.radii[j];
    desc.default_value = rest[j] = vqv(c.rest[j]);
    tracks[j] = acl::track_vqvf::make_reserve(desc, allocator, c.frames, c.rate);
    for (uint32_t f = 0; f < c.frames; ++f) tracks[j][f] = vqv(c.keys[f * c.n + j]);
  }
  tracks.set_looping_policy(acl::sample_looping_policy::clamp);
  const auto settings = clamped_acl_settings();
  Metrics m;
  auto compressed = s.cook(
      [&] {
        acl::compressed_tracks* result = nullptr;
        acl::output_stats stats;
        auto error = acl::compress_track_list(allocator, tracks, settings, result, stats);
        if (error.any()) throw std::runtime_error(error.c_str());
        return std::unique_ptr<acl::compressed_tracks, ReleaseTracks>(result, {&allocator});
      },
      m.cook);
  m.bytes = compressed->get_size();
  acl::decompression_context<acl::default_transform_decompression_settings> ctx;
  check(ctx.initialize(*compressed), "ACL initialization failed");
  Writer writer{{}, rest.data(), pose.data()};
  auto sample = [&](float time) {
    ctx.seek(time, acl::sample_rounding_policy::none);
    ctx.decompress_tracks(writer);
  };
  c.dump(dir, "acl", [&](float t, std::vector<Trs>& out) {
    sample(t);
    for (uint32_t j = 0; j < c.n; ++j) {
      rtm::vector_store3(pose[j].translation, out[j].data());
      rtm::quat_store(pose[j].rotation, out[j].data() + 3);
      rtm::vector_store3(pose[j].scale, out[j].data() + 7);
    }
  });
  auto decode = [&](float t) {
    sample(t);
    consume(pose.data());
  };
  m.seq = s.time(s.sequential, decode);
  m.random = s.time(s.random, decode);
  if (s.target < c.n) {
    m.joint = s.time(s.random, [&](float t) {
      ctx.seek(t, acl::sample_rounding_policy::none);
      ctx.decompress_track(s.target, writer);
      consume(&pose[s.target]);
    });
  }
  std::vector<rtm::matrix3x4f> models(c.n);
  m.fk = s.time(s.random, [&](float t) {
    sample(t);
    for (uint32_t j = 0; j < c.n; ++j) {
      auto local = rtm::matrix_from_vqv(pose[j]);
      models[j] = j ? rtm::matrix_mul(local, models[c.parents[j]]) : local;
    }
    consume(models.data());
  });
  return m;
}

#ifdef PREPOSE_ACL_SELF_TEST
inline void test_acl_clamped_endpoint() {
  acl::ansi_allocator allocator;
  acl::track_array_vqvf tracks(allocator, 1);
  acl::track_desc_transformf desc;
  desc.output_index = 0;
  tracks[0] = acl::track_vqvf::make_reserve(desc, allocator, 3, 30.f);
  tracks[0][0] = tracks[0][2] = vqv({0, 0, 0, 0, 0, 0, 1, 1, 1, 1});
  tracks[0][1] = vqv({1, 0, 0, 0, 0, 0, 1, 1, 1, 1});
  tracks.set_looping_policy(acl::sample_looping_policy::clamp);
  acl::compressed_tracks* result = nullptr;
  acl::output_stats stats;
  auto error = acl::compress_track_list(allocator, tracks, clamped_acl_settings(), result, stats);
  if (error.any()) throw std::runtime_error(error.c_str());
  std::unique_ptr<acl::compressed_tracks, ReleaseTracks> compressed(result, {&allocator});
  check(compressed->get_looping_policy() == acl::sample_looping_policy::clamp &&
            compressed->get_num_samples_per_track() == 3,
        "ACL removed the duplicate endpoint of a clamped clip");
}
#endif
