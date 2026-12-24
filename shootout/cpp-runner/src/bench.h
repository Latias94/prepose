#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Trs = std::array<float, 10>;
constexpr float tolerance = 0.0001f;
constexpr int ops = 1024;
static_assert(sizeof(float) == 4);

inline void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

inline uint32_t read_word(std::istream& in) {
  unsigned char b[4];
  in.read(reinterpret_cast<char*>(b), 4);
  return b[0] | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
}
inline float read_float(std::istream& in) {
  uint32_t bits = read_word(in);
  float value;
  std::memcpy(&value, &bits, 4);
  check(std::isfinite(value), "Non-finite input");
  return value;
}
inline void write_word(std::ostream& out, uint32_t x) {
  for (int i = 0; i < 4; ++i) out.put(static_cast<char>(x >> (8 * i)));
}

struct Clip {
  std::string name;
  uint32_t n, frames;
  float rate;
  std::vector<uint32_t> parents;
  std::vector<float> radii;
  std::vector<Trs> rest, keys;

  Clip(const fs::path& dir, const std::string& id) : name(id) {
    std::ifstream in(dir / (id + ".sclip"), std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    check(read_word(in) == 0x504c4353 && read_word(in) == 1, "Bad SCLP header");
    n = read_word(in);
    frames = read_word(in);
    rate = read_float(in);
    check(n > 0 && n <= 1024 && frames >= 2 && frames <= 1500 && rate == 30.f && read_word(in) == 0,
          "Expected clamped 30 Hz fixture");
    for (uint32_t j = 0; j < n; ++j) {
      auto p = read_word(in);
      check(j == 0 ? p == UINT32_MAX : p < j, "Bad parent");
      parents.push_back(p);
    }
    for (uint32_t j = 0; j < n; ++j) {
      radii.push_back(read_float(in));
      check(radii.back() > 0, "Bad shell radius");
    }
    rest.resize(n);
    keys.resize(n * frames);
    for (auto* block : {&rest, &keys}) {
      for (auto& trs : *block)
        for (auto& v : trs) v = read_float(in);
    }
    check(in.peek() == EOF, "Trailing data");
  }

  uint32_t timed_joint() const {
    const auto target = std::min(37u, n / 2);
    uint32_t best = target;
    int distance = int(n);
    for (uint32_t j = 0; j < n; ++j) {
      int delta = std::abs(int(j) - int(target));
      if (delta >= distance) continue;
      for (uint32_t f = 1; f < frames; ++f) {
        if (keys[f * n + j] != keys[j]) {
          best = j;
          distance = delta;
          break;
        }
      }
    }
    return best;
  }

  template <class Sample>
  void dump(const fs::path& dir, const std::string& engine, Sample sample) const {
    std::ofstream out(dir / (name + "." + engine + ".spose"), std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    write_word(out, 2 * frames - 1);
    write_word(out, n);
    std::vector<Trs> pose(n);
    for (uint32_t i = 0; i < 2 * frames - 1; ++i) {
      sample((i * 0.5f) / rate, pose);
      for (const auto& trs : pose) {
        for (float v : trs) {
          uint32_t bits;
          std::memcpy(&bits, &v, 4);
          write_word(out, bits);
        }
      }
    }
    out.close();
  }
};

inline uint64_t splitmix(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Make the entire output buffer observable without a timed checksum pass.
inline void consume(const void* ptr) {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "r"(ptr) : "memory");
#else
  static const void* volatile sink;
  sink = ptr;
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

using Times = std::array<float, ops>;
struct Schedule {
  Times sequential, random;
  int trials, cooks;
  uint32_t target;
  uint64_t fingerprint = 0;

  Schedule(const Clip& c, int count, int cook_count, uint32_t joint)
      : trials(count), cooks(cook_count), target(joint == UINT32_MAX ? c.timed_joint() : joint) {
    uint64_t state = 0xdeadbeef;
    for (int i = 0; i < ops; ++i) {
      const auto tick = splitmix(state) % ((c.frames - 1) << 16);
      fingerprint = fingerprint * 31 + tick;
      random[i] = (float(tick) / 65536.f) / c.rate;
      sequential[i] = float(i % c.frames) / c.rate;
    }
  }

  template <class Op>
  double time(const Times& times, Op op) const {
    std::vector<double> samples;
    for (int trial = 0; trial <= trials; ++trial) {
      const auto start = Clock::now();
      for (float t : times) op(t);
      const auto elapsed = Clock::now() - start;
      if (trial) samples.push_back(std::chrono::duration<double, std::nano>(elapsed).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2] / ops;
  }

  template <class Build>
  auto cook(Build build, double& ms) const {
    auto result = build();
    std::vector<double> samples;
    for (int trial = 0; trial < cooks; ++trial) {
      const auto start = Clock::now();
      auto next = build();
      consume(next.get());
      const auto elapsed = Clock::now() - start;
      samples.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
      result = std::move(next);
    }
    std::sort(samples.begin(), samples.end());
    ms = samples[cooks / 2];
    return result;
  }
};

struct Metrics {
  size_t bytes;
  double cook, seq, random, fk, joint = -1., blend = -1.;
  void write(std::ostream& out, const Clip& c, const Schedule& s, const char* engine) const {
    out << std::setprecision(15) << "{\"clip\":" << std::quoted(c.name)
        << ",\"joint_index\":" << (joint < 0 ? "null" : std::to_string(s.target))
        << ",\"engine\":\"" << engine
        << "\",\"bytes\":" << bytes << ",\"cook_ms\":" << cook << ",\"rayon_ms\":null"
        << ",\"schedule\":" << s.fingerprint << ",\"sequential_ns\":" << seq
        << ",\"random_ns\":" << random << ",\"fk_ns\":" << fk << ",\"joint_ns\":";
    if (joint < 0)
      out << "null";
    else
      out << joint;
    out << ",\"blend_ns\":";
    if (blend < 0)
      out << "null";
    else
      out << blend;
    out << "}";
  }
};
