#include "acl_runner.h"
#include "ozz_runner.h"

int main(int argc, char** argv) try {
  fs::path clips, dumps, json;
  int trials = 21, cooks = 3;
  for (int i = 1; i < argc; i += 2) {
    check(i + 1 < argc, "Missing option value");
    std::string key = argv[i];
    if (key == "--clips-dir")
      clips = argv[i + 1];
    else if (key == "--dumps-dir")
      dumps = argv[i + 1];
    else if (key == "--out-json")
      json = argv[i + 1];
    else if (key == "--trials")
      trials = std::stoi(argv[i + 1]);
    else if (key == "--cook-trials")
      cooks = std::stoi(argv[i + 1]);
    else
      throw std::runtime_error("Unknown option: " + key);
  }
  check(!clips.empty() && !dumps.empty() && !json.empty(),
        "Expected --clips-dir DIR --dumps-dir DIR --out-json FILE");
  check(trials > 0 && trials % 2 && cooks > 0 && cooks % 2, "Expected positive odd trial counts");
  fs::create_directories(dumps);
  std::ofstream out(json);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out << "{\"compiler\":\"" << SHOOTOUT_COMPILER << "\",\"ozz_simd\":\""
      << ozz::math::SimdImplementationName() << "\",\"rows\":[\n";
  bool first = true;
  for (auto id :
       {"locomotion_24j_90f", "humanoid_65j_120f", "crowd_128j_64f", "mocap_agile_65j_180f"}) {
    std::cerr << "bench " << id << '\n';
    Clip clip(clips, id);
    Schedule s(clip, trials, cooks);
    if (!first) out << ",\n";
    first = false;
    run_acl(clip, s, dumps).write(out, clip, s, "acl");
    out << ",\n";
    run_ozz(clip, s, dumps).write(out, clip, s, "ozz");
  }
  out << "\n]}\n";
  out.close();
  return 0;
} catch (const std::exception& e) {
  std::cerr << "shootout_cpp: " << e.what() << '\n';
  return 1;
}
