#include "acl_runner.h"
#include "ozz_runner.h"

int main(int argc, char** argv) try {
  fs::path clips, dumps, json;
  uint32_t joint = UINT32_MAX;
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
    else if (key == "--joint")
      joint = std::stoul(argv[i + 1]);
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
  std::vector<std::string> ids;
  for (const auto& entry : fs::directory_iterator(clips)) {
    if (entry.is_regular_file() && entry.path().extension() == ".sclip")
      ids.push_back(entry.path().stem().string());
  }
  std::sort(ids.begin(), ids.end());
  check(!ids.empty(), "No .sclip files");
  for (const auto& id : ids) {
    std::cerr << "bench " << id << '\n';
    Clip clip(clips, id);
    Schedule s(clip, trials, cooks, joint);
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
