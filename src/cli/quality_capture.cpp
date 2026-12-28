#include "src/cli/quality_projection.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#ifdef ENGINE_ENABLE_HIP
#include "src/models/qwen38_flash_next/engine.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

namespace superroc::cli {
namespace {
using json::Value;
constexpr int kVocab = 248320;

int Index(const Value& v, int limit) {
  const double x = v.as_double(-1);
  if (!(x >= 0 && x < limit && x == std::floor(x)))
    throw std::runtime_error("invalid index");
  return static_cast<int>(x);
}

const Value& Field(const Value& v, const char* key) {
  const auto* f = v.find(key);
  if (!f)
    throw std::runtime_error(std::string("missing ") + key);
  return *f;
}

struct Window {
  std::vector<int32_t> tokens;
  std::vector<int> positions;
};

std::vector<Window> Windows(const char* path, std::string& digest) {
  std::ifstream file(path, std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot open fixture");
  std::string data((std::istreambuf_iterator<char>(file)),
                   std::istreambuf_iterator<char>());
  digest = crypto::Sha256Hex(
      {reinterpret_cast<const uint8_t*>(data.data()), data.size()});
  std::istringstream lines(data);
  std::vector<Window> windows;
  for (std::string line; std::getline(lines, line);) {
    auto doc = json::parse(line);
    if (Index(Field(doc, "w"), 20) != static_cast<int>(windows.size()))
      throw std::runtime_error("expected consecutive window ids");
    Window w;
    for (auto& id : Field(doc, "ids").items())
      w.tokens.push_back(Index(id, kVocab));
    if (w.tokens.empty() || w.tokens.size() > 2048)
      throw std::runtime_error("invalid Qwen4 v2 window");
    int prev = 0;
    for (auto& p : Field(doc, "positions").items()) {
      int n = Index(p, static_cast<int>(w.tokens.size()));
      if (n <= prev)
        throw std::runtime_error("expected increasing positions");
      w.positions.push_back(n);
      prev = n;
    }
    if (w.positions.size() != 512)
      throw std::runtime_error("expected 512 positions");
    windows.push_back(std::move(w));
  }
  if (windows.size() != 20)
    throw std::runtime_error("expected 20 windows");
  return windows;
}
}  // namespace

int QualityCapture(std::span<const char* const> args) try {
  if (args.size() != 4) {
    std::cerr << "superroc quality-capture MODEL.gguf quality-v2.jsonl "
                 "teacher.jsonl OUT.jsonl\n";
    return args.size() == 1 && std::string_view(args[0]) == "--help" ? 0 : 2;
  }
#ifndef ENGINE_ENABLE_HIP
  throw std::runtime_error("HIP build required");
#else
  namespace qfn = models::qwen38_flash_next;
  std::string digest, error;
  const auto windows = Windows(args[1], digest);
  std::ifstream teacher(args[2]);
  if (!teacher)
    throw std::runtime_error("cannot open plain teacher JSONL");
  for (auto key : {"SUPERROC_FN_SPLIT_HEAD", "SUPERROC_MTP_SPLIT_HEAD",
                   "SUPERROC_SPEC_CTRL"})
    if (setenv(key, "0", 1))
      throw std::runtime_error("cannot disable drafting");
  auto model = qfn::Model::Load(
      args[0], qfn::ModelOptions{.max_context = 2056, .max_logit_rows = 2048},
      &error);
  if (!model)
    throw std::runtime_error(error);
  if (model->VocabSize() != kVocab)
    throw std::runtime_error("unexpected vocabulary");
  auto session =
      model->CreateSession(core::SessionMode::kAutoregressive, 2056, &error);
  if (!session)
    throw std::runtime_error(error);
  std::unique_ptr<FILE, decltype(&std::fclose)> output(
      std::fopen(args[3], "wx"), &std::fclose);
  if (!output)
    throw std::runtime_error("cannot create output or file already exists");
  std::string line;
  std::vector<float> rows;
  for (size_t w = 0; w < windows.size(); ++w) {
    const auto& window = windows[w];
    session->Reset();
    const auto n = window.tokens.size();
    rows.resize(n * kVocab);
    if (!session->PrefillLogits(window.tokens, static_cast<uint32_t>(n), rows,
                                &error))
      throw std::runtime_error(error);
    for (int p : window.positions) {
      if (!std::getline(teacher, line))
        throw std::runtime_error("missing teacher row");
      const auto t = json::parse(line);
      int target = window.tokens[p];
      if (t.member_str("fixture") != digest ||
          Index(Field(t, "w"), 20) != static_cast<int>(w) ||
          Index(Field(t, "position"), 2048) != p ||
          Index(Field(t, "target"), kVocab) != target)
        throw std::runtime_error("teacher and fixture disagree");
      std::vector<int> ids;
      for (const auto& id : Field(t, "ids").items())
        ids.push_back(Index(id, kVocab));
      if (ids.size() != 200)
        throw std::runtime_error("expected 200 teacher ids");
      // Position p is predicted by the logit row after token p-1.
      auto result = capture::Project(
          std::span<const float>(rows).subspan((p - 1) * kVocab, kVocab), ids,
          target);
      auto out = Value::object();
      out["fixture"] = digest;
      out["w"] = w;
      out["position"] = p;
      out["target"] = target;
      out["ids"] = Field(t, "ids");
      out["top1"] = result.top;
      out["target_lp"] = result.target;
      auto lp = Value::array();
      for (auto x : result.lp)
        lp.push_back(x);
      out["lp"] = std::move(lp);
      if (std::fprintf(output.get(), "%s\n", out.dump().c_str()) < 0)
        throw std::runtime_error("output write failed");
    }
  }
  if (std::getline(teacher, line) || teacher.bad())
    throw std::runtime_error("unexpected teacher data");
  if (std::fclose(output.release()))
    throw std::runtime_error("output close failed");
  std::cerr
      << "Qwen4 v2: 10240 rows, full head, one prefill per window, no drafts\n";
  return 0;
#endif
} catch (const std::exception& e) {
  std::cerr << "quality-capture: " << e.what() << '\n';
  return 1;
}
}  // namespace superroc::cli
