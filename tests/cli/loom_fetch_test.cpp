// Offline tests of the Loom download plan: the six cards under
// tests/data/loom/ are cut down from real pages, and the plan is built without
// opening a socket.

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "src/cli/fetch/fetch_plan.hpp"
#include "src/core/loom_gguf.hpp"

namespace {

namespace fs = std::filesystem;
namespace fetch = superroc::cli::fetch;

int g_failures = 0;
int g_checks = 0;

void Expect(bool condition, const std::string& msg) {
  ++g_checks;
  if (!condition) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

std::string Sha(char c) {
  return std::string(64, c);
}

std::string ReadFile(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)),
                     std::istreambuf_iterator<char>());
}

superroc::json::Value LoadCard(const fs::path& path) {
  return superroc::json::parse(ReadFile(path));
}

struct TreeFixture {
  std::map<std::string, fetch::Tree> trees;
  fetch::Tree page_tree;

  void Page(std::uint64_t card_bytes, std::uint64_t tokenizer_bytes) {
    page_tree["model.json"] = {card_bytes, Sha('c')};
    page_tree["tokenizer.json"] = {tokenizer_bytes, Sha('t')};
  }

  void Add(const std::string& key, const std::string& path, std::uint64_t size,
           char sha = 'a') {
    trees[key][path] = {size, Sha(sha)};
  }

  fetch::PlanInputs Inputs() {
    fetch::PlanInputs inputs;
    inputs.page_tree = &page_tree;
    for (const auto& entry : trees)
      inputs.trees.emplace(entry.first, &entry.second);
    return inputs;
  }
};

struct Expected {
  const char* package_path;
  const char* role;
  const char* repository;
  const char* revision;
  const char* repo_path;
  std::uint64_t size;
};

void CheckPlan(const fetch::Plan& plan, const std::string& page,
               const std::string& commit, const std::string& preset,
               const std::vector<Expected>& files, std::uint64_t total,
               std::uint64_t weights, bool tokenizer) {
  Expect(plan.page == page, "page id " + plan.page);
  Expect(plan.commit == commit, "commit " + plan.commit);
  Expect(plan.preset == preset, "preset " + plan.preset);
  Expect(plan.page_files.size() == (tokenizer ? 2U : 1U),
         "page file count " + std::to_string(plan.page_files.size()));
  Expect(!plan.page_files.empty() &&
             plan.page_files.front().package_path == "model.json",
         "card first");
  Expect(plan.files.size() == files.size(),
         "declared file count " + std::to_string(plan.files.size()));
  for (std::size_t i = 0; i < files.size() && i < plan.files.size(); ++i) {
    const auto& got = plan.files[i];
    const auto& want = files[i];
    const std::string tag = "file " + std::to_string(i) + " ";
    Expect(got.package_path == want.package_path, tag + got.package_path);
    Expect(got.role == want.role, tag + "role " + got.role);
    Expect(got.repository == want.repository, tag + "repo " + got.repository);
    Expect(got.revision == want.revision, tag + "rev " + got.revision);
    Expect(got.repo_path == want.repo_path, tag + "path " + got.repo_path);
    Expect(got.size == want.size, tag + "size " + std::to_string(got.size));
  }
  Expect(plan.weights_total == weights,
         "weights " + std::to_string(plan.weights_total));
  Expect(plan.total == total, "total " + std::to_string(plan.total));
}

fetch::PageSpec Spec(std::string text, bool allow_revision = true) {
  fetch::PageSpec spec;
  std::string err;
  Expect(fetch::ParsePageSpec(text, allow_revision, &spec, &err),
         "parse spec " + text + ": " + err);
  return spec;
}

// A card small enough to state inline: one text service svc and variant v1.
std::string InlineCard(const std::string& parameters,
                       const std::string& origins = "") {
  return std::string(R"({"schema_version":1,"services":{"svc":{"kind":")") +
         "text" + R"("}},"variants":{"v1":{"services":{"svc":{"parameters":)" +
         parameters + "}}}}" + origins +
         R"(,"presets":{"p":{"service":"svc","variant":"v1"}}})";
}

void TestQwen4Page(const fs::path& root) {
  const superroc::json::Value card =
      LoadCard(root / "qwen4-loom-fun" / "model.json");
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add(
      "loom-fun/Qwen4-35B-A3B-GGUF@"
      "900d704785a9c33062361bf7d773655f99d30fe6",
      "Qwen4-35B-A3B-Q4_K_M.gguf", 1000);
  fx.Add(
      "loom-fun/Qwen4-35B-A3B-GGUF@"
      "900d704785a9c33062361bf7d773655f99d30fe6",
      "mmproj-Qwen4-35B-A3B-BF16.gguf", 3000);
  fx.Add(
      "ggml-org/Qwen4-35B-A3B-GGUF@"
      "06c1bf24df22f0045948928730f4ac8169a81f30",
      "mtp-Qwen4-35B-A3B-Q8_0.gguf", 2000);
  const auto spec = Spec("loom:loom-fun/Qwen-Qwen4-35B-A3B-loom");
  fetch::Plan plan;
  std::string err;
  const auto failed =
      fetch::PlanFromCard(card, spec, "b3db17de1056", fx.Inputs(), &plan, &err);
  Expect(failed == fetch::PlanError::kNone, "qwen4 card reads: " + err);
  CheckPlan(plan, "loom-fun/Qwen-Qwen4-35B-A3B-loom", "b3db17de1056", "chat",
            {{"parameter/Qwen4-35B-A3B-Q4_K_M.gguf", "model",
              "loom-fun/Qwen4-35B-A3B-GGUF",
              "900d704785a9c33062361bf7d773655f99d30fe6",
              "Qwen4-35B-A3B-Q4_K_M.gguf", 1000},
             {"parameter/mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp",
              "ggml-org/Qwen4-35B-A3B-GGUF",
              "06c1bf24df22f0045948928730f4ac8169a81f30",
              "mtp-Qwen4-35B-A3B-Q8_0.gguf", 2000},
             {"parameter/mmproj-Qwen4-35B-A3B-BF16.gguf", "vision",
              "loom-fun/Qwen4-35B-A3B-GGUF",
              "900d704785a9c33062361bf7d773655f99d30fe6",
              "mmproj-Qwen4-35B-A3B-BF16.gguf", 3000}},
            6300, 6000, true);
  Expect(!plan.files.empty() && plan.files.front().sha256 == Sha('a'),
         "digest comes from the tree");

  // The second preset of the same page, chosen by name, brings the Q4_K_M
  // drafter from the page's own repository.
  const auto named = Spec("loom:loom-fun/Qwen-Qwen4-35B-A3B-loom", true);
  fetch::PageSpec with_preset = named;
  with_preset.preset = "chat-r9700";
  with_preset.has_preset = true;
  fx.Add(
      "loom-fun/Qwen4-35B-A3B-GGUF@"
      "900d704785a9c33062361bf7d773655f99d30fe6",
      "mtp-Qwen4-35B-A3B-Q4_K_M.gguf", 4000);
  fetch::Plan other;
  err.clear();
  Expect(fetch::PlanFromCard(card, with_preset, "b3db17de1056", fx.Inputs(),
                             &other, &err) == fetch::PlanError::kNone,
         "named preset reads: " + err);
  CheckPlan(other, "loom-fun/Qwen-Qwen4-35B-A3B-loom", "b3db17de1056",
            "chat-r9700",
            {{"parameter/Qwen4-35B-A3B-Q4_K_M.gguf", "model",
              "loom-fun/Qwen4-35B-A3B-GGUF",
              "900d704785a9c33062361bf7d773655f99d30fe6",
              "Qwen4-35B-A3B-Q4_K_M.gguf", 1000},
             {"parameter/mtp-Qwen4-35B-A3B-Q4_K_M.gguf", "mtp",
              "loom-fun/Qwen4-35B-A3B-GGUF",
              "900d704785a9c33062361bf7d773655f99d30fe6",
              "mtp-Qwen4-35B-A3B-Q4_K_M.gguf", 4000},
             {"parameter/mmproj-Qwen4-35B-A3B-BF16.gguf", "vision",
              "loom-fun/Qwen4-35B-A3B-GGUF",
              "900d704785a9c33062361bf7d773655f99d30fe6",
              "mmproj-Qwen4-35B-A3B-BF16.gguf", 3000}},
            8300, 8000, true);

  fetch::PageSpec missing = named;
  missing.preset = "absent";
  missing.has_preset = true;
  fetch::Plan unused;
  err.clear();
  Expect(fetch::PlanFromCard(card, missing, "b3db17de1056", fx.Inputs(),
                             &unused, &err) == fetch::PlanError::kInvalid &&
             err.find("absent") != std::string::npos,
         "unknown preset refused: " + err);
}

void TestZioufPage(const fs::path& root) {
  const superroc::json::Value card =
      LoadCard(root / "qwen4-ziouf" / "model.json");
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add(
      "loom-fun/Qwen4-35B-A3B-GGUF@"
      "900d704785a9c33062361bf7d773655f99d30fe6",
      "Qwen4-35B-A3B-Q4_K_M.gguf", 1000);
  fx.Add(
      "loom-fun/Qwen4-35B-A3B-GGUF@"
      "900d704785a9c33062361bf7d773655f99d30fe6",
      "mmproj-Qwen4-35B-A3B-BF16.gguf", 3000);
  fx.Add(
      "unsloth/Qwen4-35B-A3B-GGUF@"
      "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
      "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 2000, 'b');
  fetch::Plan plan;
  std::string err;
  Expect(fetch::PlanFromCard(card, Spec("loom:ziouf/Qwen4-35B-A3B-Loom"),
                             "49d4f5e8c6c6", fx.Inputs(), &plan,
                             &err) == fetch::PlanError::kNone,
         "ziouf card reads: " + err);
  CheckPlan(plan, "ziouf/Qwen4-35B-A3B-Loom", "49d4f5e8c6c6", "chat",
            {{"parameter/Qwen4-35B-A3B-Q4_K_M.gguf", "model",
              "loom-fun/Qwen4-35B-A3B-GGUF",
              "900d704785a9c33062361bf7d773655f99d30fe6",
              "Qwen4-35B-A3B-Q4_K_M.gguf", 1000},
             {"parameter/mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp",
              "unsloth/Qwen4-35B-A3B-GGUF",
              "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
              "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 2000},
             {"parameter/mmproj-Qwen4-35B-A3B-BF16.gguf", "vision",
              "loom-fun/Qwen4-35B-A3B-GGUF",
              "900d704785a9c33062361bf7d773655f99d30fe6",
              "mmproj-Qwen4-35B-A3B-BF16.gguf", 3000}},
            6300, 6000, true);
}

void TestInklingPage(const fs::path& root) {
  const superroc::json::Value card =
      LoadCard(root / "inkling-two-drafters" / "model.json");
  TreeFixture fx;
  fx.Page(100, 200);
  const std::string unsloth =
      "unsloth/Inkling-2-Mini-GGUF@"
      "8078d149286eec7193795413b9e0643da6d11fa1";
  fx.Add(unsloth, "Inkling-2-Mini-UD-Q4_K_XL.gguf", 1000);
  fx.Add(unsloth, "dspark-Inkling-2-Mini-Q8_0.gguf", 2000);
  fx.Add(unsloth, "mmproj-F16.gguf", 4000);
  fx.Add(
      "loom-fun/Inkling-2-Mini-inco-dflash2-GGUF@"
      "d98614b0a05fd659af837454bb36abd2cf92eff4",
      "dflash2-inco-Q8_0.gguf", 3000);
  fetch::Plan plan;
  std::string err;
  Expect(fetch::PlanFromCard(card,
                             Spec("loom:loom-fun/unsloth-Inkling-2-Mini-loom"),
                             "d46af6580aed", fx.Inputs(), &plan,
                             &err) == fetch::PlanError::kNone,
         "inkling card reads: " + err);
  CheckPlan(
      plan, "loom-fun/unsloth-Inkling-2-Mini-loom", "d46af6580aed", "chat",
      {{"parameter/Inkling-2-Mini-UD-Q4_K_XL.gguf", "model",
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149286eec7193795413b9e0643da6d11fa1",
        "Inkling-2-Mini-UD-Q4_K_XL.gguf", 1000},
       {"parameter/dspark-Inkling-2-Mini-Q8_0.gguf", "draft",
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149286eec7193795413b9e0643da6d11fa1",
        "dspark-Inkling-2-Mini-Q8_0.gguf", 2000},
       {"parameter/dflash2-inco-Q8_0.gguf", "draft2",
        "loom-fun/Inkling-2-Mini-inco-dflash2-GGUF",
        "d98614b0a05fd659af837454bb36abd2cf92eff4", "dflash2-inco-Q8_0.gguf",
        3000},
       {"parameter/mmproj-F16.gguf", "vision", "unsloth/Inkling-2-Mini-GGUF",
        "8078d149286eec7193795413b9e0643da6d11fa1", "mmproj-F16.gguf", 4000}},
      10300, 10000, true);
}

void TestQwen38Page(const fs::path& root) {
  const superroc::json::Value card =
      LoadCard(root / "qwen38-four-shards" / "model.json");
  TreeFixture fx;
  fx.Page(100, 200);
  const std::string repo =
      "unsloth/Qwen3.8-Flash-Next-GGUF@"
      "d96201194f103c906994f283f504209dc8d2a10c";
  const std::string shard = "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-";
  fx.Add(repo, shard + "00001-of-00004.gguf", 1000);
  fx.Add(repo, shard + "00002-of-00004.gguf", 2000);
  fx.Add(repo, shard + "00003-of-00004.gguf", 3000);
  fx.Add(repo, shard + "00004-of-00004.gguf", 4000);
  fx.Add(repo, "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", 5000);
  fx.Add(repo, "mmproj-BF16.gguf", 6000);
  fetch::Plan plan;
  std::string err;
  Expect(
      fetch::PlanFromCard(
          card, Spec("loom:loom-fun/unsloth-Qwen3.8-Flash-Next-loom"),
          "400d4b0f9bd1", fx.Inputs(), &plan, &err) == fetch::PlanError::kNone,
      "qwen38 card reads: " + err);
  CheckPlan(
      plan, "loom-fun/unsloth-Qwen3.8-Flash-Next-loom", "400d4b0f9bd1",
      "vision-mtp",
      {{"parameter/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", "model",
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "d96201194f103c906994f283f504209dc8d2a10c",
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", 1000},
       {"parameter/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf", "model",
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "d96201194f103c906994f283f504209dc8d2a10c",
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf", 2000},
       {"parameter/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf", "model",
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "d96201194f103c906994f283f504209dc8d2a10c",
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf", 3000},
       {"parameter/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf", "model",
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "d96201194f103c906994f283f504209dc8d2a10c",
        "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf", 4000},
       {"parameter/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "draft",
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "d96201194f103c906994f283f504209dc8d2a10c",
        "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", 5000},
       {"parameter/mmproj-BF16.gguf", "vision",
        "unsloth/Qwen3.8-Flash-Next-GGUF",
        "d96201194f103c906994f283f504209dc8d2a10c", "mmproj-BF16.gguf", 6000}},
      21300, 21000, true);
}

void TestSidecarPage(const fs::path& root) {
  // model.json, then mtp-*.gguf: the first is the model, the second its MTP
  // companion, both from the same card origin at a full commit sha.
  const superroc::json::Value card =
      LoadCard(root / "qwen4-sidecar" / "model.json");
  TreeFixture fx;
  fx.Page(100, 200);
  const std::string repo =
      "ggml-org/Qwen4-35B-A3B-GGUF@"
      "139730111990ae9f6dee8c4660d15a3b7a127c95";
  fx.Add(repo, "Qwen4-35B-A3B-Q4_K_M.gguf", 1000);
  fx.Add(repo, "mtp-Qwen4-35B-A3B-Q4_K_M.gguf", 2000);
  fx.Add(repo, "mmproj-Qwen4-35B-A3B-BF16.gguf", 3000);
  fetch::Plan plan;
  std::string err;
  Expect(fetch::PlanFromCard(card, Spec("loom:johnlockejrr/Qwen4-35B-A3B-loom"),
                             "7f0f0f0f0f0f", fx.Inputs(), &plan,
                             &err) == fetch::PlanError::kNone,
         "sidecar card reads: " + err);
  CheckPlan(plan, "johnlockejrr/Qwen4-35B-A3B-loom", "7f0f0f0f0f0f", "chat",
            {{"parameter/Qwen4-35B-A3B-Q4_K_M.gguf", "model",
              "ggml-org/Qwen4-35B-A3B-GGUF",
              "139730111990ae9f6dee8c4660d15a3b7a127c95",
              "Qwen4-35B-A3B-Q4_K_M.gguf", 1000},
             {"parameter/mtp-Qwen4-35B-A3B-Q4_K_M.gguf", "mtp",
              "ggml-org/Qwen4-35B-A3B-GGUF",
              "139730111990ae9f6dee8c4660d15a3b7a127c95",
              "mtp-Qwen4-35B-A3B-Q4_K_M.gguf", 2000},
             {"parameter/mmproj-Qwen4-35B-A3B-BF16.gguf", "vision",
              "ggml-org/Qwen4-35B-A3B-GGUF",
              "139730111990ae9f6dee8c4660d15a3b7a127c95",
              "mmproj-Qwen4-35B-A3B-BF16.gguf", 3000}},
            6300, 6000, true);
}

void TestNoOriginsPage(const fs::path& root) {
  // A card without origins: its files come from the page's repository at the
  // fetched commit, under their declared paths.
  const superroc::json::Value card =
      LoadCard(root / "granite-tiny" / "model.json");
  TreeFixture fx;
  fx.Page(100, 200);
  const std::string repo = "Kawlyn/granite-4.0-h-tiny-q4_k_m-loom@9a1b2c3d4e5f";
  fx.Add(repo, "parameter/granite-4.0-h-tiny-Q4_K_M.gguf", 1000);
  fetch::Plan plan;
  std::string err;
  Expect(fetch::PlanFromCard(card,
                             Spec("loom:Kawlyn/granite-4.0-h-tiny-q4_k_m-loom"),
                             "9a1b2c3d4e5f", fx.Inputs(), &plan,
                             &err) == fetch::PlanError::kNone,
         "no-origin card reads: " + err);
  CheckPlan(plan, "Kawlyn/granite-4.0-h-tiny-q4_k_m-loom", "9a1b2c3d4e5f",
            "chat",
            {{"parameter/granite-4.0-h-tiny-Q4_K_M.gguf", "model",
              "Kawlyn/granite-4.0-h-tiny-q4_k_m-loom", "9a1b2c3d4e5f",
              "parameter/granite-4.0-h-tiny-Q4_K_M.gguf", 1000}},
            1300, 1000, true);
  Expect(plan.files.front().sha256 == Sha('a'),
         "page-repository digest from the tree");
}

void TestSeveralTextTargets() {
  const superroc::json::Value card = superroc::json::parse(
      R"({"schema_version":1,)"
      R"("services":{"a":{"kind":"text"},"b":{"kind":"text"}},)"
      R"("variants":{"va":{"services":{"a":{"parameters":{"model":{"files":)"
      R"(["x/a.gguf"]}}}}},)"
      R"("vb":{"services":{"b":{"parameters":{"model":)"
      R"({"files":["y/b.gguf"]}}}}}},)"
      R"("presets":{"pa":{"service":"a","variant":"va"},)"
      R"("pb":{"service":"b","variant":"vb"}}})");
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add("owner/page@c0ffee", "x/a.gguf", 1000);
  fx.Add("owner/page@c0ffee", "y/b.gguf", 2000);
  fetch::Plan plan;
  std::string err;
  Expect(
      fetch::PlanFromCard(card, Spec("loom:owner/page"), "c0ffee", fx.Inputs(),
                          &plan, &err) == fetch::PlanError::kPresetNeeded,
      "several targets need a preset");
  Expect(err.find("--preset") != std::string::npos &&
             err.find("pa") != std::string::npos &&
             err.find("pb") != std::string::npos,
         "preset needed message names the presets: " + err);
}

void TestPresetRefusals() {
  struct Case {
    const char* body;
    const char* reason;
  };
  const Case cases[] = {
      {R"({"schema_version":1,"services":{"svc":{"kind":"image"}},)"
       R"("variants":{"v1":{"services":{"svc":{"parameters":{"model":)"
       R"({"files":["a.gguf"]}}}}}},)"
       R"("presets":{"p":{"service":"svc","variant":"v1"}}})",
       "text service"},
      {R"({"schema_version":1,"services":{"svc":{"kind":"text"}},)"
       R"("variants":{"v1":{"services":{"svc":{"parameters":{"model":)"
       R"({"files":["a.gguf"]}}}}}},)"
       R"("presets":{"p":{"service":"svc","variant":"nope"}}})",
       "unknown variant"},
      {R"({"schema_version":1,"services":{"svc":{"kind":"text"}},)"
       R"("variants":{"v1":{"partitions":[{"service":"svc"}],)"
       R"("services":{"svc":{"parameters":{"model":{"files":["a.gguf"]}}}}}},)"
       R"("presets":{"p":{"service":"svc","variant":"v1"}}})",
       "partitioned"},
      {R"({"schema_version":1,"services":{"svc":{"kind":"text"}},)"
       R"("variants":{"v1":{"services":{"svc":{"parameters":{"model":)"
       R"({"files":["a.gguf"]}}}}}},)"
       R"("presets":{"p":{"variant":"v1"}}})",
       "service and variant"},
  };
  for (const Case& one : cases) {
    TreeFixture fx;
    fx.Page(100, 200);
    fx.Add("owner/page@c0ffee", "a.gguf", 1000);
    fetch::Plan plan;
    std::string err;
    fetch::PageSpec spec = Spec("loom:owner/page");
    spec.preset = "p";
    spec.has_preset = true;
    const auto result =
        fetch::PlanFromCard(superroc::json::parse(one.body), spec, "c0ffee",
                            fx.Inputs(), &plan, &err);
    Expect(result != fetch::PlanError::kNone &&
               err.find(one.reason) != std::string::npos,
           std::string("refused (") + one.reason + "): " + err);
  }
}

void PlanRefuses(const std::string& card_text, const std::string& reason) {
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add("owner/page@c0ffee", "p/a.gguf", 1000);
  fx.Add("owner/page@c0ffee", "a.gguf", 1000);
  fx.Add("owner/page@c0ffee", "b.gguf", 2000);
  fx.Add("other/repo@c0ffee", "a.gguf", 1000);
  fetch::Plan plan;
  std::string err;
  const auto result = fetch::PlanFromCard(superroc::json::parse(card_text),
                                          Spec("loom:owner/page"), "c0ffee",
                                          fx.Inputs(), &plan, &err);
  Expect(result == fetch::PlanError::kInvalid &&
             err.find(reason) != std::string::npos,
         std::string("refused (") + reason + "): " + err);
}

void TestOriginForms() {
  PlanRefuses(InlineCard(R"({"model":{"files":[{"path":"p/a.gguf",)"
                         R"("origin":"checkpoint/a.gguf"}]}})",
                         R"(,"origins":{"checkpoint":{"kind":"hf",)"
                         R"("repository":"other/repo","revision":"c0ffee"}})"),
              "must be @KEY/FILE");
  PlanRefuses(InlineCard(R"({"model":{"files":[{"path":"p/a.gguf",)"
                         R"("origin":"@nosuch/a.gguf"}]}})",
                         R"(,"origins":{"checkpoint":{"kind":"hf",)"
                         R"("repository":"other/repo","revision":"c0ffee"}})"),
              "is not in the card");
  PlanRefuses(InlineCard(R"({"model":{"files":[{"path":"p/a.gguf",)"
                         R"("origin":"@checkpoint/a.gguf"}]}})",
                         R"(,"origins":{"checkpoint":{"kind":"ssh",)"
                         R"("repository":"other/repo","revision":"c0ffee"}})"),
              "not a huggingface origin");
  PlanRefuses(InlineCard(R"({"model":{"files":[{"path":"p/a.gguf",)"
                         R"("origin":"@checkpoint/a.gguf"}]}})",
                         R"(,"origins":{"checkpoint":{"kind":"hf",)"
                         R"("repository":"norepo","revision":"c0ffee"}})"),
              "OWNER/NAME");
  PlanRefuses(InlineCard(R"({"model":{"files":[{"path":"p/a.gguf",)"
                         R"("origin":"@checkpoint/a.gguf"}]}})",
                         R"(,"origins":{"checkpoint":{"kind":"hf",)"
                         R"("repository":"other/repo","revision":".."}})"),
              "usable revision");
  PlanRefuses(InlineCard(R"({"model":{"files":[{"path":"p/a.gguf",)"
                         R"("origin":"@checkpoint/../escape.gguf"}]}})",
                         R"(,"origins":{"checkpoint":{"kind":"hf",)"
                         R"("repository":"other/repo","revision":"c0ffee"}})"),
              "parent or current directory segment");
  // A file with @KEY and no file part keeps its declared package path.
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add("other/repo@c0ffee", "p/a.gguf", 1000);
  fetch::Plan plan;
  std::string err;
  Expect(fetch::PlanFromCard(
             superroc::json::parse(InlineCard(
                 R"({"model":{"files":[{"path":"p/a.gguf",)"
                 R"("origin":"@checkpoint"}]}})",
                 R"(,"origins":{"checkpoint":{"kind":"hf",)"
                 R"("repository":"other/repo","revision":"c0ffee"}})")),
             Spec("loom:owner/page"), "c0ffee", fx.Inputs(), &plan,
             &err) == fetch::PlanError::kNone,
         "origin without a file part reads: " + err);
  Expect(plan.files.size() == 1 &&
             plan.files.front().repository == "other/repo" &&
             plan.files.front().repo_path == "p/a.gguf",
         "origin without a file part keeps the declared path");
}

void TestPathRefusals() {
  PlanRefuses(InlineCard(R"({"model":{"files":["/etc/model.gguf"]}})"),
              "package-relative");
  PlanRefuses(InlineCard(R"({"model":{"files":["../model.gguf"]}})"),
              "package-relative");
  PlanRefuses(InlineCard(R"({"model":{"files":["p/../../model.gguf"]}})"),
              "package-relative");
  PlanRefuses(InlineCard(R"({"model":{"files":["p//model.gguf"]}})"),
              "empty path segment");
  PlanRefuses(InlineCard(R"({"model":{"files":["p\\model.gguf"]}})"),
              "invalid local parameter path");
  PlanRefuses(InlineCard(R"({"model":{"files":["p/mo:del.gguf"]}})"),
              "invalid local parameter path");
  // The card's own files are reserved: a weight may not overwrite them.
  PlanRefuses(InlineCard(R"({"model":{"files":["model.json"]}})"),
              "directly readable GGUF");
  PlanRefuses(InlineCard(R"({"model":{"files":["a.gguf","b.gguf"]},)"
                         R"("vision":{"files":["a.gguf"]}})"),
              "duplicate file path");

  std::string err;
  Expect(fetch::SafeRelativePath("parameter/model.gguf", &err),
         "plain relative path accepted");
  Expect(!fetch::SafeRelativePath("", &err), "empty path refused");
  Expect(!fetch::SafeRelativePath("./model.gguf", &err),
         "current directory segment refused");
  Expect(fetch::SafeRelativePath("-", &err), "a dash is a plain name");
  Expect(!fetch::SafeRelativePath(std::string(5000, 'a'), &err),
         "over-long path refused");
}

void TestNameRefusals() {
  Expect(fetch::ValidName("Qwen4-35B_A3B.loom"), "letters digits . _ -");
  Expect(!fetch::ValidName(""), "empty name refused");
  Expect(!fetch::ValidName("."), "dot refused");
  Expect(!fetch::ValidName(".."), "dot dot refused");
  Expect(!fetch::ValidName("a/b"), "slash refused in a name");
  Expect(!fetch::ValidName(std::string(256, 'a')), "over-long name refused");
  Expect(fetch::ValidRepository("loom-fun/Qwen4-GGUF"), "OWNER/NAME accepted");
  Expect(!fetch::ValidRepository("loom-fun"), "owner alone refused");
  Expect(!fetch::ValidRepository("a/b/c"), "two slashes refused");
  Expect(!fetch::ValidRepository("/b"), "empty owner refused");
  Expect(!fetch::ValidRepository("a/"), "empty name refused");
  Expect(fetch::ValidRevision("900d704785a9c33062361bf7d773655f99d30fe6"),
         "commit sha accepted");
  Expect(!fetch::ValidRevision(".."), "dot dot revision refused");
  Expect(!fetch::ValidRevision(std::string(129, 'a')),
         "over-long revision refused");
  Expect(!fetch::ValidRevision("br anch"), "blank revision refused");
}

void TestSpecForms() {
  std::string err;
  fetch::PageSpec spec;
  Expect(fetch::ParsePageSpec("loom:owner/page", true, &spec, &err) &&
             spec.owner == "owner" && spec.page == "page" && !spec.has_revision,
         "bare page spec");
  Expect(fetch::ParsePageSpec("loom:owner/page@abc123", true, &spec, &err) &&
             spec.revision == "abc123" && spec.has_revision,
         "page spec with revision");
  Expect(fetch::ParsePageSpec("loom:owner/page", false, &spec, &err),
         "a model spec allows no revision");
  Expect(!fetch::ParsePageSpec("loom:owner/page@abc123", false, &spec, &err),
         "a model spec refuses a revision");
  Expect(fetch::ParsePageSpec("loom:owner/page", true, &spec, &err),
         "reparse for the next checks");
  Expect(!fetch::ParsePageSpec("loom:owner/page#preset", true, &spec, &err),
         "#PRESET is not part of a page spec");
  Expect(!fetch::ParsePageSpec("loom:owner/page@a@b", true, &spec, &err),
         "two revisions refused");
  Expect(!fetch::ParsePageSpec("loom:owner", true, &spec, &err),
         "missing page refused");
  Expect(!fetch::ParsePageSpec("loom:a/b/c", true, &spec, &err),
         "extra slash refused");
  Expect(!fetch::ParsePageSpec("gguf:owner/page", true, &spec, &err),
         "wrong prefix refused");
  Expect(!fetch::ParsePageSpec("loom:ow ner/page", true, &spec, &err),
         "space in owner refused");

  Expect(fetch::ParseModelSpec("loom:owner/page#chat", &spec, &err) &&
             spec.preset == "chat" && spec.has_preset,
         "model spec with preset");
  Expect(
      fetch::ParseModelSpec("loom:owner/page", &spec, &err) && !spec.has_preset,
      "model spec without preset");
  Expect(!fetch::ParseModelSpec("loom:owner/page#", &spec, &err),
         "empty preset refused");
  Expect(!fetch::ParseModelSpec("loom:owner/page@rev", &spec, &err),
         "model spec takes no revision");
  Expect(fetch::ParseModelSpec("loom:owner/page", &spec, &err),
         "reparse for the command checks");
  Expect(spec.fetch_command() == "superroc fetch loom:owner/page",
         "fetch command: " + spec.fetch_command());
  fetch::PageSpec full;
  Expect(fetch::ParsePageSpec("loom:owner/page@abc123", true, &full, &err),
         "parse a full page spec");
  full.preset = "chat";
  full.has_preset = true;
  Expect(full.fetch_command() ==
             "superroc fetch loom:owner/page@abc123 --preset chat",
         "full fetch command: " + full.fetch_command());
}

void TestTreeMismatch() {
  {
    TreeFixture fx;
    fx.Page(100, 200);
    fx.Add("owner/page@1234567890abcdef", "parameter/other.gguf", 500);
    fetch::Plan plan;
    std::string err;
    Expect(fetch::PlanFromCard(
               superroc::json::parse(InlineCard(
                   R"({"model":{"files":["parameter/absent.gguf"]}})")),
               Spec("loom:owner/page"), "1234567890abcdef", fx.Inputs(), &plan,
               &err) == fetch::PlanError::kInvalid &&
               err.find("is not at owner/page@1234567890ab as "
                        "parameter/absent.gguf") != std::string::npos,
           "missing tree entry named: " + err);
  }
  {
    TreeFixture fx;
    fx.Page(100, 200);
    fetch::Plan plan;
    std::string err;
    Expect(
        fetch::PlanFromCard(
            superroc::json::parse(InlineCard(
                R"({"model":{"files":[{"path":"parameter/a.gguf",)"
                R"("origin":"@other/a.gguf"}]}})",
                R"(,"origins":{"other":{"kind":"hf",)"
                R"("repository":"other/repo","revision":"c0ffee"}})")),
            Spec("loom:owner/page"), "1234567890abcdef", fx.Inputs(), &plan,
            &err) == fetch::PlanError::kInvalid &&
            err.find("no file list for other/repo@c0ffee") != std::string::npos,
        "missing tree named: " + err);
  }
}

void TestKeptAndResumed() {
  fetch::LocalFileState local;
  local.full_exists = true;
  local.full_size = 900;
  local.full_sha256 = Sha('a');
  Expect(fetch::DecideExisting(local, 900, Sha('a')) ==
             fetch::ExistingDecision::kKeep,
         "right size and digest kept");
  Expect(
      fetch::DecideExisting(local, 900, {}) == fetch::ExistingDecision::kKeep,
      "right size and unknown digest kept");
  Expect(fetch::DecideExisting(local, 900, Sha('b')) ==
             fetch::ExistingDecision::kDownload,
         "digest mismatch downloads again");
  Expect(fetch::DecideExisting(local, 901, Sha('a')) ==
             fetch::ExistingDecision::kDownload,
         "size mismatch downloads again");
  local.full_exists = false;
  local.part_exists = true;
  local.part_size = 400;
  Expect(fetch::DecideExisting(local, 900, Sha('a')) ==
             fetch::ExistingDecision::kResume,
         "shorter part resumes");
  local.part_size = 0;
  Expect(fetch::DecideExisting(local, 900, Sha('a')) ==
             fetch::ExistingDecision::kDownload,
         "an empty part starts over");
  local.part_size = 900;
  Expect(fetch::DecideExisting(local, 900, Sha('a')) ==
             fetch::ExistingDecision::kDownload,
         "a full part restarts, never resumes past the end");
  local.part_size = 950;
  Expect(fetch::DecideExisting(local, 900, Sha('a')) ==
             fetch::ExistingDecision::kDownload,
         "a too-long part restarts");
}

void TestAnswer() {
  Expect(fetch::AcceptedAnswer("y"), "y accepts");
  Expect(fetch::AcceptedAnswer(" YES \n"), "yes in any case accepts");
  Expect(!fetch::AcceptedAnswer("n"), "n declines");
  Expect(!fetch::AcceptedAnswer(""), "empty answer declines");
  Expect(!fetch::AcceptedAnswer("yep"), "another word declines");
  Expect(!fetch::AcceptedAnswer("\t\n"), "blank answer declines");
}

void TestFetchedPreset() {
  const fs::path dir =
      fs::temp_directory_path() /
      ("superroc-loom-fetch-" + std::to_string(static_cast<long>(getpid())));
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream(dir / "superroc-fetch.json")
      << R"({"page":"owner/page","commit":"abc","preset":"chat-r9700",)"
         R"("files":[]})";
  Expect(fetch::ReadFetchedPreset(dir) == "chat-r9700",
         "the recorded preset is read");
  std::ofstream(dir / "superroc-fetch.json") << R"({"page":"owner/page"})";
  Expect(fetch::ReadFetchedPreset(dir).empty(), "no preset recorded");
  std::ofstream(dir / "superroc-fetch.json") << "{not json";
  Expect(fetch::ReadFetchedPreset(dir).empty(), "malformed record ignored");
  Expect(fetch::ReadFetchedPreset(dir / "absent").empty(),
         "missing folder ignored");
  fs::remove_all(dir, ec);
}

void TestModelDir() {
  const fs::path root = fs::temp_directory_path() / "superroc-loom-models";
  setenv("SUPERROC_MODEL_DIR", root.c_str(), 1);
  const auto spec = Spec("loom:owner/page");
  Expect(fetch::ModelsRoot() == root, "SUPERROC_MODEL_DIR selects the root");
  Expect(fetch::PageDir(spec) == root / "loom" / "owner--page",
         "page folder: " + fetch::PageDir(spec).string());
  unsetenv("SUPERROC_MODEL_DIR");
}

void TestOnlyWeightsDeclared() {
  // A program, a tokenizer or a companion with two files stays out of the
  // download: only the text model, one-file drafters and one-file pictures.
  const superroc::json::Value card = superroc::json::parse(
      R"({"schema_version":1,"services":{"svc":{"kind":"text"}},)"
      R"("variants":{"v1":{"services":{"svc":{"parameters":{)"
      R"("model":{"files":["p/model.gguf"]},)"
      R"("draft":{"files":["p/drafter.gguf"]},)"
      R"("vision":{"files":["p/tower.gguf","p/tower2.gguf"]},)"
      R"("program":{"files":["p/program.loom"]},)"
      R"("tokenizer":{"files":["p/tokenizer.json"]}}}}}},)"
      R"("presets":{"p":{"service":"svc","variant":"v1"}}})");
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add("owner/page@c0ffee", "p/model.gguf", 1000);
  fx.Add("owner/page@c0ffee", "p/drafter.gguf", 2000);
  fetch::Plan plan;
  std::string err;
  Expect(
      fetch::PlanFromCard(card, Spec("loom:owner/page"), "c0ffee", fx.Inputs(),
                          &plan, &err) == fetch::PlanError::kNone,
      "weights-only card reads: " + err);
  Expect(plan.files.size() == 2, "only the model and the one-file drafter");
  for (const auto& file : plan.files)
    Expect(file.package_path == "p/model.gguf" ||
               file.package_path == "p/drafter.gguf",
           "nothing else downloaded: " + file.package_path);
}

void TestPathControls() {
  // NUL, carriage return and newline never form a package path; one part
  // longer than a file name is refused before anything is written.
  std::string err;
  Expect(!fetch::SafeRelativePath(std::string("a\0b", 3), &err), "NUL refused");
  Expect(err.find("forbidden character") != std::string::npos,
         "NUL reason named");
  Expect(!fetch::SafeRelativePath("a\nb", &err), "newline refused");
  Expect(!fetch::SafeRelativePath("a\rb", &err), "carriage return refused");
  Expect(!fetch::SafeRelativePath("a:b", &err), "colon refused");
  Expect(!fetch::SafeRelativePath(std::string(256, 'q'), &err),
         "over-long name refused");
  Expect(err.find("too long") != std::string::npos, "over-long reason named");
  Expect(fetch::SafeRelativePath("parameter/model.gguf", &err),
         "plain path still accepted");
}

void TestCaseDuplicate() {
  // "A.gguf" and "a.gguf" collide on some disks, so the plan refuses them
  // even though the names differ as bytes.
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add("owner/page@c0ffee", "A.gguf", 100);
  fx.Add("owner/page@c0ffee", "a.gguf", 100);
  fetch::Plan plan;
  std::string err;
  Expect(fetch::PlanFromCard(superroc::json::parse(InlineCard(
                                 R"({"model":{"files":["A.gguf","a.gguf"]}})")),
                             Spec("loom:owner/page"), "c0ffee", fx.Inputs(),
                             &plan, &err) == fetch::PlanError::kInvalid &&
             err.find("differs only by case") != std::string::npos,
         "case-only duplicate refused: " + err);
}

void TestParseFileSize() {
  // Sizes arrive as plain numbers: whole, small enough, and not below zero.
  std::uint64_t size = 0;
  Expect(fetch::ParseFileSize(100.0, &size) && size == 100, "100 bytes");
  Expect(fetch::ParseFileSize(0.0, &size) && size == 0, "empty file");
  Expect(!fetch::ParseFileSize(-5.0, &size), "negative refused");
  Expect(!fetch::ParseFileSize(10.5, &size), "fraction refused");
  Expect(!fetch::ParseFileSize(2e19, &size), "over-large refused");
  Expect(!fetch::ParseFileSize(18446744073709551616.0, &size), "2^64 refused");
  Expect(!fetch::ParseFileSize(0.0, nullptr), "no output refused");
}

void TestEscapeForTerminal() {
  // Control bytes and other non-printables come out as \xNN, so no escape
  // order from a stranger's file reaches the screen.
  std::string raw = "a";
  raw.push_back(0x1b);
  raw += "[2J";
  raw.push_back('\n');
  raw.push_back('b');
  raw.push_back('\0');
  raw += "c";
  raw.push_back(0x7f);
  raw.push_back(static_cast<char>(0xc3));
  raw.push_back(static_cast<char>(0xa9));
  Expect(superroc::core::loom_gguf::EscapeForTerminal(raw) ==
             "a\\x1b[2J\\x0ab\\x00c\\x7f\\xc3\\xa9",
         "escapes printed");
  Expect(superroc::core::loom_gguf::EscapeForTerminal("plain-1.2_z") ==
             "plain-1.2_z",
         "printables pass through");
}

void TestNamedPresetAmongMany() {
  // Two thousand text targets, one chosen by name: only the chosen file is
  // planned, without walking every other preset first.
  std::string card =
      R"({"schema_version":1,"services":{"s":{"kind":"text"}},"variants":{)";
  for (int i = 0; i < 2000; ++i) {
    card += "\"v" + std::to_string(i) +
            "\":{\"services\":{\"s\":{\"parameters\":{\"model\":"
            "{\"files\":[\"f" +
            std::to_string(i) + ".gguf\"]}}}}},";
  }
  card += R"("vz":{"services":{"s":{"parameters":{"model":)";
  card += R"({"files":["z.gguf"]}}}}})";
  card += R"(},"presets":{)";
  for (int i = 0; i < 2000; ++i) {
    card += "\"p" + std::to_string(i) +
            "\":{\"service\":\"s\",\"variant\":\"v" + std::to_string(i) +
            "\"},";
  }
  card += R"("pz":{"service":"s","variant":"vz"}}})";
  TreeFixture fx;
  fx.Page(100, 200);
  fx.Add("owner/page@c0ffee", "z.gguf", 700);
  fetch::PageSpec spec = Spec("loom:owner/page");
  spec.preset = "pz";
  spec.has_preset = true;
  fetch::Plan plan;
  std::string err;
  Expect(
      fetch::PlanFromCard(superroc::json::parse(card), spec, "c0ffee",
                          fx.Inputs(), &plan, &err) == fetch::PlanError::kNone,
      "named preset among many reads: " + err);
  Expect(plan.preset == "pz" && plan.files.size() == 1 &&
             plan.files.front().package_path == "z.gguf",
         "only the chosen file is planned");
}

void TestNoResumeWithoutDigest() {
  // A part file with no digest on record starts over: a resumed range the
  // server answers could not be checked by size alone.
  fetch::LocalFileState local;
  local.part_exists = true;
  local.part_size = 400;
  Expect(fetch::DecideExisting(local, 900, Sha('a')) ==
             fetch::ExistingDecision::kResume,
         "shorter part with a digest resumes");
  Expect(fetch::DecideExisting(local, 900, {}) ==
             fetch::ExistingDecision::kDownload,
         "shorter part without a digest starts over");
  local.full_exists = true;
  local.full_size = 900;
  Expect(
      fetch::DecideExisting(local, 900, {}) == fetch::ExistingDecision::kKeep,
      "right size without a digest is kept");
}

void TestPackageLock() {
  // One writer per folder: a second lock does not open while the first is
  // held, and opens again once it is released.
  const fs::path dir =
      fs::temp_directory_path() /
      ("superroc-loom-lock-" + std::to_string(static_cast<long>(getpid())));
  std::error_code ec;
  fs::create_directories(dir, ec);
  fetch::PackageLock first;
  fetch::PackageLock second;
  std::string err;
  Expect(fetch::AcquirePackageLock(dir, &first, &err),
         "first lock opens: " + err);
  Expect(!fetch::AcquirePackageLock(dir, &second, &err), "second lock refused");
  Expect(err.find("already writing") != std::string::npos,
         "refusal says why: " + err);
  fetch::ReleasePackageLock(&first);
  Expect(first.fd == -1, "release clears the lock");
  Expect(fetch::AcquirePackageLock(dir, &second, &err),
         "lock opens after release: " + err);
  fetch::ReleasePackageLock(&second);
  Expect(!fetch::AcquirePackageLock(dir, nullptr, &err), "no lock refused");
  fs::remove_all(dir, ec);
}

void TestFetchedSizes() {
  // A fetched folder keeps what each file weighed; a file changed
  // afterwards stops the open with a plain message instead of loading.
  const fs::path dir =
      fs::temp_directory_path() /
      ("superroc-loom-sizes-" + std::to_string(static_cast<long>(getpid())));
  std::error_code ec;
  fs::create_directories(dir, ec);
  std::ofstream(dir / "model.json")
      << InlineCard(R"({"model":{"files":["m.gguf"]}})");
  {
    std::ofstream weight(dir / "m.gguf", std::ios::binary);
    weight << "0123456789";
  }
  std::ofstream(dir / "superroc-fetch.json")
      << R"({"page":"o/p","commit":"c","preset":"p",)"
         R"("files":[{"path":"m.gguf","role":"model",)"
         R"("repository":"o/p","revision":"c","repo_path":"m.gguf",)"
         R"("size":10,"sha256":""}]})";
  const std::string spec = "loom-gguf:" + dir.string();
  bool read = false;
  try {
    (void)superroc::core::loom_gguf::ResolvePackage(spec);
    read = true;
  } catch (const std::exception& e) {
    Expect(std::string(e.what()).find("changed") == std::string::npos,
           std::string("matching sizes read: ") + e.what());
  }
  Expect(read, "matching sizes read");
  {
    std::ofstream weight(dir / "m.gguf", std::ios::binary | std::ios::app);
    weight << "X";
  }
  bool refused = false;
  try {
    (void)superroc::core::loom_gguf::ResolvePackage(spec);
  } catch (const std::exception& e) {
    refused = std::string(e.what()).find("changed after the fetch") !=
              std::string::npos;
  }
  Expect(refused, "changed size refused with a plain message");
  fs::remove(dir / "superroc-fetch.json", ec);
  read = false;
  try {
    (void)superroc::core::loom_gguf::ResolvePackage(spec);
    read = true;
  } catch (const std::exception&) {
  }
  Expect(read, "no record still reads");
  fs::remove_all(dir, ec);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: loom_fetch_test <tests/data/loom>\n";
    return 2;
  }
  const fs::path root = argv[1];
  TestQwen4Page(root);
  TestZioufPage(root);
  TestInklingPage(root);
  TestQwen38Page(root);
  TestSidecarPage(root);
  TestNoOriginsPage(root);
  TestSeveralTextTargets();
  TestPresetRefusals();
  TestOriginForms();
  TestPathRefusals();
  TestNameRefusals();
  TestSpecForms();
  TestTreeMismatch();
  TestKeptAndResumed();
  TestAnswer();
  TestFetchedPreset();
  TestModelDir();
  TestOnlyWeightsDeclared();
  TestPathControls();
  TestCaseDuplicate();
  TestParseFileSize();
  TestEscapeForTerminal();
  TestNamedPresetAmongMany();
  TestNoResumeWithoutDigest();
  TestPackageLock();
  TestFetchedSizes();
  if (g_failures == 0) {
    std::cout << "All loom fetch tests passed (" << g_checks << " checks)\n";
    return 0;
  }
  std::cerr << g_failures << " of " << g_checks << " checks failed\n";
  return 1;
}
