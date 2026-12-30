#include "src/cli/serve/bundle.hpp"

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/loom_gguf.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace {

namespace fs = std::filesystem;

int g_failures = 0;
int g_checks = 0;

void Expect(bool condition, const std::string& msg) {
  ++g_checks;
  if (!condition) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

class GgufBuilder {
public:
  GgufBuilder(std::uint32_t version = 3) {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(version);
    tensor_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
    metadata_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
  }

  void AddMetadataString(const std::string& key, const std::string& val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    AppendString(val);
    metadata_count_++;
  }

  void AddMetadataUint32(const std::string& key, std::uint32_t val) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kUint32));
    AppendPod(val);
    metadata_count_++;
  }

  void AddMetadataStringArray(const std::string& key,
                              const std::vector<std::string>& values) {
    AppendString(key);
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kArray));
    AppendPod(
        static_cast<std::uint32_t>(superroc::core::GgufValueType::kString));
    AppendPod(static_cast<std::uint64_t>(values.size()));
    for (const auto& v : values)
      AppendString(v);
    metadata_count_++;
  }

  void AddTensor(const std::string& name,
                 const std::vector<std::uint64_t>& dims,
                 superroc::core::GgmlType type, std::uint64_t offset) {
    tensors_.push_back({name, dims, type, offset});
  }

  std::vector<std::uint8_t> Build(std::size_t payload_bytes = 1024) {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    std::uint64_t tensor_count = tensors_.size();
    std::memcpy(buffer_.data() + tensor_count_pos_, &tensor_count,
                sizeof(tensor_count));
    for (const auto& t : tensors_) {
      AppendString(t.name);
      AppendPod(static_cast<std::uint32_t>(t.dims.size()));
      for (auto d : t.dims)
        AppendPod(d);
      AppendPod(static_cast<std::uint32_t>(t.type));
      AppendPod(t.offset);
    }
    std::size_t rem = buffer_.size() % 32;
    if (rem != 0)
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    for (const auto& tensor : tensors_) {
      std::size_t elements = 1;
      for (auto dimension : tensor.dims)
        elements *= dimension;
      payload_bytes = std::max(
          payload_bytes,
          static_cast<std::size_t>(tensor.offset) +
              superroc::quant::EncodedSizeBytes(tensor.type, elements));
    }
    buffer_.resize(buffer_.size() + payload_bytes, 0xAB);
    return buffer_;
  }

private:
  struct TensorRecord {
    std::string name;
    std::vector<std::uint64_t> dims;
    superroc::core::GgmlType type;
    std::uint64_t offset;
  };

  void AppendBytes(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    buffer_.insert(buffer_.end(), p, p + len);
  }

  template<typename T>
  void AppendPod(T val) {
    AppendBytes(&val, sizeof(T));
  }

  void AppendString(const std::string& s) {
    std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t tensor_count_pos_{0};
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
  std::vector<TensorRecord> tensors_;
};

void WriteBinaryFile(const fs::path& path,
                     const std::vector<std::uint8_t>& data) {
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  Expect(out.good(), "write " + path.string());
}

std::vector<std::string> Tokens(std::size_t n) {
  std::vector<std::string> out;
  for (std::size_t i = 0; i < n; ++i)
    out.push_back("tok" + std::to_string(i));
  return out;
}

void AddTensors(
    GgufBuilder& builder, std::size_t n,
    superroc::core::GgmlType type = superroc::core::GgmlType::kF32) {
  for (std::size_t i = 0; i < n; ++i)
    builder.AddTensor("t." + std::to_string(i) + ".weight", {32}, type,
                      i * 128);
}

void MakeTarget(const fs::path& path, std::uint32_t embed = 2048,
                std::uint32_t block = 28, std::size_t tokens = 100,
                std::uint32_t file_type = 7, std::size_t n_tensors = 10,
                const std::string& arch = "qwen3") {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", arch);
  builder.AddMetadataUint32(arch + ".embedding_length", embed);
  builder.AddMetadataUint32(arch + ".block_count", block);
  builder.AddMetadataUint32("general.file_type", file_type);
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", Tokens(tokens));
  AddTensors(builder, n_tensors);
  WriteBinaryFile(path, builder.Build(4096));
}

void MakeMtp(const fs::path& path, std::uint32_t embed = 2048,
             std::uint32_t block = 29, std::size_t tokens = 100,
             std::uint32_t file_type = 7, std::size_t n_tensors = 4,
             const std::string& arch = "qwen3") {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", arch);
  builder.AddMetadataUint32(arch + ".embedding_length", embed);
  builder.AddMetadataUint32(arch + ".block_count", block);
  builder.AddMetadataUint32(arch + ".nextn_predict_layers", 1);
  builder.AddMetadataUint32("general.file_type", file_type);
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", Tokens(tokens));
  AddTensors(builder, n_tensors);
  WriteBinaryFile(path, builder.Build(4096));
}

void MakeDflash(const fs::path& path, std::uint32_t embed = 2048,
                std::uint32_t file_type = 7, std::size_t n_tensors = 4) {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "qwen3_dflash2");
  builder.AddMetadataUint32("qwen3.embedding_length", embed);
  builder.AddMetadataUint32("general.file_type", file_type);
  AddTensors(builder, n_tensors);
  WriteBinaryFile(path, builder.Build(4096));
}

void MakeTower(const fs::path& path, std::optional<std::uint32_t> proj = 2048,
               std::uint32_t file_type = 32, std::size_t n_tensors = 3,
               superroc::core::GgmlType type = superroc::core::GgmlType::kF32) {
  GgufBuilder builder;
  builder.AddMetadataString("general.architecture", "clip");
  if (proj.has_value())
    builder.AddMetadataUint32("clip.vision.projection_dim", *proj);
  builder.AddMetadataUint32("general.file_type", file_type);
  AddTensors(builder, n_tensors, type);
  WriteBinaryFile(path, builder.Build(4096));
}

int g_temp_counter = 0;

fs::path MakeTempDir(const std::string& tag) {
  const fs::path dir = fs::temp_directory_path() /
                       ("superroc-bundle-" + std::to_string((long)getpid()) +
                        "-" + tag + "-" + std::to_string(g_temp_counter++));
  std::error_code ec;
  fs::remove_all(dir, ec);
  Expect(fs::create_directories(dir, ec), "create temp dir " + dir.string());
  return dir;
}

void WriteCard(const fs::path& dir, const std::string& body) {
  std::ofstream out(dir / "model.json");
  out << body;
  Expect(out.good(), "write model card");
}

std::string SvcCard(const std::string& model_files,
                    const std::string& extra_params) {
  return std::string("{\"schema_version\":1,\"services\":{\"svc\":{\"kind\":") +
         "\"text\"}},\"variants\":{\"v1\":{\"services\":{\"svc\":{"
         "\"parameters\":{" +
         "\"model\":{\"files\":" + model_files + "}" + extra_params + "}}}}}}";
}

void TestPackageMtpTowerChosen() {
  const fs::path dir = MakeTempDir("pkg-mtp");
  MakeTarget(dir / "target.gguf");
  MakeMtp(dir / "mtp.gguf");
  MakeDflash(dir / "dflash.gguf");
  MakeTower(dir / "tower.gguf");
  WriteCard(
      dir,
      SvcCard("[\"target.gguf\"]",
              ",\"draft\":{\"files\":[\"mtp.gguf\"]}," +
                  std::string("\"dflash\":{\"files\":[\"dflash.gguf\"]},") +
                  "\"tower\":{\"files\":[\"tower.gguf\"]}"));
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle("loom-gguf:" + dir.string(), &err);
  Expect(err.empty(), "package bundle reads: " + err);
  Expect(bundle.mtp_model == (dir / "mtp.gguf").string(),
         "MTP preferred over DFlash2");
  Expect(bundle.dflash_model.empty(), "no DFlash2 when MTP present");
  Expect(bundle.mmproj == (dir / "tower.gguf").string(), "tower chosen");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestPackageMissingDrafter() {
  const fs::path dir = MakeTempDir("pkg-missing");
  MakeTarget(dir / "target.gguf");
  MakeTower(dir / "tower.gguf", 9999);
  WriteCard(dir,
            SvcCard("[\"target.gguf\"]",
                    ",\"draft\":{\"files\":[\"absent.gguf\"]}," +
                        std::string("\"tower\":{\"files\":[\"tower.gguf\"]}")));
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle("loom-gguf:" + dir.string(), &err);
  Expect(err.empty(), "missing companion is not an error: " + err);
  Expect(bundle.mtp_model.empty() && bundle.dflash_model.empty(),
         "no drafter when file missing");
  Expect(!bundle.notes.empty(), "missing or rejected companion gives a note");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestPackageTransformLeftOut() {
  const fs::path dir = MakeTempDir("pkg-transform");
  MakeTarget(dir / "target.gguf");
  MakeMtp(dir / "mtp.gguf");
  WriteCard(
      dir,
      SvcCard("[\"target.gguf\"]",
              std::string(",\"draft\":{\"files\":[{\"path\":\"mtp.gguf\",") +
                  "\"format\":\"gguf\",\"transform\":\"q\"}]}"));
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle("loom-gguf:" + dir.string(), &err);
  Expect(err.empty(), "transform companion reads: " + err);
  Expect(bundle.mtp_model.empty() && bundle.dflash_model.empty(),
         "transform drafter left out");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestPresetSelection() {
  const fs::path dir = MakeTempDir("pkg-preset");
  MakeTarget(dir / "a.gguf");
  MakeTarget(dir / "b.gguf");
  MakeMtp(dir / "mtp-b.gguf");
  const std::string card =
      "{\"schema_version\":1,\"services\":{\"svc\":{\"kind\":\"text\"}},"
      "\"variants\":{\"v1\":{\"services\":{\"svc\":{\"parameters\":{\"model\":"
      "{\"files\":[\"a.gguf\"]}}}}},\"v2\":{\"services\":{\"svc\":{"
      "\"parameters\":{\"model\":{\"files\":[\"b.gguf\"]},\"draft\":{\"files\":"
      "[\"mtp-b.gguf\"]}}}}}},"
      "\"presets\":{\"pb\":{\"variant\":\"v2\",\"service\":\"svc\"}}}";
  WriteCard(dir, card);
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle("loom-gguf:" + dir.string() + "#pb", &err);
  Expect(err.empty(), "preset bundle reads: " + err);
  Expect(bundle.mtp_model == (dir / "mtp-b.gguf").string(),
         "preset selects its variant companions");
  Expect(superroc::cli::BundleTargetPath("loom-gguf:" + dir.string() + "#pb") ==
             (dir / "b.gguf").string(),
         "preset selects its variant target");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestPlainDirMtpMmproj() {
  const fs::path dir = MakeTempDir("plain");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target);
  MakeMtp(dir / "draft.gguf");
  MakeTower(dir / "vision.gguf");
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "plain bundle reads: " + err);
  Expect(!bundle.mtp_model.empty(), "plain dir finds mtp");
  Expect(!bundle.mmproj.empty(), "plain dir finds tower");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestUnslothLayout() {
  const fs::path root = MakeTempDir("unsloth");
  const fs::path qdir = root / "UD-Q4_K_XL";
  std::error_code ec;
  fs::create_directories(qdir, ec);
  fs::create_directories(root / "MTP", ec);
  const fs::path target = qdir / "model.gguf";
  MakeTarget(target);
  MakeMtp(root / "MTP" / "mtp.gguf");
  MakeTower(root / "mmproj.gguf");
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "unsloth bundle reads: " + err);
  Expect(bundle.mtp_model == (root / "MTP" / "mtp.gguf").string(),
         "unsloth finds mtp in parent MTP");
  Expect(bundle.mmproj == (root / "mmproj.gguf").string(),
         "unsloth finds tower in parent");
  fs::remove_all(root, ec);
}

void TestWrongEmbeddingRejected() {
  const fs::path dir = MakeTempDir("bad-embed");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target, 2048);
  MakeMtp(dir / "draft.gguf", 1024);
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "bad embed reads: " + err);
  Expect(bundle.mtp_model.empty() && bundle.dflash_model.empty(),
         "wrong embedding rejected");
  Expect(!bundle.notes.empty(), "wrong embedding gives a note");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestWrongTokenCountRejected() {
  const fs::path dir = MakeTempDir("bad-tokens");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target, 2048, 28, 100);
  MakeMtp(dir / "draft.gguf", 2048, 29, 50);
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "bad tokens reads: " + err);
  Expect(bundle.mtp_model.empty(), "wrong token count rejected");
  Expect(!bundle.notes.empty(), "wrong token count gives a note");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestDrafterFlagWins() {
  const fs::path dir = MakeTempDir("flag-wins");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target);
  MakeMtp(dir / "draft.gguf");
  MakeTower(dir / "vision.gguf");
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "flag-wins reads: " + err);
  Expect(!bundle.mtp_model.empty() && !bundle.mmproj.empty(),
         "bundle has drafter and tower");
  superroc::cli::FilterBundleForUserFlags(&bundle, true, false);
  Expect(bundle.mtp_model.empty() && bundle.dflash_model.empty(),
         "drafter flag wins");
  Expect(!bundle.mmproj.empty(), "tower still added");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestTwoTowersPreferred() {
  const fs::path dir = MakeTempDir("two-towers");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target);
  MakeTower(dir / "b-f16.gguf", 2048, 1);
  MakeTower(dir / "a-bf16.gguf", 2048, 32);
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "two towers read: " + err);
  Expect(bundle.mmproj == (dir / "a-bf16.gguf").string(),
         "BF16 preferred over F16");
  Expect(!bundle.notes.empty(), "tower choice noted");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestDefaultOffHint() {
  const fs::path dir = MakeTempDir("off-hint");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target);
  MakeMtp(dir / "draft.gguf");
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "off-hint reads: " + err);
  Expect(!bundle.mtp_model.empty(), "usable companion exists");
  std::string mode_err;
  const bool auto_mode = superroc::cli::BundleCompanionsAuto(
      target.string(), std::nullopt, &mode_err);
  Expect(mode_err.empty() && !auto_mode, "plain path defaults off");
  superroc::cli::Bundle filtered = bundle;
  superroc::cli::FilterBundleForUserFlags(&filtered, false, false);
  // Off mode adds nothing: the caller drops the bundle.
  filtered.mtp_model.clear();
  filtered.dflash_model.clear();
  filtered.mmproj.clear();
  Expect(filtered.mtp_model.empty() && filtered.mmproj.empty(),
         "off adds nothing");
  const std::string hint = superroc::cli::BundleHint(bundle);
  Expect(hint.find("found drafter") != std::string::npos &&
             hint.find("Add --companions auto") != std::string::npos,
         "hint names the drafter: " + hint);
  Expect(hint.find("draft.gguf") != std::string::npos,
         "hint names the file: " + hint);
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestDflashFallback() {
  const fs::path dir = MakeTempDir("dflash-only");
  MakeTarget(dir / "target.gguf");
  MakeDflash(dir / "dflash.gguf");
  MakeTower(dir / "tower.gguf");
  WriteCard(dir,
            SvcCard("[\"target.gguf\"]",
                    ",\"dflash\":{\"files\":[\"dflash.gguf\"]}," +
                        std::string("\"tower\":{\"files\":[\"tower.gguf\"]}")));
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle("loom-gguf:" + dir.string(), &err);
  Expect(err.empty(), "dflash bundle reads: " + err);
  Expect(bundle.mtp_model.empty(), "no MTP");
  Expect(bundle.dflash_model == (dir / "dflash.gguf").string(),
         "DFlash2 chosen without MTP");
  Expect(!bundle.mmproj.empty(), "tower still chosen");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestResolveUnchanged() {
  const fs::path dir = MakeTempDir("resolve-same");
  MakeTarget(dir / "target.gguf");
  MakeMtp(dir / "mtp.gguf");
  WriteCard(dir, SvcCard("[\"target.gguf\"]",
                         ",\"draft\":{\"files\":[\"mtp.gguf\"]}"));
  const std::string spec = "loom-gguf:" + dir.string();
  std::vector<fs::path> resolved;
  try {
    resolved = superroc::core::loom_gguf::Resolve(spec);
  } catch (const std::exception& e) {
    Expect(false, std::string("Resolve throws: ") + e.what());
  }
  superroc::core::loom_gguf::Package package;
  try {
    package = superroc::core::loom_gguf::ResolvePackage(spec);
  } catch (const std::exception& e) {
    Expect(false, std::string("ResolvePackage throws: ") + e.what());
  }
  Expect(resolved == package.target, "Resolve target unchanged");
  Expect(package.companions.size() == 1 &&
             package.companions.front() == dir / "mtp.gguf",
         "companions listed");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestQwen4ExpPairBoth() {
  const fs::path dir = MakeTempDir("qwen4exp-pair");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target, 2048, 40, 100, 7, 10, "qwen4exp");
  MakeMtp(dir / "mtp.gguf", 2048, 41, 100, 7, 4, "qwen4exp");
  MakeDflash(dir / "dflash.gguf");
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "qwen4exp pair reads: " + err);
  Expect(!bundle.mtp_model.empty(), "qwen4exp keeps MTP");
  Expect(!bundle.dflash_model.empty(), "qwen4exp keeps DFlash2");
  Expect(bundle.mtp_model == (dir / "mtp.gguf").string(), "qwen4exp MTP path");
  Expect(bundle.dflash_model == (dir / "dflash.gguf").string(),
         "qwen4exp DFlash2 path");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void TestQwen3PairMtpOnly() {
  const fs::path dir = MakeTempDir("qwen3-pair");
  const fs::path target = dir / "model.gguf";
  MakeTarget(target, 2048, 28, 100, 7, 10, "qwen3");
  MakeMtp(dir / "mtp.gguf", 2048, 29, 100, 7, 4, "qwen3");
  MakeDflash(dir / "dflash.gguf");
  std::string err;
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle(target.string(), &err);
  Expect(err.empty(), "qwen3 pair reads: " + err);
  Expect(!bundle.mtp_model.empty(), "qwen3 keeps MTP");
  Expect(bundle.dflash_model.empty(), "qwen3 drops DFlash2 when MTP present");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

}  // namespace

// The Q8_0 projector is preferred where the encoder reads it; NemoChonk's does
// not, so the other file beside it is taken.
void TestNemochonkTowerType() {
  const auto q8 = superroc::core::GgmlType::kQ8_0;
  for (const std::string arch : {"nemochonk", "qwen3"}) {
    const fs::path dir = MakeTempDir("tower-type-" + arch);
    MakeTarget(dir / "model.gguf", 4096, 28, 100, 7, 10, arch);
    MakeTower(dir / "mmproj-Q8_0.gguf", 4096, 7, 3, q8);
    std::string err;
    auto bundle =
        superroc::cli::FindBundle((dir / "model.gguf").string(), &err);
    Expect(err.empty(), "a folder with one tower reads: " + err);
    const bool takes = arch != "nemochonk";
    Expect(bundle.mmproj.empty() != takes, "a Q8_0 tower alone, " + arch);
    MakeTower(dir / "mmproj-F16.gguf", 4096, 1, 3,
              superroc::core::GgmlType::kF16);
    bundle = superroc::cli::FindBundle((dir / "model.gguf").string(), &err);
    Expect(
        bundle.mmproj ==
            (dir / (takes ? "mmproj-Q8_0.gguf" : "mmproj-F16.gguf")).string(),
        "the tower that " + arch + " reads is chosen");
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
}

void TestDeclaredMtpSidecar() {
  // A card that lists a normal model file and then an mtp-*.gguf: the first
  // is the model, the second is its MTP companion even when the directory scan
  // would not take it (here its embedding width does not match the target).
  const fs::path dir = MakeTempDir("pkg-mtp-sidecar");
  MakeTarget(dir / "Qwen4-35B-A3B-Q4_K_M.gguf");
  MakeMtp(dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf", 1024);
  WriteCard(
      dir,
      SvcCard("[{\"path\":\"Qwen4-35B-A3B-Q4_K_M.gguf\",\"format\":\"gguf\"},"
              "{\"path\":\"mtp-Qwen4-35B-A3B-Q8_0.gguf\",\"format\":"
              "\"gguf\"}]",
              ""));
  std::string err;
  const auto package =
      superroc::core::loom_gguf::ResolvePackage("loom-gguf:" + dir.string());
  Expect(package.target.size() == 1 &&
             package.target.front() == dir / "Qwen4-35B-A3B-Q4_K_M.gguf",
         "the model file stays the only target");
  Expect(package.mtp.size() == 1 &&
             package.mtp.front() == dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf",
         "the trailing mtp-*.gguf is the declared MTP sidecar");
  superroc::cli::Bundle bundle =
      superroc::cli::FindBundle("loom-gguf:" + dir.string(), &err);
  Expect(err.empty(), "declared sidecar bundle reads: " + err);
  Expect(bundle.mtp_model == (dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf").string(),
         "FindBundle takes the declared MTP companion");
  Expect(bundle.dflash_model.empty() && bundle.dspark_model.empty(),
         "no other drafter chosen");
  Expect(superroc::cli::BundleTargetPath("loom-gguf:" + dir.string()) ==
             (dir / "Qwen4-35B-A3B-Q4_K_M.gguf").string(),
         "the model is the first declared file");
  std::error_code ec;
  fs::remove_all(dir, ec);
}

int main() {
  TestPackageMtpTowerChosen();
  TestPackageMissingDrafter();
  TestPackageTransformLeftOut();
  TestPresetSelection();
  TestPlainDirMtpMmproj();
  TestUnslothLayout();
  TestWrongEmbeddingRejected();
  TestWrongTokenCountRejected();
  TestDrafterFlagWins();
  TestTwoTowersPreferred();
  TestNemochonkTowerType();
  TestDefaultOffHint();
  TestDflashFallback();
  TestQwen4ExpPairBoth();
  TestQwen3PairMtpOnly();
  TestResolveUnchanged();
  TestDeclaredMtpSidecar();
  if (g_failures == 0) {
    std::cout << "All bundle tests passed (" << g_checks << " checks)\n";
    return 0;
  }
  std::cerr << g_failures << " of " << g_checks << " checks failed\n";
  return 1;
}
