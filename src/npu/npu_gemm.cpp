#include "src/npu/npu_gemm.hpp"

#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/core/env.hpp"
#include "src/npu/npu_config.hpp"
#include "src/npu/npu_program_cache.hpp"
#include "src/npu/npu_runtime.hpp"
#include "src/npu/qwen_codecs.hpp"

namespace superroc::npu {
namespace {

constexpr char kLibrary[] = "libsuperroc_npu.so";

void* OpenLibrary(std::string* path) {
  if (const char* named = ::superroc::core::GetEnv("SUPERROC_NPU_PLUGIN");
      named != nullptr && named[0] != '\0') {
    *path = named;
    return dlopen(named, RTLD_NOW | RTLD_LOCAL);
  }
  std::string program(4096, '\0');
  const ssize_t length =
      readlink("/proc/self/exe", program.data(), program.size());
  if (length <= 0) {
    *path = kLibrary;
    return nullptr;
  }
  program.resize(static_cast<std::size_t>(length));
  *path = program.substr(0, program.find_last_of('/') + 1) + kLibrary;
  return dlopen(path->c_str(), RTLD_NOW | RTLD_LOCAL);
}

}  // namespace

std::unique_ptr<NpuBackend> LoadNpuPlugin(std::string* error) {
  std::string path;
  void* handle = OpenLibrary(&path);
  if (handle == nullptr) {
    const char* reason = dlerror();
    *error = path + " was not found (" +
             (reason != nullptr ? reason : "no reason given") + ")";
    return nullptr;
  }
  // Before the factory: a library of another version of the engine has this
  // function missing, or it answers another number, and either way it is not
  // called.
  using Abi = int (*)();
  const auto abi =
      reinterpret_cast<Abi>(dlsym(handle, "superroc_npu_plugin_abi"));
  using Factory = NpuBackend* (*)(int);
  const auto factory =
      reinterpret_cast<Factory>(dlsym(handle, "superroc_npu_create_backend"));
  NpuBackend* backend = nullptr;
  if (abi == nullptr) {
    *error = path + " was built for another version of the engine";
  } else if (factory == nullptr) {
    *error = path + " is not an NPU library of this engine";
  } else if (abi() != kNpuPluginAbi) {
    *error = path + " was built for another version of the engine";
  } else {
    backend = factory(kNpuPluginAbi);
    if (backend == nullptr) {
      *error = path + " was built for another version of the engine";
    }
  }
  return std::unique_ptr<NpuBackend>(backend);
}

struct NpuGemm::Impl {
  std::unique_ptr<NpuRuntime> runtime;
  Config config;
  ProgramCache programs;
  std::map<LevelRun, int> level_programs;
};

NpuGemm::NpuGemm() = default;
NpuGemm::~NpuGemm() = default;

std::unique_ptr<NpuGemm> NpuGemm::Create(const Config& config,
                                         const PlatformFacts& facts,
                                         std::string* error) {
  auto backend = LoadNpuPlugin(error);
  if (backend == nullptr) {
    return nullptr;
  }
  const NpuRuntime::Options options{RunTimeoutMs(), config.xclbin,
                                    config.insts};
  auto runtime = NpuRuntime::Create(std::move(backend), options, facts, error);
  if (runtime == nullptr) {
    return nullptr;
  }
  auto gemm = CreateForTests(std::move(runtime), config);
  if (!config.insts.empty()) {
    gemm->impl_->programs.Remember(config.m, config.k, 0);
  }
  return gemm;
}

std::unique_ptr<NpuGemm> NpuGemm::CreateForTests(
    std::unique_ptr<NpuRuntime> runtime, const Config& config) {
  if (runtime == nullptr) {
    return nullptr;
  }
  auto gemm = std::unique_ptr<NpuGemm>(new NpuGemm());
  gemm->impl_ = std::make_unique<Impl>();
  gemm->impl_->runtime = std::move(runtime);
  gemm->impl_->config = config;
  return gemm;
}

std::size_t NpuGemm::ABytes() const noexcept {
  return EncodedTileBytes(std::size_t{impl_->config.tokens} * impl_->config.k);
}

std::size_t NpuGemm::BBytes() const noexcept {
  return EncodedTileBytes(std::size_t{impl_->config.k} * impl_->config.n);
}

std::size_t NpuGemm::CBytes() const noexcept {
  return EncodedTileBytes(std::size_t{impl_->config.tokens} * impl_->config.n);
}

int NpuGemm::NewBuffer(std::size_t bytes, std::string* error) {
  return impl_->runtime->NewBuffer(bytes, error);
}

void* NpuGemm::Host(int id) const {
  return impl_->runtime->Host(id);
}

void* NpuGemm::Device(int id) const {
  return impl_->runtime->Device(id);
}

bool NpuGemm::FinalizeWeights(int id) {
  return impl_->runtime->FinalizeWeights(id);
}

void NpuGemm::FreeBuffer(int id) {
  impl_->runtime->FreeBuffer(id);
}

int NpuGemm::ProgramForRows(std::uint32_t rows, std::uint32_t k,
                            const std::string& npu_dir, std::string* error) {
  return impl_->programs.Get(
      ProgramRowsForRows(rows), k, npu_dir,
      [this](const std::string& insts, std::string* load_error) {
        return impl_->runtime->AddProgram(insts, load_error);
      },
      error);
}

bool NpuGemm::Submit(void* stream, int a_id, const int* b_ids, const int* c_ids,
                     int count, int program) {
  std::vector<NpuRun> runs;
  for (int i = 0; i < count; ++i) {
    runs.push_back({a_id, b_ids[i], c_ids[i], program});
  }
  return Submit(stream, runs);
}

bool NpuGemm::Submit(void* stream, std::span<const NpuRun> runs) {
  return impl_->runtime->Submit(stream, runs.data(),
                                static_cast<int>(runs.size()));
}

int NpuGemm::LevelProgram(const LevelRun& run, std::string* error) {
  if (const auto known = impl_->level_programs.find(run);
      known != impl_->level_programs.end()) {
    return known->second;
  }
  const int id = impl_->runtime->AddProgram(run, error);
  if (id >= 0) {
    impl_->level_programs.emplace(run, id);
  }
  return id;
}

std::uint64_t NpuGemm::Ticket() const noexcept {
  return impl_->runtime->Ticket();
}

bool NpuGemm::Wait(void* stream, std::uint64_t ticket) {
  struct Request {
    NpuRuntime* runtime;
    std::uint64_t ticket;
  };
  auto* request = new Request{impl_->runtime.get(), ticket};
  const hipError_t status = hipLaunchHostFunc(
      static_cast<hipStream_t>(stream),
      [](void* data) {
        const std::unique_ptr<Request> r(static_cast<Request*>(data));
        (void)r->runtime->Wait(r->ticket);
      },
      request);
  if (status != hipSuccess) {
    delete request;
    return false;
  }
  return true;
}

bool NpuGemm::QueueWait(void* stream, std::uint64_t ticket) {
  return impl_->runtime->QueueWait(stream, ticket) || Wait(stream, ticket);
}

bool NpuGemm::Settled(std::uint64_t ticket) {
  return impl_->runtime->Wait(ticket);
}

double NpuGemm::BusySeconds() const {
  return impl_->runtime->BusySeconds();
}

double NpuGemm::WaitedSeconds() const noexcept {
  return impl_->runtime->WaitedSeconds();
}

bool NpuGemm::Healthy() const noexcept {
  return impl_->runtime->Healthy();
}

const std::string& NpuGemm::LastError() const noexcept {
  return impl_->runtime->LastError();
}

}  // namespace superroc::npu
