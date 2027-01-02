#include "src/cli/serve/serve.hpp"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/cli/serve/asr_service.hpp"
#include "src/cli/serve/bundle.hpp"
#include "src/cli/serve/cache_disk_auto.hpp"
#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/image_api.hpp"
#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/loom_runtime.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/recipe.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/shutdown_signals.hpp"
#include "src/cli/serve/stream_output.hpp"
#include "src/cli/serve/think_when_stuck.hpp"
#include "src/cli/serve/warmup_refusal.hpp"
#include "src/core/diagnostics/gpu_queues.h"
#include "src/core/diagnostics/linux_sysfs.h"
#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"
#include "src/core/speculative/draft_route.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>

#include "src/core/hip/host_allocations.hpp"
#endif
#include "src/cli/serve/thought_log.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/cli/serve/tts_service.hpp"
#include "src/cli/serve/video_jobs.hpp"
#include "src/cli/video/video.hpp"
#include "src/core/env.hpp"
#include "src/core/gpu_runtime_environment.hpp"
#include "src/models/qwen3_tts/audio.hpp"

namespace superroc::cli {
namespace {

class ModelLoadLog {
public:
  ModelLoadLog(std::string kind, const std::filesystem::path& artifact)
      : kind_(std::move(kind)), start_(std::chrono::steady_clock::now()) {
    server::Logger::Info("loader", "event=load_started kind=" + kind_ +
                                       " artifact=" + artifact.string() + " " +
                                       server::Logger::MemoryStatus());
  }
  ~ModelLoadLog() {
    if (!completed_) {
      try {
        server::Logger::Error("loader", "event=load_failed kind=" + kind_ +
                                            " " +
                                            server::Logger::MemoryStatus());
      } catch (...) {
      }
    }
  }
  void Complete(std::string_view details, bool gpu_loaded = true) {
    completed_ = true;
    std::ostringstream out;
    out << "event=load_completed kind=" << kind_ << " elapsed_ms="
        << std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start_)
               .count()
        << ' ' << details << ' ' << server::Logger::MemoryStatus();
#if defined(ENGINE_ENABLE_HIP)
    std::size_t free = 0, total = 0;
    if (gpu_loaded && hipMemGetInfo(&free, &total) == hipSuccess) {
      out << " gpu_device_used_mib=" << (total - free) / (1024 * 1024)
          << " gpu_device_total_mib=" << total / (1024 * 1024);
    }
#else
    (void)gpu_loaded;
#endif
    server::Logger::Info("loader", out.str());
  }

private:
  std::string kind_;
  std::chrono::steady_clock::time_point start_;
  bool completed_{false};
};

// Reports a fatal signal on the way out. A driver or runtime failure during a
// load can abort the process outright, which runs no destructor and no
// terminate handler, leaving a log that stops at event=load_started.
extern "C" void ReportFatalSignal(int number) {
  server::EndBySignal("[ERROR] [server] event=fatal_signal signal=", number);
}

void InstallFatalSignalReporter() {
  struct sigaction action{};
  action.sa_handler = ReportFatalSignal;
  (void)::sigemptyset(&action.sa_mask);
  action.sa_flags = SA_RESETHAND;
  for (const int number : {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE}) {
    (void)::sigaction(number, &action, nullptr);
  }
}

// Installs a terminate handler that names the reason before the process dies.
// A HIP or driver failure during a load throws, and an exception that reaches
// the top of main terminates without unwinding the stack, so ModelLoadLog's
// destructor never runs and the log ends at event=load_started.
void ReportTerminationReason() {
  static std::terminate_handler previous = nullptr;
  previous = std::set_terminate([] {
    std::string reason = "unknown";
    if (std::current_exception() != nullptr) {
      try {
        std::rethrow_exception(std::current_exception());
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        reason = "non-standard exception";
      }
    }
    try {
      server::Logger::Error("server", "event=terminated reason=" + reason);
    } catch (...) {
      // The handler must not throw on its way out.
    }
    if (previous != nullptr) {
      previous();
    }
    std::abort();
  });
}

// Exit status after the GPU context is lost (EX_TEMPFAIL). Only a new process
// recovers, so a supervisor must restart it.
constexpr int kDeviceLostExitStatus = 75;
// Deep snapshot captures and post-failure device probes legitimately hold
// progress for tens of seconds.
constexpr std::uint64_t kMinStallTimeoutMs = 60000;

// A lost GPU context cannot recover in-process. Leave through the SIGTERM
// shutdown path so a supervisor restarts the server, and bound that teardown:
// joining requests or freeing device memory may block on the dead device.
void ShutdownAfterDeviceLoss() {
  constexpr auto kShutdownTimeout = std::chrono::seconds(10);
  // Arm the watchdog before logging or shutdown: neither a blocked log sink
  // nor a dead-device join may prevent the forced exit.
  try {
    std::thread([kShutdownTimeout] {
      std::this_thread::sleep_for(kShutdownTimeout);
      ::_exit(kDeviceLostExitStatus);
    }).detach();
  } catch (...) {
    ::_exit(kDeviceLostExitStatus);
  }
  server::Logger::Error(
      "server", "event=device_lost_shutdown exit_status=" +
                    std::to_string(kDeviceLostExitStatus) +
                    " timeout_s=" + std::to_string(kShutdownTimeout.count()));
  (void)std::raise(SIGTERM);
}

// Server-level options are accepted on either side of the modality
// subcommand. Registering them from one place keeps `superroc serve --help`,
// every `superroc serve <modality> --help`, and the parser that actually
// consumes them from drifting apart.

/// `--log-level` and its `-v/--verbose` shorthand share one sink. `level`
/// holds the canonical spelling when given and stays empty otherwise; the two
/// spellings together are a conflict, reported where the level is armed.
struct ServerLogOptions {
  bool verbose = false;
  std::optional<server::LogLevel> level;
};

// Verbosity help text. `superroc serve --help` lists these options by hand
// while every modality help registers them through the parser, so both readings
// share one source for the wording.
constexpr std::string_view kLogLevelHelp =
    "Log verbosity: error, warn, info or debug (default: info)";
constexpr std::string_view kVerboseHelp = "Shorthand for --log-level=debug";
constexpr std::string_view kTraceHelp =
    "Append text request bodies, rendered prompts, generated text and replies "
    "to PATH as JSON Lines; the file holds client content";

void AddServerOptions(superroc::cli::ArgParser& parser, std::string* host,
                      int* port, std::size_t* session_count,
                      std::size_t* max_connections,
                      std::size_t* max_request_body_bytes, std::string* api_key,
                      std::string* api_key_file, std::string* cors_origin,
                      std::vector<std::string>* allowed_hosts,
                      ServerLogOptions* log) {
  parser.AddOption("-i", "--host", "IP", "Bind address", "Server", host);
  parser.AddOption("-p", "--port", "N", "Port to listen on", "Server", port);
  if (session_count != nullptr)
    parser.AddOption("-j", "--sessions", "N",
                     "Requests written at once (default: 2 where the memory "
                     "allows, else 1)",
                     "Server", session_count);
  parser.AddOption("", "--max-connections", "N",
                   "Maximum simultaneous HTTP connections", "Server",
                   max_connections);
  parser.AddOption("", "--max-request-bytes", "N",
                   "Maximum HTTP request body bytes", "Server",
                   max_request_body_bytes);
  parser.AddOption("", "--api-key", "KEY", "API key", "Server", api_key);
  parser.AddOption("", "--api-key-file", "PATH",
                   "Read the API key from the first line of PATH", "Server",
                   api_key_file);
  parser.AddOption("", "--cors-origin", "ORIGIN",
                   "Send CORS headers that allow ORIGIN ('*' for any "
                   "origin); default: none",
                   "Server", cors_origin);
  parser.AddCustomOption(
      "", "--allowed-hosts", "NAMES",
      "Further host names, separated by commas, under which a server on "
      "localhost without a key answers ('*' for any); default: none",
      "Server",
      [allowed_hosts](std::string_view flag, std::string_view value,
                      std::string* error) {
        auto names = server::ParseAllowedHosts(value);
        if (!names) {
          *error = std::string(flag) +
                   " must be host names separated by commas, without spaces";
          return false;
        }
        *allowed_hosts = *std::move(names);
        return true;
      });
  parser.AddCustomOption(
      "", "--log-level", "LEVEL", kLogLevelHelp, "Logging",
      [log](std::string_view flag, std::string_view value, std::string* error) {
        const auto level = server::LogLevelFromName(value);
        if (!level.has_value()) {
          *error = std::string(flag) + " must be error, warn, info or debug";
          return false;
        }
        log->level = *level;
        return true;
      });
  parser.AddFlag("-v", "--verbose", kVerboseHelp, "Logging", &log->verbose);
}

// Without --sessions the loader chooses.
constexpr std::size_t kSessionsNotGiven =
    std::numeric_limits<std::size_t>::max();

// Help-only sinks for AddServerOptions, so subcommand help can list the
// server options it shares with `superroc serve` without parsing into them.
struct ServerOptionHelpTargets {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::size_t session_count = kSessionsNotGiven;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(8) * 1024 * 1024;
  std::string api_key;
  std::string api_key_file;
  std::string cors_origin;
  std::vector<std::string> allowed_hosts;
  ServerLogOptions log;
};

void AddServerOptionsForHelp(superroc::cli::ArgParser& parser,
                             ServerOptionHelpTargets* targets,
                             bool include_sessions = true) {
  AddServerOptions(parser, &targets->host, &targets->port,
                   include_sessions ? &targets->session_count : nullptr,
                   &targets->max_connections, &targets->max_request_body_bytes,
                   &targets->api_key, &targets->api_key_file,
                   &targets->cors_origin, &targets->allowed_hosts,
                   &targets->log);
}

// Split a `NAME=VALUE` CLI spec. Returns false when either side is empty.
bool SplitNameValue(std::string_view spec, std::string_view flag,
                    std::string* name, std::string* value, std::string* error) {
  const std::size_t separator = spec.find('=');
  if (separator == std::string_view::npos || separator == 0 ||
      separator + 1 >= spec.size()) {
    *error = std::string(flag) + " expects NAME=VALUE";
    return false;
  }
  *name = std::string(spec.substr(0, separator));
  *value = std::string(spec.substr(separator + 1));
  return true;
}

std::optional<std::string> ReadTextFile(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) {
    return std::nullopt;
  }
  std::string text{std::istreambuf_iterator<char>(file),
                   std::istreambuf_iterator<char>()};
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
    text.pop_back();
  }
  return text;
}

// Resolve a `--voice-text` value: an existing file is read for its contents,
// anything else is taken as the transcript itself.
std::string ResolveReferenceText(const std::string& value) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(std::filesystem::path(value), ec)) {
    if (const auto text = ReadTextFile(std::filesystem::path(value))) {
      return *text;
    }
  }
  return value;
}

// Build the registered voices from `--voice NAME=WAV` and the optional
// `--voice-text NAME=<text|path>` overrides. Resolution happens after parsing
// so the two flags may appear in any order.
bool BuildVoicePresets(
    const std::vector<std::pair<std::string, std::string>>& voice_specs,
    const std::map<std::string, std::string>& text_specs,
    const std::map<std::string, std::string>& language_specs,
    std::map<std::string, server::TtsVoicePreset>* presets,
    std::string* error) {
  for (const auto& [name, wav] : voice_specs) {
    if (presets->contains(name)) {
      *error = "duplicate --voice name '" + name + "'";
      return false;
    }
    const std::filesystem::path wav_path(wav);
    std::ifstream wav_file(wav_path, std::ios::binary);
    if (!wav_file) {
      *error = "cannot open voice reference " + wav_path.string();
      return false;
    }
    const std::vector<char> wav_bytes{std::istreambuf_iterator<char>(wav_file),
                                      std::istreambuf_iterator<char>()};

    server::TtsVoicePreset preset;
    std::string decode_error;
    if (!models::qwen3_tts::DecodeWav(
            std::as_bytes(std::span<const char>(wav_bytes)),
            &preset.reference_audio, &decode_error)) {
      *error = wav_path.string() + ": " + decode_error;
      return false;
    }

    // An explicit --voice-text wins; otherwise fall back to a `.txt` sidecar
    // beside the WAV. With neither, the voice clones from the speaker
    // embedding alone, which needs no transcript.
    if (const auto override_text = text_specs.find(name);
        override_text != text_specs.end()) {
      preset.reference_text = ResolveReferenceText(override_text->second);
    } else {
      std::filesystem::path sidecar = wav_path;
      sidecar.replace_extension(".txt");
      if (const auto text = ReadTextFile(sidecar)) {
        preset.reference_text = *text;
      }
    }
    preset.speaker_embedding_only = preset.reference_text.empty();
    if (const auto language = language_specs.find(name);
        language != language_specs.end()) {
      preset.language = language->second;
    }
    presets->emplace(name, std::move(preset));
  }

  for (const auto& [name, unused] : text_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-text names unknown voice '" + name + "'";
      return false;
    }
  }
  for (const auto& [name, unused] : language_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-lang names unknown voice '" + name + "'";
      return false;
    }
  }
  return true;
}

struct SpeechOptions {
  std::filesystem::path model;
  std::size_t context;
  std::string served_model_name;
  std::vector<std::pair<std::string, std::string>> voice_specs;
  std::map<std::string, std::string> voice_text_specs;
  std::map<std::string, std::string> voice_lang_specs;
};

void AddSpeechOptions(ArgParser& parser, bool tts, SpeechOptions* options) {
  parser.AddOption("-m", "--model", "DIR",
                   tts ? "Qwen3-TTS 12Hz 1.7B model directory"
                       : "Qwen3-ASR 1.7B model directory",
                   "Model", &options->model);
  parser.AddOption("-c", "--context", "N",
                   tts ? "Context capacity (default: 4096)"
                       : "Context capacity per audio chunk (default: 1024)",
                   "Model", &options->context);
  parser.AddOption("", "--served-model-name", "NAME", "Public API model ID",
                   "Model", &options->served_model_name);
  if (!tts)
    return;
  parser.AddCustomOption(
      "", "--voice", "NAME=PATH",
      "Register a named Qwen3-TTS Base voice from a reference WAV "
      "(repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string path;
        if (!SplitNameValue(value, "--voice", &name, &path, err)) {
          return false;
        }
        options->voice_specs.emplace_back(std::move(name), std::move(path));
        return true;
      });
  parser.AddCustomOption(
      "", "--voice-lang", "NAME=LANGUAGE",
      "Language a --voice speaks; used when a request omits 'language' "
      "(repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string language;
        if (!SplitNameValue(value, "--voice-lang", &name, &language, err)) {
          return false;
        }
        if (!options->voice_lang_specs
                 .emplace(std::move(name), std::move(language))
                 .second) {
          *err = "duplicate --voice-lang name";
          return false;
        }
        return true;
      });
  parser.AddCustomOption(
      "", "--voice-text", "NAME=TEXT|PATH",
      "Reference transcript for a --voice, given inline or as a file path; "
      "defaults to a .txt sidecar beside the WAV (repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string text;
        if (!SplitNameValue(value, "--voice-text", &name, &text, err)) {
          return false;
        }
        if (!options->voice_text_specs.emplace(std::move(name), std::move(text))
                 .second) {
          *err = "duplicate --voice-text name";
          return false;
        }
        return true;
      });
}

// The GPU runtime registers some process memory with the driver while a
// model loads and when a kernel first runs (the loaded GPU code, for one).
// Pinning it keeps the kernel from moving those pages, which would stop the
// GPU queues each time.
void PinRuntimeMemory(std::string_view stage) {
#if defined(ENGINE_ENABLE_HIP)
  const auto report = ::superroc::hip::PinRuntimeRegisteredMemory();
  // Logged with zero ranges too: the line says the pass ran.
  std::string line =
      "event=runtime_memory_pinned stage=" + std::string(stage) +
      " ranges=" + std::to_string(report.ranges) +
      " pinned_bytes=" + std::to_string(report.pinned_bytes) +
      " huge_bytes=" + std::to_string(report.huge_bytes) +
      " unlocked_bytes=" + std::to_string(report.unlocked_bytes) +
      " refused_bytes=" + std::to_string(report.refused_bytes);
  if (report.refused_ranges == 0) {
    server::Logger::Info("loader", line);
    return;
  }
  server::Logger::Warn(
      "loader",
      line +
          "; this memory could be neither pinned (io_uring unavailable, or "
          "the locked-memory limit is too small) nor put in huge pages. The "
          "kernel may move it, and GPU work pauses each time it does. Raise "
          "the locked-memory limit (LimitMEMLOCK, ulimit -l): each GPU queue "
          "needs about 18.3 MiB, and 96 MiB covers four queues (a model "
          "with a vision projector or a drafter)");
#else
  (void)stage;
#endif
}

// Pins what the runtime registers while a model loads. The ranges appear in
// the first seconds of a load, and the kernel starts moving memory as the
// load allocates, so a single pass at the end comes too late for the load
// itself.
class RuntimePinWatch {
public:
  RuntimePinWatch() {
#if defined(ENGINE_ENABLE_HIP)
    thread_ = std::jthread([this](std::stop_token stop) {
      // Nothing may leave the thread: an exception here would end the
      // process. The watch then stops and the pass after the load remains.
      try {
        while (!stop.stop_requested()) {
          (void)::superroc::hip::PinRuntimeRegisteredMemory();
          std::unique_lock lock(mutex_);
          // Ends early only on a stop request.
          (void)wake_.wait_for(lock, stop, std::chrono::milliseconds{200},
                               [] { return false; });
        }
      } catch (...) {
      }
    });
#endif
  }

private:
  std::mutex mutex_;
  std::condition_variable_any wake_;
  std::jthread thread_;
};

void AddLoomOptions(ArgParser& parser, server::LoomOptions& options) {
  parser.AddOption("-m", "--model", "PATH",
                   "Trusted local AMD Loom package directory or model.json",
                   "Model", &options.model);
  parser.AddOption("", "--loom-serve", "PATH",
                   "Absolute path to the trusted AMD SDK loom-serve executable",
                   "Model", &options.executable);
  parser.AddOption("", "--loom-device", "DEVICE",
                   "Loom device, amdgpu (default) or task (CPU programs)",
                   "Model", &options.device);
  parser.AddOption("", "--preset", "NAME", "Loom text serving preset", "Model",
                   &options.preset);
}

}  // namespace

void PrintServeHelp(std::string_view program_name,
                    std::string_view subcommand) {
  if (subcommand == "loom") {
    server::LoomOptions options;
    ArgParser parser(std::string(program_name) + " serve loom",
                     "Run a compiled AMD Loom text package via the local SDK.");
    AddLoomOptions(parser, options);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "image") {
    std::filesystem::path model;
    std::string name = "Qwen-Image-2.1";
    ArgParser parser(std::string(program_name) + " serve image",
                     "Serve Qwen-Image-2.1 generation and editing.");
    parser.AddOption("-m", "--model", "DIR",
                     "Qwen-Image-2.1 safetensors directory", "Model", &model);
    parser.AddOption("", "--served-model-name", "NAME", "Public API model ID",
                     "Model", &name);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "video") {
    std::filesystem::path video_model;
    std::filesystem::path video_root = "video-jobs";
    std::filesystem::path video_manifest = DefaultH3SourceManifest();
    std::uint64_t video_ttl_seconds = 3600;

    superroc::cli::ArgParser parser(
        std::string(program_name) + " serve video",
        "Start the MiniMax H3 text-to-video HTTP generation server.");
    parser.AddOption("-m", "--model", "DIR",
                     "Operator-supplied MiniMax H3 directory", "Model",
                     &video_model);
    parser.AddOption(
        "", "--root", "DIR",
        "Storage root for persistent video jobs (default: video-jobs)",
        "Storage", &video_root);
    parser.AddOption("", "--manifest", "PATH", "Pinned H3 manifest override",
                     "Storage", &video_manifest);
    parser.AddOption("", "--ttl", "SEC",
                     "Completed-artifact TTL in seconds (default: 3600)",
                     "Storage", &video_ttl_seconds);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help);
    parser.PrintHelp();
    return;
  }

  if (subcommand == "tts" || subcommand == "asr") {
    const bool tts = subcommand == "tts";
    SpeechOptions options{.context = tts ? 4096U : 1024U};
    ArgParser parser(
        std::string(program_name) + " serve " + std::string(subcommand),
        tts ? "Serve Qwen3-TTS speech synthesis."
            : "Serve Qwen3-ASR transcription.");
    AddSpeechOptions(parser, tts, &options);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    parser.PrintHelp();
    return;
  }

  if (subcommand == "llm") {
    std::string model;
    std::string served_model_name;
    std::string recipe_setting = "family";
    std::string npu_mode = "off";
    std::uint32_t max_context = 0;
    std::int64_t max_tokens = -1;
    sampling::SamplingConfig sampling_config;
    std::string reasoning_mode = "auto";
    std::string reasoning_effort = "auto";
    std::string think_when_stuck;
    std::string preserve_thinking = "auto";
    std::string chat_template_kwargs;
    std::int64_t reasoning_budget = -1;
    std::string companions_setting;
    std::string speculative_backend;
    std::string dflash_model_path;
    std::string draft_policy;
    std::string dspark_model_path;
    std::string mtp_model_path;
    std::string vision_model_path;
    std::size_t draft_tokens = 7;
    std::size_t min_draft_tokens = 1;
    std::size_t draft_max_context = 0;
    std::size_t dspark_threshold = speculative::kDefaultDSparkThreshold;
    std::size_t prefill_chunk_tokens =
        server::kDefaultDecodeActivePrefillTokens;
    std::size_t max_pending_requests = 16;
    std::size_t max_pending_requests_per_client = 0;
    std::uint64_t request_timeout_ms = 0;
    std::uint64_t stall_timeout_ms = 0;
    std::size_t max_output_bytes = server::kDefaultMaxOutputBytes;
    std::size_t max_buffered_output_bytes =
        server::kDefaultMaxBufferedOutputBytes;
    std::size_t max_buffered_output_bytes_total =
        server::kDefaultMaxBufferedOutputBytesTotal;
    std::size_t cache_ram_bytes = 0;
    std::size_t cache_floor_bytes =
        server::TextRunnerRamCacheOptions::kAutomaticFloorBytes;
    std::string cache_disk_directory = "auto";
    std::size_t cache_disk_bytes =
        server::TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
    std::size_t cache_disk_staging_bytes = 0;
    std::uint32_t cache_disk_expire_days = server::kCacheDiskExpireDays;
    bool log_progress = false;
    bool accept_any_model_name = false;
    std::string stream_interval = "token";
    bool no_warmup = false;
    std::string trace_path;

    superroc::cli::ArgParser parser(
        std::string(program_name) + " serve llm",
        "Start the OpenAI/Anthropic-compatible text LLM HTTP server.");

    // Model & Context
    parser.AddOption("-m", "--model", "PATH",
                     "Path to GGUF model file (required)", "Model", &model);
    parser.AddOption("", "--mmproj", "PATH",
                     "BF16 vision sidecar; some models find it beside the "
                     "model, off: start without images",
                     "Model", &vision_model_path);
    parser.AddOption("", "--served-model-name", "ID",
                     "Model identifier exposed by the OpenAI API", "Model",
                     &served_model_name);
    parser.AddOption(
        "-c", "--context", "N",
        "Context tokens per session (default: 0 = model native context)",
        "Model", &max_context);

    // Sampling Defaults
    parser.AddOption(
        "-n", "--max-tokens", "N",
        "Default new-token limit (default: -1 = until EOS or context full)",
        "Sampling Defaults", &max_tokens);
    // NOTE (recipe): serve --help for llm is printed from a second parser in
    // PrintServeHelp; the --recipe line below must stay identical in both.
    parser.AddOption("", "--recipe", "family|tuned|auto|PATH|off",
                     "Engine switches for the model: family (the built-in "
                     "exact switches of its family), tuned (those plus the "
                     "family's quality-gated ones), auto (also load "
                     "NAME.recipe.json or superroc-recipe.json beside -m), a "
                     "recipe file path, "
                     "or off (default: family, for a file whose storage "
                     "layout the switches were checked with; tuned, for a "
                     "model that passed with them, see docs/recipes.md)",
                     "Model", &recipe_setting);
    parser.AddOption("", "--companions", "auto|off",
                     "Drafter and tower beside the model: auto (default for "
                     "loom-gguf:), off (default for a plain path)",
                     "Model", &companions_setting);
    parser.AddOption(
        "", "--npu", "off|auto|on",
        "NPU prompt processing: off (default), auto for supported models, "
        "on also tries preview adapters. GPU fallback applies. "
        "Check /v1/models and docs/NPU.md",
        "Model", &npu_mode);
    RegisterSamplingOptions(parser, &sampling_config, "Sampling Defaults", true,
                            true);

    // Reasoning Defaults
    parser.AddOption(
        "", "--think", "MODE",
        "Default reasoning mode: on, off, or auto (default: model)",
        "Reasoning Defaults", &reasoning_mode);
    parser.AddOption(
        "", "--reasoning-effort", "LEVEL",
        "Default effort: auto, minimal, low, medium, high, xhigh, or max",
        "Reasoning Defaults", &reasoning_effort);
    parser.AddOption(
        "", "--think-when-stuck", "[=LEVEL]",
        "Think after two failed commands (default off, bare flag uses low)",
        "Reasoning Defaults", &think_when_stuck);
    parser.AddOption("", "--preserve-thinking", "MODE",
                     "Replay prior reasoning: on, off, or auto",
                     "Reasoning Defaults", &preserve_thinking);
    parser.AddOption(
        "", "--chat-template-kwargs", "JSON",
        "Default thinking settings by their template names: enable_thinking, "
        "reasoning_effort, reasoning_strength, thinking_budget, "
        "preserve_thinking",
        "Reasoning Defaults", &chat_template_kwargs);
    parser.AddOption(
        "", "--reasoning-budget", "N",
        "Reasoning tokens before </think> is forced: -1 unlimited, 0 none "
        "(default: -1)",
        "Reasoning Defaults", &reasoning_budget);
    std::string unused_close_message;
    parser.AddOption(
        "", "--reasoning-close-message", "TEXT",
        "Words written in front of the forced </think> when the reasoning "
        "budget or loop guard fires; empty for none (default: the model's; "
        "wins over SUPERROC_REASONING_CLOSE_MESSAGE)",
        "Reasoning Defaults", &unused_close_message);
    std::string unused_open_message;
    parser.AddOption(
        "", "--reasoning-open-message", "TEXT",
        "Words at the very beginning of every thought, for models whose prompt "
        "opens it (default: none; wins over SUPERROC_REASONING_OPEN_MESSAGE)",
        "Reasoning Defaults", &unused_open_message);

    // Speculative & Hardware
    parser.AddOption("", "--speculative", "MODE",
                     "HTTP draft backend: dspark, dflash2, dflash2+dspark, "
                     "dflash2+mtp, mtp, or off "
                     "(default: mtp when a dense Qwen model file carries its "
                     "own MTP block, otherwise off)",
                     "Speculative", &speculative_backend);
    parser.AddOption("", "--dflash-model", "PATH",
                     "Path to the DFlash2 GGUF file", "Speculative",
                     &dflash_model_path);
    parser.AddOption(
        "", "--draft-policy", "POLICY",
        "DFlash2 block length: fixed or adaptive (default: adaptive)",
        "Speculative", &draft_policy);
    parser.AddOption("", "--dspark-model", "PATH",
                     "Path to DSpark GGUF file (DeepSeek V4 Flash support "
                     "model, or the Inkling 2 DSpark sidecar)",
                     "Speculative", &dspark_model_path);
    parser.AddOption(
        "", "--dspark-threshold", "N",
        "Inkling 2 dflash2+dspark only. Use DSpark for rendered prompts of "
        "at least N tokens, otherwise DFlash2 (default: 2048)",
        "Speculative", &dspark_threshold);
    parser.AddOption("", "--mtp-model", "PATH",
                     "Path to the Qwen MTP draft GGUF (Qwen3.8-Flash-Next: the "
                     "mtp-...-shared-*.gguf sidecar)",
                     "Speculative", &mtp_model_path);
    parser.AddOption(
        "-d", "--draft-tokens", "N",
        "Maximum speculative draft tokens evaluated per step (default: 7)",
        "Speculative", &draft_tokens);

    parser.AddOption("", "--min-draft-tokens", "N",
                     "Adaptive draft floor (default: 1)", "Speculative",
                     &min_draft_tokens);
    parser.AddOption("", "--stream-interval", "VALUE",
                     "How many tokens a streamed message carries: token, step, "
                     "end or N (default: token)",
                     "Scheduling", &stream_interval);
    parser.AddOption(
        "", "--draft-max-context", "N",
        "Stop drafting at this committed context; 0 = unlimited (default: 0)",
        "Speculative", &draft_max_context);
    parser.AddOption(
        "", "--prefill-chunk", "N",
        "Maximum prompt tokens between active decode rounds (default: 512)",
        "Scheduling", &prefill_chunk_tokens);
    parser.AddOption("", "--max-pending", "N",
                     "Maximum queued generation requests (default: 16)",
                     "Scheduling", &max_pending_requests);
    parser.AddOption(
        "", "--max-pending-per-client", "N",
        "Maximum queued requests per client IP (default: --max-pending)",
        "Scheduling", &max_pending_requests_per_client);
    parser.AddOption(
        "", "--request-timeout-ms", "MS",
        "Queue plus generation timeout; 0 disables it (default: 0)",
        "Scheduling", &request_timeout_ms);
    parser.AddOption(
        "", "--stall-timeout-ms", "MS",
        "Exit as device_lost when generation makes no progress for this "
        "long; at least 60000, 0 disables it (default: 0)",
        "Scheduling", &stall_timeout_ms);
    parser.AddOption("", "--max-output-bytes", "N",
                     "Maximum generated bytes per request (default: 1048576)",
                     "Scheduling", &max_output_bytes);
    parser.AddOption("", "--max-buffered-output-bytes", "N",
                     "Maximum queued stream bytes per request (default: 65536)",
                     "Scheduling", &max_buffered_output_bytes);
    parser.AddOption(
        "", "--max-buffered-output-total", "N",
        "Maximum queued stream bytes across requests (default: 262144)",
        "Scheduling", &max_buffered_output_bytes_total);
    parser.AddOption(
        "", "--cache-ram-bytes", "N",
        "Retained RAM-cache byte budget (default: 0 = auto: half of free "
        "RAM, at most 32 GiB; explicit values may use free RAM minus 4 GiB). "
        "Flash-Next pins it about 1 GiB at a time as captures need it",
        "Cache", &cache_ram_bytes);
    parser.AddOption(
        "", "--cache-floor-bytes", "N",
        "Host RAM the RAM cache always leaves free (default: auto: smaller "
        "of 20 GiB and MemTotal/6; 0 disables the floor). By default the last "
        "4 GiB stay with the system, even when the cache then keeps less",
        "Cache", &cache_floor_bytes);
    parser.AddOption("", "--cache-disk", "DIR",
                     "Conversation cache on disk: auto (default: per-model "
                     "directory under the user cache dir, falls back to RAM "
                     "only with a warning), off, or DIR",
                     "Cache", &cache_disk_directory);
    parser.AddOption("", "--cache-disk-bytes", "N",
                     "Retained disk-cache byte budget (default: with auto, "
                     "room for 16 conversations of 24K tokens, 8 to 32 GiB, "
                     "at most a quarter of the free space; with DIR, " +
                         std::to_string(cache_disk_bytes) + ")",
                     "Cache", &cache_disk_bytes);
    parser.AddOption(
        "", "--cache-disk-expire-days", "N",
        "With --cache-disk auto: at the start, remove the conversations that "
        "other models and other route names left in the user cache dir and "
        "nobody used for N days, 0 = keep them (default: " +
            std::to_string(cache_disk_expire_days) + ")",
        "Cache", &cache_disk_expire_days);
    parser.AddOption(
        "", "--cache-disk-staging-bytes", "N",
        "Flash-Next: pinned disk transfer buffer allocated at startup within "
        "the RAM ceiling, not a checkpoint size limit (default: 0 = 1 MiB). "
        "Other models: RAM limit for queued snapshots and each disk read "
        "(default: 0 = auto, at most the disk budget and 1/8 available RAM)",
        "Cache", &cache_disk_staging_bytes);
    parser.AddFlag("", "--no-warmup",
                   "Skip the short generation run at load that takes the "
                   "first-use costs off the first request",
                   "Model", &no_warmup);
    parser.AddFlag("", "--log-progress",
                   "Log live prefill and decode progress (needs "
                   "--log-level=info or debug)",
                   "Logging", &log_progress);
    parser.AddFlag("", "--accept-any-model-name",
                   "Accept any 'model' value in text requests (for launchers "
                   "that forward their own model name, like llama-server)",
                   "Model", &accept_any_model_name);
    parser.AddOption("", "--trace", "PATH", kTraceHelp, "Logging", &trace_path);
    bool subagents_help = false;
    std::size_t subagents_help_value = 0;
    parser.AddFlag("", "--enable-subagents",
                   "Accepted for compatibility; batch routes are on by default "
                   "(see docs/API-SUBAGENTS.md, docs/ORCHESTRATOR.md)",
                   "Subagents", &subagents_help);
    parser.AddFlag("", "--no-orchestrator",
                   "Remove POST /v1/subagents and POST /v1/orchestrations",
                   "Subagents", &subagents_help);
    parser.AddOption("", "--subagents-max-tasks", "N",
                     "Maximum tasks per subagent request (default: 16)",
                     "Subagents", &subagents_help_value);
    parser.AddOption("", "--subagents-max-concurrency", "N",
                     "Maximum subagent tasks generating at once (default: 4)",
                     "Subagents", &subagents_help_value);
    parser.AddOption(
        "", "--subagents-max-tokens-per-task", "N",
        "Per-task completion-token cap for subagents (default: 4096)",
        "Subagents", &subagents_help_value);
    parser.AddOption("", "--subagents-max-total-tokens", "N",
                     "Aggregate completion-token cap per subagent request "
                     "(default: 16384)",
                     "Subagents", &subagents_help_value);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help);
    parser.PrintHelp();
    return;
  }

  std::cout
      << "Usage: " << program_name
      << " serve [SERVER_OPTIONS] [COMMAND] [OPTIONS]\n\n"
      << "Start the OpenAI-compatible HTTP server for a specific model "
         "modality.\n\n"
      << "Commands:\n"
      << "  llm       Serve text LLM endpoints (/v1/chat/completions, "
         "/v1/completions) [default]\n"
      << "  loom      Serve a trusted AMD Loom text package (local SDK)\n"
      << "  video     Serve MiniMax H3 video generation endpoint "
         "(/v1/video/generations)\n"
      << "  image     Serve Qwen-Image-2.1 (/v1/images/generations, "
         "/v1/images/edits)\n"
      << "  tts       Serve Qwen3-TTS speech synthesis (/v1/audio/speech)\n"
      << "  asr       Serve Qwen3-ASR transcription "
         "(/v1/audio/transcriptions)\n\n"
      << "Server:\n"
      << "  -i, --host <IP>        Bind address (default: 127.0.0.1)\n"
      << "  -p, --port <N>         Port to listen on (default: 8080)\n"
      << "  -j, --sessions <N>     Requests written at once (default: 2 where "
         "the\n"
      << "                         memory allows, else 1)\n"
      << "      --max-connections <N>\n"
      << "                         Maximum simultaneous HTTP connections "
         "(default: 16)\n"
      << "      --max-request-bytes <N>\n"
      << "                         Maximum HTTP request body bytes (default: "
         "8388608)\n"
      << "      --api-key <KEY>    Require Bearer authorization for requests\n"
      << "      --api-key-file <PATH>\n"
      << "                         Read the Bearer API key from the first line "
         "of PATH\n"
      << "      --cors-origin <ORIGIN>\n"
      << "                         Send CORS headers that allow ORIGIN ('*' "
         "for any origin); default: none\n"
      << "      --allowed-hosts <NAMES>\n"
      << "                         Further host names, separated by commas, "
         "under which a server on\n"
      << "                         localhost without a key answers ('*' for "
         "any); default: none\n"
      << "\nLogging:\n"
      << "      --log-level <LEVEL>\n"
      << "                         " << kLogLevelHelp << "\n"
      << "  -v, --verbose          " << kVerboseHelp << "\n"
      << "\nGeneral:\n"
      << "  -h, --help             Print help\n";
}

int RunServe(std::span<const char* const> args) {
  (void)std::setvbuf(stdout, nullptr, _IONBF, 0);
  (void)std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);
  // An exception that escapes a load path terminates without unwinding, so no
  // destructor reports it and the process exits with an empty log. Naming the
  // reason here is the difference between a diagnosable failure and a server
  // that simply vanished after event=load_started.
  ReportTerminationReason();
  InstallFatalSignalReporter();

  std::string host = "127.0.0.1";
  if (const char* env_host = std::getenv("HOST");
      env_host != nullptr && *env_host != '\0') {
    host = env_host;
  } else if (const char* env_strix_host =
                 ::superroc::core::GetEnv("SUPERROC_HOST");
             env_strix_host != nullptr && *env_strix_host != '\0') {
    host = env_strix_host;
  }

  int port = 8080;
  if (const char* env_port = std::getenv("PORT");
      env_port != nullptr && *env_port != '\0') {
    const std::string_view sv(env_port);
    int parsed_port = 0;
    auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), parsed_port);
    if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
      port = parsed_port;
    }
  } else if (const char* env_strix_port =
                 ::superroc::core::GetEnv("SUPERROC_PORT");
             env_strix_port != nullptr && *env_strix_port != '\0') {
    const std::string_view sv(env_strix_port);
    int parsed_port = 0;
    auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), parsed_port);
    if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
      port = parsed_port;
    }
  }

  std::size_t session_count = kSessionsNotGiven;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(8) * 1024 * 1024;
  std::string api_key;
  std::string api_key_file;
  std::string cors_origin;
  std::vector<std::string> allowed_hosts;
  ServerLogOptions log_options;

  // Identify the modality only after leading server options. The selected
  // parser consumes every option together, so --served-model-name -v and
  // --model audio cannot be mistaken for server flags or subcommands.
  ArgParser server_parser("superroc serve");
  const auto add_server_options = [&](ArgParser& parser,
                                      bool include_sessions = true) {
    AddServerOptions(parser, &host, &port,
                     include_sessions ? &session_count : nullptr,
                     &max_connections, &max_request_body_bytes, &api_key,
                     &api_key_file, &cors_origin, &allowed_hosts, &log_options);
  };
  add_server_options(server_parser);
  std::string subcommand = "llm";
  std::vector<const char*> sub_args(args.begin(), args.end());
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    const auto equals = arg.find('=');
    const auto* option = server_parser.FindOption(arg.substr(0, equals));
    if (option != nullptr) {
      if (!option->is_flag && equals == std::string_view::npos) {
        ++i;
      }
      continue;
    }
    if (arg == "llm" || arg == "video" || (arg == "tts" || arg == "asr") ||
        arg == "image" || arg == "loom") {
      subcommand = arg;
      sub_args.erase(sub_args.begin() + static_cast<std::ptrdiff_t>(i));
    } else if (arg == "--help" || arg == "-h" || arg == "help") {
      const std::string_view topic =
          arg == "help" && i + 1 < args.size() ? args[i + 1] : "";
      if (!topic.empty() && topic != "llm" && topic != "video" &&
          topic != "tts" && topic != "asr" && topic != "image" &&
          topic != "loom") {
        std::cerr << "Error: unknown serve command '" << topic << "'\n";
        return 2;
      }
      PrintServeHelp("superroc", topic);
      return 0;
    }
    break;
  }
  // Hardware queues are claimed on the first HIP dispatch and held for the
  // lifetime of the process, so the budget is decided once per invocation,
  // after the modality parser has armed the log threshold and before any
  // model loads. It lives in `prepare_server_options` so the emitted
  // `queue_budget` line already obeys `--log-level`. Help output loads nothing
  // and returns before that point.

  const auto prepare_server_options = [&] {
    if (!superroc::server::IsListenAddress(host)) {
      std::cerr << "Error: --host must be an IPv4 or IPv6 address\n";
      return false;
    }
    if (port < 0 || port > 65535) {
      std::cerr << "Error: --port must be between 0 and 65535\n";
      return false;
    }
    // The origin is written into a response header: refuse control
    // characters (CR/LF would split the header) and spaces.
    for (const unsigned char c : cors_origin) {
      if (c <= 0x20 || c == 0x7f) {
        std::cerr << "Error: --cors-origin must not contain spaces or control "
                     "characters\n";
        return false;
      }
    }
    if (session_count == 0 || max_connections == 0 ||
        max_request_body_bytes == 0) {
      std::cerr << "Error: server limits must be positive\n";
      return false;
    }
    if (!api_key_file.empty()) {
      if (!api_key.empty()) {
        std::cerr << "Error: --api-key and --api-key-file are mutually "
                     "exclusive\n";
        return false;
      }
      std::ifstream in(api_key_file);
      if (!in) {
        std::cerr << "Error: --api-key-file: cannot read " << api_key_file
                  << "\n";
        return false;
      }
      std::string line;
      std::getline(in, line);
      const auto first = line.find_first_not_of(" \t\r\n");
      const auto last = line.find_last_not_of(" \t\r\n");
      line = first == std::string::npos ? std::string()
                                        : line.substr(first, last - first + 1);
      if (line.empty()) {
        std::cerr << "Error: --api-key-file: first line of " << api_key_file
                  << " is empty\n";
        return false;
      }
      api_key = std::move(line);
    }
    // Arm verbosity here: this runs after every server option is parsed and
    // before the first loader, cache or HTTP line is written, so one call sets
    // the level for all modalities. `-v/--verbose` is shorthand for
    // `--log-level=debug`, so the two spellings together are a conflict to
    // report, not a precedence to resolve silently.
    if (log_options.verbose && log_options.level.has_value()) {
      std::cerr << "Error: --verbose is shorthand for --log-level=debug, so "
                   "it cannot combine with --log-level\n";
      return false;
    }
    const server::LogLevel resolved =
        log_options.verbose
            ? server::LogLevel::kDebug
            : log_options.level.value_or(server::LogLevel::kInfo);
    server::Logger::SetLevel(resolved);
    // The queue plan is applied only after a valid invocation is established,
    // and the `queue_budget` line is emitted now so an absolute threshold
    // (`--log-level=error`) suppresses this INFO startup diagnostic with the
    // rest of the boot sequence instead of leaking it before SetLevel ran.
    const auto profile = subcommand == "llm" ? diagnostics::QueueProfile::kText
                         : (subcommand == "tts" || subcommand == "asr")
                             ? diagnostics::QueueProfile::kAudio
                             : diagnostics::QueueProfile::kUnmeasured;
    const auto plan =
        diagnostics::PlanQueues(profile, diagnostics::QueryQueueCensus(),
                                std::getenv("GPU_MAX_HW_QUEUES"));
    diagnostics::ApplyQueuePlan(plan);
    server::Logger::Info("gpu",
                         diagnostics::DescribeQueuePlan(subcommand, plan));
    if (plan.may_exceed_budget) {
      server::Logger::Warn("gpu", diagnostics::DescribeQueuePressure(plan));
    }
    if (::superroc::core::QueueSaveAreasComeFromDriver()) {
      server::Logger::Info("gpu", "event=queue_save_areas source=driver");
    } else {
      // Each compute queue's save area is pinned while the model loads (see
      // PinRuntimeMemory); a soft limit below the need is raised now, up to the
      // hard limit, which needs no privilege.
      // One queue more than planned: a vision projector or a drafter can open
      // a fourth (measured on Qwen4 with its projector and MTP head).
      const std::uint32_t queues =
          (plan.expected_queues != 0 ? plan.expected_queues
                                     : diagnostics::kRuntimeDefaultCap + 1) +
          1;
      const auto memlock =
          diagnostics::RaiseMemlockSoftLimit(diagnostics::MemlockNeedBytes(
              queues, diagnostics::QueueSaveAreaBytes()));
      if (memlock.failed ||
          (memlock.capped && memlock.after < memlock.needed)) {
        server::Logger::Warn(
            "gpu", diagnostics::DescribeMemlockRaise(memlock, queues));
      } else {
        server::Logger::Info(
            "gpu", diagnostics::DescribeMemlockRaise(memlock, queues));
      }
    }
    // Deliberately emitted before the model opens: a load that fails or hangs
    // never reaches the INFO `event=listening` banner in HttpServer::run, so
    // this is the only record of the resolved options and the armed threshold.
    // The overlap on the listener limits is intentional: the two lines mark
    // different points in the lifecycle at different tiers, so neither can
    // replace the other.
    const std::string options_line =
        "event=options host=" + host + " port=" + std::to_string(port) +
        " max_connections=" + std::to_string(max_connections) +
        " max_request_bytes=" + std::to_string(max_request_body_bytes) +
        " api_key=" +
        (api_key.empty()        ? "unset"
         : api_key_file.empty() ? "set"
                                : "set-from-file") +
        " log_level=" + std::string(server::LogLevelName(resolved));
    server::Logger::Debug("server", options_line);
    return true;
  };
  std::string parse_err;

  // Before the backend, so that SIGINT and SIGTERM stay ours until it is gone.
  // Taken once the model is loaded: a load is ended at once.
  std::optional<server::ShutdownSignals> signals;
  // Before the backend, whose end still writes conversations to the disk.
  server::CacheDiskUse cache_disk_use;
  std::shared_ptr<server::InferenceBackend> backend;
  // Subagent batch limits; only the llm branch may enable them.
  server::SubagentOptions subagents;
  std::shared_ptr<server::VideoJobService> video_jobs;
  std::shared_ptr<server::TtsService> tts;
  std::shared_ptr<server::AsrService> asr;
  std::shared_ptr<server::ImageService> images;
  std::function<server::HttpResponse(const server::HttpRequest&)> loom_handler;

  if (subcommand == "loom") {
    server::LoomOptions options;
    ArgParser parser("superroc serve loom",
                     "Serve a local AMD Loom text package.");
    AddLoomOptions(parser, options);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("superroc", "loom");
      return 0;
    }
    if (!prepare_server_options())
      return 2;
    try {
      loom_handler = server::StartLoom(options);
    } catch (const std::exception& error) {
      std::cerr << "Error loading Loom package: " << error.what() << '\n';
      return 1;
    }
  } else if (subcommand == "image") {
    std::filesystem::path model;
    std::string name = "Qwen-Image-2.1";
    ArgParser parser("superroc serve image",
                     "Serve Qwen-Image-2.1 generation and editing.");
    parser.AddOption("-m", "--model", "DIR",
                     "Qwen-Image-2.1 safetensors directory", "Model", &model);
    parser.AddOption("", "--served-model-name", "NAME", "Public API model ID",
                     "Model", &name);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("superroc", "image");
      return 0;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty()) {
      std::cerr << "Error: --model <DIR> is required for image server\n";
      return 2;
    }
    ModelLoadLog load_log("qwen_image_21", model);
    try {
      images = std::make_shared<server::ImageService>(model, name);
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen-Image-2.1: " << error.what() << '\n';
      return 1;
    }
    load_log.Complete("model=" + name + " weights=mapped upload=on_demand");
  } else if (subcommand == "video") {
    std::filesystem::path video_model;
    std::filesystem::path video_root = "video-jobs";
    std::filesystem::path video_manifest = DefaultH3SourceManifest();
    std::uint64_t video_ttl_seconds = 3600;

    superroc::cli::ArgParser video_parser(
        "superroc serve video",
        "Start the MiniMax H3 video generation server.");
    video_parser.AddOption("-m", "--model", "DIR",
                           "Operator-supplied MiniMax H3 directory", "Model",
                           &video_model);
    video_parser.AddOption("", "--root", "DIR",
                           "Storage root for persistent video jobs", "Storage",
                           &video_root);
    video_parser.AddOption("", "--manifest", "PATH",
                           "Pinned H3 manifest override", "Storage",
                           &video_manifest);
    video_parser.AddOption("", "--ttl", "SEC",
                           "Completed-artifact TTL in seconds", "Storage",
                           &video_ttl_seconds);

    add_server_options(video_parser);
    if (!video_parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintServeHelp("superroc", "video");
      return 2;
    }
    if (video_parser.IsHelpRequested()) {
      PrintServeHelp("superroc", "video");
      return 0;
    }
    if (!prepare_server_options()) {
      return 2;
    }

    if (video_ttl_seconds == 0 ||
        video_ttl_seconds >
            static_cast<std::uint64_t>(std::chrono::seconds::max().count())) {
      std::cerr << "Error: --ttl must be a positive duration\n";
      return 2;
    }

    if (video_model.empty()) {
      std::cerr << "Error: --model <DIR> is required for video server\n";
      PrintServeHelp("superroc", "video");
      return 2;
    }

    ModelLoadLog load_log("video_inventory", video_model);
    video_jobs = std::make_shared<server::VideoJobService>(
        server::VideoJobServiceOptions{
            .model_root = video_model,
            .source_manifest = video_manifest,
            .storage_root = video_root,
            .queue_capacity = 1,
            .artifact_ttl = std::chrono::seconds(
                static_cast<std::chrono::seconds::rep>(video_ttl_seconds)),
            .validate_model_inventory = true,
            .id_factory = {},
            .now = {},
            .runner = {},
        });
    if (!video_jobs->ready()) {
      std::cerr << "Error enabling MiniMax H3 video service: "
                << video_jobs->initialization_error() << '\n';
      return 1;
    }
    load_log.Complete(
        "model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy", false);
  } else if (subcommand == "tts" || subcommand == "asr") {
    const bool is_tts = subcommand == "tts";
    SpeechOptions options{.context = is_tts ? 4096U : 1024U};
    ArgParser parser("superroc serve " + subcommand,
                     is_tts ? "Serve Qwen3-TTS speech synthesis."
                            : "Serve Qwen3-ASR transcription.");
    AddSpeechOptions(parser, is_tts, &options);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("superroc", subcommand);
      return 0;
    }
    if (!prepare_server_options())
      return 2;
    if (options.model.empty()) {
      std::cerr << "Error: --model <DIR> is required for " << subcommand
                << " server\n";
      return 2;
    }
    if (options.context < (is_tts ? 1U : 32U)) {
      std::cerr << "Error: --context must be at least " << (is_tts ? 1 : 32)
                << '\n';
      return 2;
    }
    ModelLoadLog load_log(subcommand, options.model);
    if (is_tts) {
      std::map<std::string, server::TtsVoicePreset> voice_presets;
      if (!BuildVoicePresets(options.voice_specs, options.voice_text_specs,
                             options.voice_lang_specs, &voice_presets,
                             &parse_err)) {
        std::cerr << "Error: " << parse_err << '\n';
        return 2;
      }
      try {
        tts = std::make_shared<server::TtsService>(server::TtsServiceOptions{
            .model_root = options.model,
            .native_context_tokens = options.context,
            .validate_model = true,
            .model_id = options.served_model_name,
            .voices = {},
            .voice_presets = std::move(voice_presets),
            .runner = {},
        });
      } catch (const std::exception& error) {
        std::cerr << "Error loading Qwen3-TTS: " << error.what() << '\n';
        return 1;
      }
      if (!tts->ready()) {
        std::cerr << "Error enabling Qwen3-TTS service: "
                  << tts->initialization_error() << '\n';
        return 1;
      }
      load_log.Complete(
          "model=" + tts->model_id() +
          " sessions=1 context_tokens=" + std::to_string(options.context));
    } else {
      try {
        asr = std::make_shared<server::AsrService>(server::AsrServiceOptions{
            .model_root = options.model,
            .native_context_tokens = options.context,
            .validate_model = true,
            .model_id = options.served_model_name,
            .runner = {},
        });
      } catch (const std::exception& error) {
        std::cerr << "Error loading Qwen3-ASR: " << error.what() << '\n';
        return 1;
      }
      if (!asr->ready()) {
        std::cerr << "Error enabling Qwen3-ASR service: "
                  << asr->initialization_error() << '\n';
        return 1;
      }
      load_log.Complete(
          "model=" + asr->model_id() +
          " sessions=1 context_tokens=" + std::to_string(options.context));
    }
  } else {
    // Default to LLM server
    std::string model;
    std::string served_model_name;
    std::string recipe_setting = "family";
    std::string npu_mode = "off";
    std::uint32_t max_context = 0;
    std::int64_t max_tokens = -1;
    sampling::SamplingConfig sampling_config;
    std::string reasoning_mode = "auto";
    std::string reasoning_effort = "auto";
    std::string think_when_stuck;
    std::string preserve_thinking = "auto";
    std::string chat_template_kwargs;
    std::int64_t reasoning_budget = -1;
    std::optional<std::string> reasoning_close_message;
    std::optional<std::string> reasoning_open_message;
    std::string companions_setting;
    std::string speculative_backend;
    std::string dflash_model_path;
    std::string draft_policy;
    std::string dspark_model_path;
    std::string mtp_model_path;
    std::string voice_dir;
    std::string vision_model_path;
    std::size_t draft_tokens = 7;
    std::size_t min_draft_tokens = 1;
    std::size_t draft_max_context = 0;
    std::size_t dspark_threshold = speculative::kDefaultDSparkThreshold;
    std::size_t prefill_chunk_tokens =
        server::kDefaultDecodeActivePrefillTokens;
    std::size_t max_pending_requests = 16;
    // Defaults to --max-pending after parsing unless supplied.
    std::size_t max_pending_requests_per_client = 0;
    std::uint64_t request_timeout_ms = 0;
    std::uint64_t stall_timeout_ms = 0;
    std::size_t max_output_bytes = server::kDefaultMaxOutputBytes;
    std::size_t max_buffered_output_bytes =
        server::kDefaultMaxBufferedOutputBytes;
    std::size_t max_buffered_output_bytes_total =
        server::kDefaultMaxBufferedOutputBytesTotal;
    std::size_t cache_ram_bytes = 0;
    std::size_t cache_floor_bytes =
        server::TextRunnerRamCacheOptions::kAutomaticFloorBytes;
    std::string cache_disk_directory = "auto";
    std::size_t cache_disk_bytes =
        server::TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
    std::size_t cache_disk_staging_bytes = 0;
    std::uint32_t cache_disk_expire_days = server::kCacheDiskExpireDays;
    bool log_progress = false;
    bool accept_any_model_name = false;
    std::string stream_interval = "token";
    bool no_warmup = false;
    bool strict_warmup = false;
    bool prompt_lookup = false;
    bool no_prompt_lookup = false;
    std::string trace_path;

    superroc::cli::ArgParser llm_parser(
        "superroc serve llm",
        "Start the OpenAI/Anthropic-compatible text LLM HTTP server.");
    llm_parser.AddOption("-m", "--model", "PATH",
                         "Path to GGUF model file (required)", "Model", &model);
    llm_parser.AddOption(
        "", "--voice-dir", "DIR",
        "MiniCPM-o voice files (speech beside the model, or off)", "Model",
        &voice_dir);
    llm_parser.AddOption("", "--mmproj", "PATH",
                         "BF16 vision sidecar; some models find it beside the "
                         "model, off: start without images",
                         "Model", &vision_model_path);
    llm_parser.AddOption("", "--served-model-name", "ID",
                         "Model identifier exposed by the OpenAI API", "Model",
                         &served_model_name);
    llm_parser.AddOption(
        "-c", "--context", "N",
        "Context tokens per session (default: 0 = model native context)",
        "Model", &max_context);
    // NOTE (recipe): keep identical to the --recipe line in PrintServeHelp.
    llm_parser.AddOption(
        "", "--recipe", "family|tuned|auto|PATH|off",
        "Engine switches for the model: family (the built-in "
        "exact switches of its family), tuned (those plus "
        "the family's quality-gated ones), auto (also load "
        "NAME.recipe.json or superroc-recipe.json beside -m), a recipe file "
        "path, or off (default: family, for a file whose "
        "storage layout the switches were checked with; "
        "tuned, for a model that passed with them, see "
        "docs/recipes.md)",
        "Model", &recipe_setting);
    llm_parser.AddOption("", "--companions", "auto|off",
                         "Drafter and tower beside the model: auto (default "
                         "for loom-gguf:), off (default for a plain path)",
                         "Model", &companions_setting);
    llm_parser.AddOption(
        "", "--npu", "off|auto|on",
        "NPU prompt processing: off (default), auto for supported models, "
        "on also tries preview adapters. GPU fallback applies. "
        "Check /v1/models and docs/NPU.md",
        "Model", &npu_mode);
    llm_parser.AddOption(
        "-n", "--max-tokens", "N",
        "Default new-token limit (default: -1 = until EOS or context full)",
        "Sampling Defaults", &max_tokens);
    RegisterSamplingOptions(llm_parser, &sampling_config, "Sampling Defaults",
                            true, true);
    llm_parser.AddOption(
        "", "--think", "MODE",
        "Default reasoning mode: on, off, or auto (default: model)",
        "Reasoning Defaults", &reasoning_mode);
    llm_parser.AddOption(
        "", "--reasoning-effort", "LEVEL",
        "Default effort: auto, minimal, low, medium, high, xhigh, or max",
        "Reasoning Defaults", &reasoning_effort);
    llm_parser.AddOption(
        "", "--think-when-stuck", "[=LEVEL]",
        "Think after two failed commands (default off, bare flag uses low)",
        "Reasoning Defaults", &think_when_stuck);
    llm_parser.AddOption("", "--preserve-thinking", "MODE",
                         "Replay prior reasoning: on, off, or auto",
                         "Reasoning Defaults", &preserve_thinking);
    // Same JSON object as the fork's --chat-template-kwargs.
    llm_parser.AddOption(
        "", "--chat-template-kwargs", "JSON",
        "Default thinking settings by their template names: enable_thinking, "
        "reasoning_effort, reasoning_strength, thinking_budget, "
        "preserve_thinking",
        "Reasoning Defaults", &chat_template_kwargs);
    llm_parser.AddOption(
        "", "--reasoning-budget", "N",
        "Reasoning tokens before </think> is forced: -1 unlimited, 0 none "
        "(default: -1)",
        "Reasoning Defaults", &reasoning_budget);
    llm_parser.AddCustomOption(
        "", "--reasoning-close-message", "TEXT",
        "Words written in front of the forced </think> when the reasoning "
        "budget or loop guard fires; empty for none (default: the model's; "
        "wins over SUPERROC_REASONING_CLOSE_MESSAGE)",
        "Reasoning Defaults",
        [&](std::string_view, std::string_view value, std::string*) {
          reasoning_close_message = std::string(value);
          return true;
        });
    llm_parser.AddCustomOption(
        "", "--reasoning-open-message", "TEXT",
        "Words at the very beginning of every thought, for models whose prompt "
        "opens it (default: none; wins over SUPERROC_REASONING_OPEN_MESSAGE)",
        "Reasoning Defaults",
        [&](std::string_view, std::string_view value, std::string*) {
          reasoning_open_message = std::string(value);
          return true;
        });
    llm_parser.AddOption("", "--speculative", "MODE",
                         "HTTP draft backend: dspark, dflash2, dflash2+dspark, "
                         "dflash2+mtp, mtp, or off "
                         "(default: mtp when a dense Qwen model file carries "
                         "its own MTP block, otherwise off)",
                         "Speculative", &speculative_backend);
    llm_parser.AddOption("", "--dflash-model", "PATH",
                         "Path to the DFlash2 GGUF file", "Speculative",
                         &dflash_model_path);
    llm_parser.AddOption(
        "", "--draft-policy", "POLICY",
        "DFlash2 block length: fixed or adaptive (default: adaptive)",
        "Speculative", &draft_policy);
    llm_parser.AddOption("", "--dspark-model", "PATH",
                         "Path to DSpark GGUF file (DeepSeek V4 Flash "
                         "support model, or the Inkling 2 DSpark sidecar)",
                         "Speculative", &dspark_model_path);
    llm_parser.AddOption(
        "", "--dspark-threshold", "N",
        "Inkling 2 dflash2+dspark only. Use DSpark for rendered prompts of "
        "at least N tokens, otherwise DFlash2 (default: 2048)",
        "Speculative", &dspark_threshold);
    llm_parser.AddOption(
        "", "--mtp-model", "PATH",
        "Path to the Qwen MTP draft GGUF (Qwen3.8-Flash-Next: the "
        "mtp-...-shared-*.gguf sidecar)",
        "Speculative", &mtp_model_path);
    llm_parser.AddOption(
        "-d", "--draft-tokens", "N",
        "Maximum speculative draft tokens evaluated per step (default: 7)",
        "Speculative", &draft_tokens);

    llm_parser.AddOption("", "--min-draft-tokens", "N",
                         "Adaptive draft floor (default: 1)", "Speculative",
                         &min_draft_tokens);
    llm_parser.AddOption(
        "", "--stream-interval", "VALUE",
        "How many tokens a streamed message carries: token, step, "
        "end or N (default: token)",
        "Scheduling", &stream_interval);
    llm_parser.AddOption(
        "", "--draft-max-context", "N",
        "Stop drafting at this committed context; 0 = unlimited (default: 0)",
        "Speculative", &draft_max_context);
    llm_parser.AddFlag(
        "", "--prompt-lookup",
        "Copy draft tokens from the session's own text when it repeats; on "
        "by default beside a draft model (Qwen and Gemma 4 sessions)",
        "Speculative", &prompt_lookup);
    llm_parser.AddFlag("", "--no-prompt-lookup",
                       "Draft with the draft model only", "Speculative",
                       &no_prompt_lookup);
    llm_parser.AddOption(
        "", "--prefill-chunk", "N",
        "Maximum prompt tokens between active decode rounds (default: 512)",
        "Scheduling", &prefill_chunk_tokens);
    llm_parser.AddOption("", "--max-pending", "N",
                         "Maximum queued generation requests (default: 16)",
                         "Scheduling", &max_pending_requests);
    llm_parser.AddOption(
        "", "--max-pending-per-client", "N",
        "Maximum queued requests per client IP (default: --max-pending)",
        "Scheduling", &max_pending_requests_per_client);
    llm_parser.AddOption(
        "", "--request-timeout-ms", "MS",
        "Queue plus generation timeout; 0 disables it (default: 0)",
        "Scheduling", &request_timeout_ms);
    llm_parser.AddOption(
        "", "--stall-timeout-ms", "MS",
        "Exit as device_lost when generation makes no progress for this "
        "long; at least 60000, 0 disables it (default: 0)",
        "Scheduling", &stall_timeout_ms);
    llm_parser.AddOption(
        "", "--max-output-bytes", "N",
        "Maximum generated bytes per request (default: 1048576)", "Scheduling",
        &max_output_bytes);
    llm_parser.AddOption(
        "", "--max-buffered-output-bytes", "N",
        "Maximum queued stream bytes per request (default: 65536)",
        "Scheduling", &max_buffered_output_bytes);
    llm_parser.AddOption(
        "", "--max-buffered-output-total", "N",
        "Maximum queued stream bytes across requests (default: 262144)",
        "Scheduling", &max_buffered_output_bytes_total);
    llm_parser.AddOption(
        "", "--cache-ram-bytes", "N",
        "Retained RAM-cache byte budget (default: 0 = auto: half of free "
        "RAM, at most 32 GiB; explicit values may use free RAM minus 4 GiB). "
        "Flash-Next pins it about 1 GiB at a time as captures need it",
        "Cache", &cache_ram_bytes);
    llm_parser.AddOption(
        "", "--cache-floor-bytes", "N",
        "Host RAM the RAM cache always leaves free (default: auto: smaller "
        "of 20 GiB and MemTotal/6; 0 disables the floor). By default the last "
        "4 GiB stay with the system, even when the cache then keeps less",
        "Cache", &cache_floor_bytes);
    llm_parser.AddOption("", "--cache-disk", "DIR",
                         "Conversation cache on disk: auto (default: per-model "
                         "directory under the user cache dir, falls back to "
                         "RAM only with a warning), off, or DIR",
                         "Cache", &cache_disk_directory);
    llm_parser.AddOption(
        "", "--cache-disk-bytes", "N",
        "Retained disk-cache byte budget (default: with auto, room for 16 "
        "conversations of 24K tokens, 8 to 32 GiB, at most a quarter of the "
        "free space; with DIR, " +
            std::to_string(cache_disk_bytes) + ")",
        "Cache", &cache_disk_bytes);
    llm_parser.AddOption(
        "", "--cache-disk-expire-days", "N",
        "With --cache-disk auto: at the start, remove the conversations that "
        "other models and other route names left in the user cache dir and "
        "nobody used for N days, 0 = keep them (default: " +
            std::to_string(cache_disk_expire_days) + ")",
        "Cache", &cache_disk_expire_days);
    llm_parser.AddOption(
        "", "--cache-disk-staging-bytes", "N",
        "Flash-Next: pinned disk transfer buffer allocated at startup within "
        "the RAM ceiling, not a checkpoint size limit (default: 0 = 1 MiB). "
        "Other models: RAM limit for queued snapshots and each disk read "
        "(default: 0 = auto, at most the disk budget and 1/8 available RAM)",
        "Cache", &cache_disk_staging_bytes);
    llm_parser.AddFlag("", "--no-warmup",
                       "Skip the short generation run at load that takes the "
                       "first-use costs off the first request",
                       "Model", &no_warmup);
    llm_parser.AddFlag("", "--strict-warmup",
                       "Exit with an error when the warm-up generation fails, "
                       "so a model that cannot answer is never reported ready "
                       "(default: log a warning and serve)",
                       "Model", &strict_warmup);
    llm_parser.AddFlag("", "--log-progress",
                       "Log live prefill and decode progress (needs "
                       "--log-level=info or debug)",
                       "Logging", &log_progress);
    llm_parser.AddFlag("", "--accept-any-model-name",
                       "Accept any 'model' value in text requests (for "
                       "launchers that forward their own model name, like "
                       "llama-server)",
                       "Model", &accept_any_model_name);
    llm_parser.AddOption("", "--trace", "PATH", kTraceHelp, "Logging",
                         &trace_path);
    bool no_orchestrator = false;
    llm_parser.AddFlag(
        "", "--enable-subagents",
        "Accepted for compatibility; batch routes are on by default "
        "(see docs/API-SUBAGENTS.md, docs/ORCHESTRATOR.md)",
        "Subagents", &subagents.enabled);
    llm_parser.AddFlag("", "--no-orchestrator",
                       "Remove POST /v1/subagents and POST /v1/orchestrations",
                       "Subagents", &no_orchestrator);
    llm_parser.AddOption("", "--subagents-max-tasks", "N",
                         "Maximum tasks per subagent request (default: 16)",
                         "Subagents", &subagents.max_tasks);
    llm_parser.AddOption(
        "", "--subagents-max-concurrency", "N",
        "Maximum subagent tasks generating at once (default: 4)", "Subagents",
        &subagents.max_concurrency);
    llm_parser.AddOption(
        "", "--subagents-max-tokens-per-task", "N",
        "Per-task completion-token cap for subagents (default: 4096)",
        "Subagents", &subagents.max_completion_tokens_per_task);
    llm_parser.AddOption("", "--subagents-max-total-tokens", "N",
                         "Aggregate completion-token cap per subagent request "
                         "(default: 16384)",
                         "Subagents", &subagents.max_total_completion_tokens);

    add_server_options(llm_parser);
    // Recipe: merge before parsing so command-line-wins is decided on the raw
    // argv. The early pre-scan in main() already exported the env/files; the
    // setenv below is idempotent (overwrite=0) and the flags merge here.
    std::vector<std::string> recipe_owned;
    std::vector<std::string> bundle_owned;
    std::vector<const char*> recipe_argv(sub_args.begin(), sub_args.end());
    {
      std::vector<std::string> raw;
      raw.reserve(sub_args.size());
      for (const char* a : sub_args) {
        raw.emplace_back(a == nullptr ? "" : a);
      }
      const std::optional<std::string> raw_model =
          ScanRawOption(raw, {"-m", "--model"});
      const RecipeChoice recipe_choice = SettleAutoRecipe(
          ParseRecipeChoice(RecipeSetting(ScanRawOption(raw, {"--recipe"}))),
          raw_model);
      AppliedRecipe applied;
      if (recipe_choice.kind == RecipeKind::kFile) {
        std::string recipe_path = recipe_choice.file;
        if (recipe_path == "auto") {
          if (!raw_model.has_value() || raw_model->empty()) {
            std::cerr << "Error: [recipe] --recipe auto needs --model <PATH>\n";
            return 2;
          }
          recipe_path = AutoRecipePathFor(*raw_model);
        }
        const auto known_flag = [&](std::string_view name, bool* takes_value,
                                    std::string* canonical) {
          const ArgParser::Option* option = llm_parser.FindOption(name);
          if (option == nullptr) {
            return false;
          }
          if (takes_value != nullptr) {
            *takes_value = !option->is_flag;
          }
          if (canonical != nullptr) {
            *canonical = option->long_name.empty() ? option->short_name
                                                   : option->long_name;
          }
          return true;
        };
        RecipeSpec spec;
        std::string recipe_err;
        if (!ParseRecipeFile(recipe_path, &spec, &recipe_err)) {
          std::cerr << "Error: " << recipe_err << "\n";
          return 2;
        }
        if (!FindRecipeDrafter(&spec, &recipe_err)) {
          std::cerr << "Error: " << recipe_err << "\n";
          return 2;
        }
        std::string eff_model = raw_model.value_or("");
        if (eff_model.empty()) {
          eff_model = ScanRawOption(spec.args, {"-m", "--model"}).value_or("");
        }
        if (!ValidateRecipeForModel(spec, eff_model, known_flag, &recipe_err)) {
          std::cerr << "Error: " << recipe_err << "\n";
          return 2;
        }
        // The pre-scan normally applied these already; print what it did so
        // the startup lines say applied vs kept truthfully.
        applied.active = true;
        applied.file = spec.file;
        std::vector<std::string> env_log =
            TakePrescanLog(spec.file, &applied.env, &applied.files);
        if (env_log.empty()) {
          env_log = ApplyRecipeEnv(spec, &applied.env, &applied.files);
        }
        for (const std::string& line : env_log) {
          std::cerr << line << "\n";
        }
        RecipeMerge merged = MergeRecipeArgs(spec, raw, known_flag);
        if (!merged.error.empty()) {
          std::cerr << "Error: " << merged.error << "\n";
          return 2;
        }
        for (const std::string& line : merged.log) {
          std::cerr << line << "\n";
        }
        // The /props record holds only what took effect: the tokens actually
        // appended, and the env/files keys actually set (not kept).
        applied.args = merged.extra;
        applied.ignored = spec.ignored;
        std::map<std::string, std::string> brought = spec.file_args;
        if (spec.drafter.has_value() && !spec.drafter_path.empty()) {
          brought[spec.drafter->option] = spec.drafter_path;
        }
        for (const auto& kv : brought) {
          for (std::size_t i = 0; i + 1 < merged.extra.size(); ++i) {
            if (merged.extra[i] == kv.first &&
                merged.extra[i + 1] == kv.second) {
              applied.file_args[kv.first] = kv.second;
              break;
            }
          }
        }
        recipe_owned = std::move(merged.extra);
        for (const std::string& tok : recipe_owned) {
          recipe_argv.push_back(tok.c_str());
        }
      }
      // Built-in family switches (every --recipe value but off). The
      // pre-scan in main() normally exported them already, after the recipe
      // file and before the first engine read; a caller that reached here
      // without it gets them now.
      if (recipe_choice.kind != RecipeKind::kOff && raw_model.has_value() &&
          !raw_model->empty()) {
        std::optional<FamilyPrescan> family = TakeFamilyPrescan(*raw_model);
        if (!family.has_value()) {
          family = RunFamilyRecipe(*raw_model, recipe_choice);
        }
        if (family.has_value()) {
          for (const std::string& line : family->log) {
            std::cerr << line << "\n";
          }
          applied.family_active = true;
          applied.family_arch = family->arch;
          applied.family_tuned = family->tuned;
          applied.family_env = std::move(family->applied);
          applied.family_layout_id = LayoutIdText(family->layout_id);
          applied.family_layout_checked = family->layout_checked;
          applied.family_held = family->held;
        }
      }
      SetAppliedRecipe(std::move(applied));
    }
    // Bundle: after the recipe merge and before parsing. A loom-gguf:
    // package loads its target plus the bundled drafter and tower by
    // default; a plain path loads the target alone unless asked.
    {
      std::vector<std::string> brow;
      brow.reserve(recipe_argv.size());
      for (const char* a : recipe_argv) {
        brow.emplace_back(a == nullptr ? "" : a);
      }
      const std::optional<std::string> bundle_model =
          ScanRawOption(brow, {"-m", "--model"});
      if (bundle_model.has_value() && !bundle_model->empty()) {
        const std::optional<std::string> companions_opt =
            ScanRawOption(brow, {"--companions"});
        std::string bundle_err;
        const bool bundle_auto =
            BundleCompanionsAuto(*bundle_model, companions_opt, &bundle_err);
        if (!bundle_err.empty()) {
          std::cerr << "Error: " << bundle_err << "\n";
          return 2;
        }
        std::string find_err;
        Bundle bundle = FindBundle(*bundle_model, &find_err);
        if (!find_err.empty()) {
          std::cerr << "[bundle] " << BundleCleanText(find_err) << "\n";
        } else {
          const bool has_drafter = ScanRawPresent(
              brow, {"--speculative", "--dflash-model", "--dspark-model",
                     "--mtp-model", "-d", "--draft-tokens"});
          const bool has_tower = ScanRawPresent(brow, {"--mmproj"});
          const Bundle full = bundle;
          FilterBundleForUserFlags(&bundle, has_drafter, has_tower);
          if (!bundle_auto) {
            if (!has_drafter &&
                (!full.mtp_model.empty() || !full.dflash_model.empty() ||
                 !full.dspark_model.empty())) {
              const std::string hint = BundleHint(full);
              if (!hint.empty())
                std::cerr << "[bundle] " << BundleCleanText(hint) << "\n";
            }
          } else {
            std::string target_path = BundleTargetPath(*bundle_model);
            if (target_path.empty())
              target_path = *bundle_model;
            std::cerr << "[bundle] target " << BundleCleanText(target_path)
                      << "\n";
            if (!bundle.mtp_model.empty() && !bundle.dflash_model.empty()) {
              std::cerr << "[bundle] drafter "
                        << BundleCleanText(bundle.dflash_model) << "\n";
              std::cerr << "[bundle] drafter "
                        << BundleCleanText(bundle.mtp_model) << "\n";
            } else if (!bundle.mtp_model.empty())
              std::cerr << "[bundle] drafter "
                        << BundleCleanText(bundle.mtp_model) << "\n";
            else if (!bundle.dflash_model.empty())
              std::cerr << "[bundle] drafter "
                        << BundleCleanText(bundle.dflash_model) << "\n";
            else if (!bundle.dspark_model.empty())
              std::cerr << "[bundle] drafter "
                        << BundleCleanText(bundle.dspark_model) << "\n";
            else
              std::cerr << "[bundle] drafter none\n";
            if (!bundle.mmproj.empty())
              std::cerr << "[bundle] tower " << BundleCleanText(bundle.mmproj)
                        << "\n";
            else
              std::cerr << "[bundle] tower none\n";
            for (const std::string& note : bundle.notes) {
              std::cerr << "[bundle] " << BundleCleanText(note) << "\n";
            }
            if (!bundle.mtp_model.empty() && !bundle.dflash_model.empty()) {
              bundle_owned.push_back("--speculative");
              bundle_owned.push_back("dflash2+mtp");
              bundle_owned.push_back("--dflash-model");
              bundle_owned.push_back(bundle.dflash_model);
              bundle_owned.push_back("--mtp-model");
              bundle_owned.push_back(bundle.mtp_model);
            } else if (!bundle.mtp_model.empty()) {
              bundle_owned.push_back("--speculative");
              bundle_owned.push_back("mtp");
              bundle_owned.push_back("--mtp-model");
              bundle_owned.push_back(bundle.mtp_model);
            } else if (!bundle.dflash_model.empty()) {
              bundle_owned.push_back("--speculative");
              bundle_owned.push_back("dflash2");
              bundle_owned.push_back("--dflash-model");
              bundle_owned.push_back(bundle.dflash_model);
            } else if (!bundle.dspark_model.empty()) {
              bundle_owned.push_back("--speculative");
              bundle_owned.push_back("dspark");
              bundle_owned.push_back("--dspark-model");
              bundle_owned.push_back(bundle.dspark_model);
            }
            if (!bundle.mmproj.empty()) {
              bundle_owned.push_back("--mmproj");
              bundle_owned.push_back(bundle.mmproj);
            }
            for (const std::string& tok : bundle_owned) {
              recipe_argv.push_back(tok.c_str());
            }
          }
        }
      }
    }
    server::stuck::NormalizeArgs(llm_parser, recipe_argv);
    if (!llm_parser.Parse(recipe_argv, &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintServeHelp("superroc", "llm");
      return 2;
    }
    if (llm_parser.IsHelpRequested()) {
      PrintServeHelp("superroc", "llm");
      return 0;
    }
    if (!llm_parser.WasSupplied("--max-pending-per-client")) {
      max_pending_requests_per_client = max_pending_requests;
    }
    server::SetAcceptAnyModelName(accept_any_model_name);
    const auto stream_tokens = server::ParseStreamInterval(stream_interval);
    if (!stream_tokens) {
      std::cerr << "Error: --stream-interval must be token, step, end or a "
                   "whole number of at least 1\n";
      return 2;
    }
    server::DefaultStreamInterval() = *stream_tokens;
    // Read when the model loads. Without --npu, SUPERROC_NPU keeps its value.
    if (llm_parser.WasSupplied("--npu")) {
      if (npu_mode != "off" && npu_mode != "auto" && npu_mode != "on") {
        std::cerr << "Error: --npu must be off, auto or on\n";
        return 2;
      }
      ::setenv("SUPERROC_NPU", npu_mode.c_str(), 1);
    }
    if (::getenv("SUPERROC_NPU_DIR") == nullptr) {
      std::error_code ec;
      const std::filesystem::path programs =
          std::filesystem::read_symlink("/proc/self/exe", ec).parent_path() /
          "npu-programs";
      if (std::filesystem::is_directory(programs, ec)) {
        ::setenv("SUPERROC_NPU_DIR", programs.c_str(), 1);
      }
    }
    if (!prepare_server_options()) {
      return 2;
    }
    // Progress lines are INFO-tier. Under a quieter threshold `--log-progress`
    // would be accepted and then silently discarded, so reject the combination
    // instead of ignoring an option the caller asked for.
    if (log_progress && !server::Logger::Enabled(server::LogLevel::kInfo)) {
      std::cerr << "Error: --log-progress needs --log-level=info or "
                   "--log-level=debug\n";
      return 2;
    }
    // Opened before the model loads, so an unwritable path fails at once
    // instead of after the weights are resident.
    if (!trace_path.empty()) {
      if (const auto error = server::Trace::Open(trace_path)) {
        std::cerr << "Error: cannot open --trace file '" << trace_path
                  << "': " << *error << "\n";
        return 2;
      }
      server::Logger::Warn("trace",
                           "event=trace_enabled path=" + trace_path +
                               " content=prompts,generated_text,replies");
    }
    if (no_orchestrator) {
      subagents.enabled = false;
    }
    if (subagents.max_tasks == 0 || subagents.max_concurrency == 0 ||
        subagents.max_completion_tokens_per_task == 0 ||
        subagents.max_total_completion_tokens == 0 ||
        subagents.timeout.count() <= 0 || subagents.max_best_of == 0 ||
        subagents.max_best_of > 4) {
      std::cerr << "Error: subagent limits must be positive\n";
      return 2;
    }
    if (subagents.enabled) {
      server::Logger::Info(
          "serve",
          "event=subagents_enabled max_tasks=" +
              std::to_string(subagents.max_tasks) +
              " max_concurrency=" + std::to_string(subagents.max_concurrency) +
              " max_tokens_per_task=" +
              std::to_string(subagents.max_completion_tokens_per_task) +
              " max_total_tokens=" +
              std::to_string(subagents.max_total_completion_tokens));
    }
    sampling::SamplingConfig validated_sampling;
    const bool sampling_valid = !server::ParseSamplingConfig(
        json::Value::object(), sampling_config, &validated_sampling);
    if (max_tokens < -1 || max_tokens == 0 ||
        max_tokens > std::numeric_limits<std::uint32_t>::max() ||
        prefill_chunk_tokens == 0 || max_pending_requests == 0 ||
        max_pending_requests_per_client == 0 ||
        max_pending_requests_per_client > max_pending_requests ||
        max_output_bytes == 0 || max_buffered_output_bytes == 0 ||
        max_buffered_output_bytes_total == 0 ||
        (!cache_disk_directory.empty() && cache_disk_directory != "auto" &&
         cache_disk_directory != "off" && cache_disk_bytes == 0) ||
        request_timeout_ms > static_cast<std::uint64_t>(
                                 std::chrono::milliseconds::max().count()) ||
        stall_timeout_ms > static_cast<std::uint64_t>(
                               std::chrono::milliseconds::max().count()) ||
        (stall_timeout_ms != 0 && stall_timeout_ms < kMinStallTimeoutMs) ||
        !sampling_valid) {
      std::cerr << "Error: sampling and scheduling limits are invalid\n";
      return 2;
    }
    if (draft_tokens == 0 || min_draft_tokens == 0 ||
        min_draft_tokens > draft_tokens ||
        draft_tokens > std::numeric_limits<std::uint32_t>::max() ||
        draft_max_context > std::numeric_limits<std::uint32_t>::max()) {
      std::cerr << "Error: speculative draft limits are invalid\n";
      return 2;
    }
    // The flags win over the variables.
    if (!reasoning_close_message)
      if (const char* text =
              ::superroc::core::GetEnv("SUPERROC_REASONING_CLOSE_MESSAGE"))
        reasoning_close_message = text;
    if (!reasoning_open_message)
      if (const char* text =
              ::superroc::core::GetEnv("SUPERROC_REASONING_OPEN_MESSAGE"))
        reasoning_open_message = text;
    std::vector<std::string> reasoning_notes;
    const auto* decider =
        ::superroc::core::GetEnv("SUPERROC_REASONING_DECIDER");
    auto reasoning_defaults =
        ResolveReasoningFlags({.think = reasoning_mode,
                               .effort = reasoning_effort,
                               .preserve = preserve_thinking,
                               .budget = reasoning_budget,
                               .close_message = reasoning_close_message,
                               .open_message = reasoning_open_message,
                               .decider = decider ? decider : "",
                               .template_kwargs = chat_template_kwargs},
                              &reasoning_notes, &parse_err);
    if (!llm_parser.WasSupplied("--think-when-stuck")) {
      const auto* level = ::superroc::core::GetEnv("SUPERROC_THINK_WHEN_STUCK");
      think_when_stuck = level ? level : "off";
    }
    if (!reasoning_defaults.has_value() ||
        !server::stuck::Configure(think_when_stuck, &*reasoning_defaults,
                                  &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      return 2;
    }
    for (const std::string& note : reasoning_notes)
      server::Logger::Warn("reasoning", note);

    server::TextSpeculativeConfig speculative_config;
    if (speculative_backend.empty() && !dspark_model_path.empty()) {
      speculative_backend = "dspark";
    }
    // A drafter file the mode never reads is otherwise silent: one line says
    // which --speculative would read it. After the recipe merge above, so
    // recipe files count; "off" stays silent. This covers `serve` and
    // `serve llm`: both spellings reach this branch.
    if (const std::string unused =
            UnusedDrafterNote(speculative_backend, dflash_model_path,
                              dspark_model_path, mtp_model_path);
        !unused.empty()) {
      std::cerr << unused << "\n";
    }
    // No speculative option and no draft file: the backend may use an MTP
    // block the model file carries.
    speculative_config.automatic = speculative_backend.empty() &&
                                   dflash_model_path.empty() &&
                                   mtp_model_path.empty();
    if (speculative_backend.empty() || speculative_backend == "off") {
      speculative_config.backend = server::TextSpeculativeBackend::kDisabled;
    } else if (speculative_backend == "dflash2") {
      speculative_config.backend = server::TextSpeculativeBackend::kDFlash;
    } else if (speculative_backend == "dspark") {
      speculative_config.backend = server::TextSpeculativeBackend::kDSpark;
    } else if (speculative_backend == "mtp") {
      speculative_config.backend = server::TextSpeculativeBackend::kMtp;
    } else if (speculative_backend == "dflash2+dspark") {
      speculative_config.backend =
          server::TextSpeculativeBackend::kDFlash2DSpark;
    } else if (speculative_backend == "dflash2+mtp") {
      speculative_config.backend = server::TextSpeculativeBackend::kDFlash2Mtp;
    } else {
      std::cerr << "Error: speculative backend '" << speculative_backend
                << "' is not supported by the HTTP server\n";
      return 2;
    }
    const bool ink_dual = speculative_config.backend ==
                          server::TextSpeculativeBackend::kDFlash2DSpark;
    if (!ink_dual && llm_parser.WasSupplied("--dspark-threshold")) {
      std::cerr << "Error: --dspark-threshold requires --speculative "
                   "dflash2+dspark\n";
      return 2;
    }
    // The disk tier (--cache-disk): "auto" (the default) resolves to a
    // per-model directory under the user cache dir and falls back to RAM
    // only with a warning when it cannot be used; an explicit directory
    // keeps the strict behaviour; "off" disables the tier. Resolved once,
    // before any family-specific refusal can see the config.
    const bool cache_disk_explicit_dir = !cache_disk_directory.empty() &&
                                         cache_disk_directory != "auto" &&
                                         cache_disk_directory != "off";
    const char* cache_disk_xdg = std::getenv("XDG_CACHE_HOME");
    const char* cache_disk_home = std::getenv("HOME");
    server::CacheDiskAutoResult cache_disk = server::ResolveCacheDisk(
        server::CacheDiskAutoInput{
            .arg = cache_disk_directory,
            .model_id = !served_model_name.empty()
                            ? served_model_name
                            : std::filesystem::path(model).stem().string(),
            .xdg_cache_home = cache_disk_xdg != nullptr
                                  ? std::optional<std::string>(cache_disk_xdg)
                                  : std::nullopt,
            .home = cache_disk_home != nullptr
                        ? std::optional<std::string>(cache_disk_home)
                        : std::nullopt,
            .requested_bytes = cache_disk_bytes,
            .bytes_supplied = llm_parser.WasSupplied("--cache-disk-bytes"),
            .expire_days = cache_disk_expire_days},
        server::ProbeCacheDiskDirectory);
    const bool cache_disk_active = cache_disk.enabled;
    if (cache_disk.enabled)
      cache_disk_use = std::move(cache_disk.use);
    if (llm_parser.WasSupplied("--cache-disk-expire-days") &&
        cache_disk_expire_days != 0 && !cache_disk.automatic) {
      server::Logger::Warn(
          "cache",
          "event=option_ignored option=--cache-disk-expire-days "
          "reason=needs_automatic_directory");
    }
    if (cache_disk.pruned.directories != 0) {
      server::Logger::Info(
          "cache", "event=cache_disk_expired directories=" +
                       std::to_string(cache_disk.pruned.directories) +
                       " bytes=" + std::to_string(cache_disk.pruned.bytes) +
                       " idle_days=" + std::to_string(cache_disk_expire_days));
    }
    // Set when the requested setup has no disk tier: the automatic tier then
    // warns and stays in RAM instead of failing the load.
    bool cache_disk_ram_only_family = false;
    server::Logger::Info(
        "cache", "event=cache_disk_configured mode=" +
                     std::string(cache_disk.automatic
                                     ? "auto"
                                     : (cache_disk.enabled ? "dir" : "off")) +
                     " dir=" + cache_disk.directory +
                     // Without a given budget event=cache_disk_sized follows
                     // the load.
                     (cache_disk.room_bytes
                          ? " bytes=from_model room_bytes=" +
                                std::to_string(*cache_disk.room_bytes)
                          : " bytes=" + std::to_string(cache_disk.bytes)) +
                     " reason=" + cache_disk.reason);
    if (cache_disk.automatic && !cache_disk.enabled) {
      server::Logger::Warn(
          "cache",
          "event=cache_disk_auto action=ram_only reason=" + cache_disk.reason +
              (cache_disk.floor_bytes != 0
                   ? " free_bytes=" + std::to_string(cache_disk.free_bytes) +
                         " keep_free_bytes=" +
                         std::to_string(cache_disk.floor_bytes) +
                         " other_models_bytes=" +
                         std::to_string(cache_disk.others_bytes)
                   : "") +
              " dir=" + cache_disk.directory);
    }
    if (ink_dual) {
      if (dspark_threshold == 0 ||
          dspark_threshold > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr
            << "Error: --dspark-threshold must be a positive 32-bit integer\n";
        return 2;
      }
      if (dflash_model_path.empty() || dspark_model_path.empty() ||
          dflash_model_path == dspark_model_path || !mtp_model_path.empty()) {
        std::cerr << "Error: dflash2+dspark requires distinct --dflash-model "
                     "and --dspark-model paths and no --mtp-model\n";
        return 2;
      }
      if ((prompt_lookup && !no_prompt_lookup) || cache_disk_explicit_dir) {
        std::cerr << "Error: dflash2+dspark does not support --prompt-lookup "
                     "or --cache-disk\n";
        return 2;
      }
      if (cache_disk_active && cache_disk.automatic) {
        // This setup has no disk tier: an automatic --cache-disk warns and
        // continues in RAM; nothing is stored either way.
        server::Logger::Warn(
            "cache",
            "event=cache_disk_auto action=ram_only reason=no_disk_tier "
            "family=dflash2+dspark dir=" +
                cache_disk.directory);
        cache_disk_ram_only_family = true;
      }
      speculative_config.dspark_threshold =
          static_cast<std::uint32_t>(dspark_threshold);
    }
    try {
      if (!draft_policy.empty() && !ink_dual &&
          speculative_config.backend !=
              server::TextSpeculativeBackend::kDFlash &&
          speculative_config.backend !=
              server::TextSpeculativeBackend::kDFlash2Mtp)
        throw std::invalid_argument("--draft-policy requires DFlash2");
      speculative_config.dflash_policy =
          speculative::ParseDFlashDraftPolicy(draft_policy);
    } catch (const std::invalid_argument& exception) {
      std::cerr << "Error: " << exception.what() << '\n';
      return 2;
    }
    if ((ink_dual ||
         speculative_config.backend ==
             server::TextSpeculativeBackend::kDFlash ||
         speculative_config.backend ==
             server::TextSpeculativeBackend::kDFlash2Mtp) &&
        (dflash_model_path.empty() || min_draft_tokens != 1)) {
      std::cerr << "Error: DFlash2 requires --dflash-model and "
                   "--min-draft-tokens 1; bound blocks with --draft-tokens\n";
      return 2;
    }
    speculative_config.draft_model_path =
        speculative_config.backend == server::TextSpeculativeBackend::kDSpark
            ? dspark_model_path
        : speculative_config.backend == server::TextSpeculativeBackend::kMtp
            ? mtp_model_path
            : dflash_model_path;
    speculative_config.second_draft_model_path =
        ink_dual ? dspark_model_path
        : speculative_config.backend ==
                server::TextSpeculativeBackend::kDFlash2Mtp
            ? mtp_model_path
            : std::string{};
    speculative_config.max_draft_tokens =
        static_cast<std::uint32_t>(draft_tokens);
    if (speculative_config.backend ==
            server::TextSpeculativeBackend::kDFlash2Mtp &&
        !llm_parser.WasSupplied("--draft-tokens")) {
      speculative_config.max_draft_tokens = 5;
    }
    speculative_config.default_draft_tokens =
        !llm_parser.WasSupplied("--draft-tokens");
    speculative_config.min_draft_tokens =
        static_cast<std::uint32_t>(min_draft_tokens);
    speculative_config.draft_max_context =
        static_cast<std::uint32_t>(draft_max_context);
    // The off switch also turns off what a recipe asks for.
    speculative_config.prompt_lookup = prompt_lookup && !no_prompt_lookup;
    speculative_config.default_prompt_lookup =
        !prompt_lookup && !no_prompt_lookup;
    // SUPERROC_G4_DRAFT_AUTO=1 (gemma4 only): both drafters, per-request
    // DFlash2 -> MTP switch in the runner. Exactly "1" turns it on; anything
    // else leaves it off. With --speculative dflash2 the MTP sidecar is
    // required up front so the failure is a startup error, not a load one.
    {
      const char* draft_auto = std::getenv("SUPERROC_G4_DRAFT_AUTO");
      speculative_config.draft_auto =
          draft_auto != nullptr && std::string_view(draft_auto) == "1";
      if (speculative_config.draft_auto &&
          speculative_config.backend ==
              server::TextSpeculativeBackend::kDFlash) {
        if (mtp_model_path.empty()) {
          std::cerr << "Error: SUPERROC_G4_DRAFT_AUTO=1 needs both "
                       "--mtp-model and --dflash-model\n";
          return 2;
        }
        speculative_config.auto_mtp_model_path = mtp_model_path;
      }
    }
    if (model.empty()) {
      std::cerr << "Error: --model <PATH> is required\n";
      return 2;
    }
    try {
      // Fail fast on a malformed guard setting instead of failing the first
      // reasoning request; the parsed periods are read once and reused.
      (void)server::SharedReasoningLoopGuardPeriods();
      (void)server::SharedReasoningAnswerRule();
    } catch (const std::exception& error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 2;
    }
    // A thought log that cannot be written never keeps the server from
    // starting.
    if (const char* path = ::superroc::core::GetEnv("SUPERROC_THINK_LOG");
        path != nullptr && *path != '\0') {
      if (const auto reason = server::ThoughtLog::Open(path))
        server::Logger::Warn("think_log",
                             "event=think_log_unavailable reason=" + *reason);
      else
        server::Logger::Info("think_log",
                             "event=think_log_open: thoughts and answers of "
                             "all conversations are written to it");
    }
    std::string err;
    ModelLoadLog load_log("text", model);
    std::optional<RuntimePinWatch> pin_watch(std::in_place);
    backend = std::make_shared<server::InferenceBackend>();
    // The disk snapshot tier is walked during load, which can take minutes.
    // Answer 503 `Loading model` on the port meanwhile, as llama-server does,
    // so supervisors see a loading server rather than a refused connection.
    server::LoadingResponder loading(host, port);
    const bool load_ok = backend->load(
        model, &err, max_context,
        session_count == kSessionsNotGiven ? 0 : session_count,
        server::TextPrefillPolicy{
            .decode_active_tokens = prefill_chunk_tokens,
        },
        server::TextSchedulerPolicy{
            .max_pending_requests = max_pending_requests,
            .max_pending_requests_per_client = max_pending_requests_per_client,
            .max_output_bytes_per_request = max_output_bytes,
            .max_buffered_output_bytes_per_request = max_buffered_output_bytes,
            .max_buffered_output_bytes_total = max_buffered_output_bytes_total,
            .request_timeout =
                std::chrono::milliseconds{
                    static_cast<std::chrono::milliseconds::rep>(
                        request_timeout_ms)},
            .stall_timeout =
                std::chrono::milliseconds{
                    static_cast<std::chrono::milliseconds::rep>(
                        stall_timeout_ms)},
            .log_progress = log_progress,
        },
        speculative_config,
        server::TextDiskCacheConfig{
            .directory = (cache_disk_active && !cache_disk_ram_only_family)
                             ? std::filesystem::path(cache_disk.directory)
                             : std::filesystem::path{},
            .capacity_bytes = (cache_disk_active && !cache_disk_ram_only_family)
                                  ? cache_disk.bytes
                                  : cache_disk_bytes,
            .staging_capacity_bytes = cache_disk_staging_bytes,
            .model_artifact_fingerprint = {},
            .automatic = cache_disk_active && cache_disk.automatic &&
                         !cache_disk_ram_only_family,
            .automatic_room_bytes = cache_disk.room_bytes,
        },
        vision_model_path,
        server::TextRunnerRamCacheOptions{.capacity_bytes = cache_ram_bytes,
                                          .floor_bytes = cache_floor_bytes},
        voice_dir);
    loading.stop();
    if (!load_ok) {
      std::cerr << "Error loading model '" << model << "': " << err << "\n";
      if (!bundle_owned.empty()) {
        std::string flag = "--companions";
        for (const std::string& tok : bundle_owned) {
          if (tok == "--mtp-model" || tok == "--dflash-model" ||
              tok == "--mmproj") {
            flag = tok;
            break;
          }
        }
        std::cerr << "[bundle] " << flag
                  << " from --companions auto rejected at load; "
                     "--companions off loads the model alone\n";
      }
      return 1;
    }
    PinRuntimeMemory("load");
    backend->set_model_id(served_model_name);
    // As `superroc --version` prints it; CMake defines both for this target.
    backend->set_served_artifact(
        model, SUPERROC_RELEASE_VERSION " (" SUPERROC_REVISION ")");
    backend->set_sampling_defaults(
        max_tokens < 0 ? 0 : static_cast<std::size_t>(max_tokens),
        sampling_config, SamplingOptionsSupplied(llm_parser));
    backend->set_reasoning_defaults(*reasoning_defaults);
    if (!server::stuck::Validate(backend->reasoning_defaults(), &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      return 2;
    }
    server::ChatRequest default_request;
    ApplyReasoningDefaults(backend->reasoning_defaults(),
                           &default_request.reasoning);
    if (const auto note = ThinkingNote(default_request.reasoning);
        !note.empty())
      server::Logger::Warn("reasoning", "server flags: " + note);
    // Build (and log) the reasoning word-ban token set and closing message
    // before serving, so process start carries the per-word token counts.
    backend->WarmReasoningCaches();
    signals.emplace();
    if (!no_warmup) {
      // A signal ends the warm-up behind the pass that runs, not inside it.
      const server::ShutdownSignals::Watch watch;
      const auto asked_to_stop = [] {
        return server::ShutdownSignals::Requested() != 0;
      };
      // The first request after a load otherwise pays for kernel code, decode
      // graphs, draft buffers and fresh scratch pages.
      constexpr std::size_t kWarmupTokens = 24;
      const auto warmup_start = std::chrono::steady_clock::now();
      // The short generation runs once, and a failure is tried once more: a
      // first pass can fail for a reason a second pass clears.
      int warmup_failures = 0;
      std::string warmup_reason;
      bool warmup_stopped = false;
      bool warmup_device_lost = false;
      const auto run_warmup = [&]() {
        try {
          const std::size_t generated =
              backend->warm_up(kWarmupTokens, asked_to_stop);
          if (generated != 0) {
            server::Logger::Info(
                "loader",
                "event=warmup generated_tokens=" + std::to_string(generated) +
                    " elapsed_ms=" +
                    std::to_string(
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - warmup_start)
                            .count()));
          }
          return true;
        } catch (const std::exception& exception) {
          ++warmup_failures;
          const char* what = exception.what();
          warmup_reason = what != nullptr ? what : "";
          warmup_stopped = asked_to_stop();
          warmup_device_lost = backend->device_lost();
          return false;
        }
      };
      bool warmup_ok = run_warmup();
      while (!warmup_ok &&
             server::RetryWarmup(warmup_failures, strict_warmup, warmup_stopped,
                                 warmup_device_lost)) {
        server::Logger::Warn(
            "loader", std::string("event=warmup_retry ") + warmup_reason);
        warmup_ok = run_warmup();
      }
      if (!warmup_ok) {
        if (strict_warmup) {
          server::Logger::Error(
              "loader",
              std::string("event=warmup_failed strict=1 ") + warmup_reason);
          return 1;
        }
        // A signal ends the warm-up behind the pass that runs, not inside it,
        // and a lost device keeps its own path.
        if (warmup_stopped || warmup_device_lost) {
          server::Logger::Warn(
              "loader", std::string("event=warmup_failed ") + warmup_reason);
        } else {
          // The model loaded but cannot answer: say so at the start.
          server::Logger::Error(
              "loader", std::string("event=warmup_failed ") + warmup_reason);
          std::cerr << server::WarmupRefusal(warmup_reason) << "\n";
          return 1;
        }
      }
      // Long prompts as well, for families whose first long prompts pay for the
      // wide prompt passes or the drafter's conditioning. SUPERROC_WARMUP=0
      // leaves only these out; a list such as 1024,4200 gives their lengths,
      // for any family.
      std::vector<std::size_t> lengths;
      const char* asked = ::superroc::core::GetEnv("SUPERROC_WARMUP");
      if (asked != nullptr) {
        std::string_view rest(asked);
        while (!rest.empty()) {
          std::size_t length = 0;
          const auto [next, status] =
              std::from_chars(rest.data(), rest.data() + rest.size(), length);
          if (status != std::errc{})
            break;
          if (length > 1)
            lengths.push_back(length);
          rest.remove_prefix(
              std::min<std::size_t>(rest.size(), next - rest.data() + 1));
        }
      }
      if (asked == nullptr || std::string_view(asked) != "0") {
        const auto long_start = std::chrono::steady_clock::now();
        try {
          const std::size_t read =
              backend->warm_up_long(std::move(lengths), asked_to_stop);
          if (read != 0) {
            server::Logger::Info(
                "loader",
                "event=warmup_long prompt_tokens=" + std::to_string(read) +
                    " elapsed_ms=" +
                    std::to_string(
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - long_start)
                            .count()));
          }
        } catch (const std::exception& exception) {
          server::Logger::Warn(
              "loader",
              std::string("event=warmup_long_failed ") + exception.what());
        }
      }
    }
    if (const int signal = server::ShutdownSignals::Requested(); signal != 0) {
      server::Logger::Info("server", "event=shutdown_requested signal=" +
                                         std::to_string(signal) +
                                         " during=warmup");
      // Releasing model state on a lost device crashes.
      if (backend->device_lost())
        ::_exit(kDeviceLostExitStatus);
      return 0;
    }
    // The first generation loads kernels the load itself did not need; one
    // last pass covers them.
    pin_watch.reset();
    PinRuntimeMemory("ready");
    const auto effective_sampling =
        backend->sampling_defaults().Resolve(default_request.reasoning.enabled);
    std::ostringstream sampling_log;
    sampling_log << "event=defaults thinking="
                 << backend->thinking_status(default_request)
                 << " temperature=" << effective_sampling.temperature
                 << " top_k=" << effective_sampling.top_k
                 << " top_p=" << effective_sampling.top_p
                 << " min_p=" << effective_sampling.min_p
                 << " min_keep=" << effective_sampling.min_keep
                 << " seed=" << effective_sampling.seed
                 << " repeat_penalty=" << effective_sampling.repeat_penalty
                 << " repeat_last_n=" << effective_sampling.repeat_last_n
                 << " frequency_penalty="
                 << effective_sampling.frequency_penalty
                 << " presence_penalty=" << effective_sampling.presence_penalty;
    server::Logger::Info("sampling", sampling_log.str());
    // With no speculative option the backend may have picked the model
    // file's own MTP block; its status says so.
    const bool automatic_mtp = speculative_config.backend ==
                                   server::TextSpeculativeBackend::kDisabled &&
                               backend->speculative_status().starts_with("mtp");
    const char* speculation =
        speculative_config.backend == server::TextSpeculativeBackend::kDFlash
            ? "dflash2"
        : speculative_config.backend == server::TextSpeculativeBackend::kDSpark
            ? "dspark"
        : speculative_config.backend == server::TextSpeculativeBackend::kMtp
            ? "mtp"
        : speculative_config.backend ==
                server::TextSpeculativeBackend::kDFlash2Mtp
            ? "dflash2+mtp"
        : ink_dual      ? "dflash2+dspark"
        : automatic_mtp ? "mtp-auto"
                        : "off";
    load_log.Complete(
        "model=" + backend->model_id() +
        " sessions=" + std::to_string(backend->session_count()) +
        " context_tokens=" + std::to_string(backend->max_context()) +
        " speculative=" + speculation + " draft_limit=" +
        std::to_string(backend->speculative_draft_limit() != 0
                           ? backend->speculative_draft_limit()
                           : speculative_config.max_draft_tokens) +
        " disk_cache=" +
        ((cache_disk_active && !cache_disk_ram_only_family) ? "enabled"
                                                            : "off"));
  }

  // The profile at the start; it can change while the server runs.
  const auto power_profile = diagnostics::LinuxSysfs().QueryPowerProfile();
  server::Logger::Info("serve", "event=power_profile profile=" + power_profile);
  if (const auto advice = diagnostics::PowerProfileAdvice(power_profile);
      !advice.empty())
    server::Logger::Info("serve", advice);

  // One line when the KFD CWSR rule fails: the GPU can hang under concurrent
  // wavefront pressure until the sysfs topology reports the expected sizes.
  if (const auto environment = server::CollectServerEnvironment();
      !environment.cwsr_ok) {
    server::Logger::Warn(
        "serve",
        "KFD CWSR check failed (gpu_arch=" + environment.gpu_arch +
            " kernel=" + environment.kernel +
            "); if the GPU hangs under load, verify the CWSR sysfs properties");
  }

  // run() joins every request thread, so no hook call outlives it.
  std::atomic<bool> device_lost{false};
  // Warn when a non-loopback listener has no API key.
  if (host != "127.0.0.1" && host != "localhost" && host != "::1" &&
      api_key.empty()) {
    std::string cors_note;
    if (cors_origin == "*") {
      cors_note = " (CORS allows any origin)";
    } else if (!cors_origin.empty()) {
      cors_note = " (CORS allows origin " + cors_origin + ")";
    }
    server::Logger::Warn(
        "serve", "listening on " + host + ":" + std::to_string(port) +
                     " without --api-key; any client that can reach this port "
                     "can use the model" +
                     cors_note);
  }
  server::HttpServer server(
      host, port, backend, video_jobs, tts, asr,
      server::HttpServerOptions{
          .max_request_body_bytes = max_request_body_bytes,
          .max_connections = max_connections,
          .api_key = std::move(api_key),
          .cors_origin = std::move(cors_origin),
          .allowed_hosts = std::move(allowed_hosts),
          .on_device_lost =
              [&device_lost] {
                device_lost.store(true);
                ShutdownAfterDeviceLoss();
              },
          .subagents = subagents,
          .loom_handler = std::move(loom_handler),
      },
      images);
  std::string err;
  if (!server.start(&err)) {
    std::cerr << "Error starting HTTP server: " << err << "\n";
    return 1;
  }
  // Releasing model state on a lost device crashes; the kernel reclaims it.
  // The backend is checked as well: an external SIGTERM can stop the server
  // after the scheduler records the loss but before a request fires the hook.
  const auto exit_if_device_lost = [&device_lost, &backend] {
    if (device_lost.load() || (backend != nullptr && backend->device_lost())) {
      ::_exit(kDeviceLostExitStatus);
    }
  };
  if (!signals)
    signals.emplace();
  try {
    if (backend)
      backend->preload_voices();
    server.run(/*handle_signals=*/true);
  } catch (...) {
    exit_if_device_lost();
    throw;
  }
  exit_if_device_lost();
  if (backend != nullptr)
    server::Logger::Info("server",
                         "event=shutdown_finishing another SIGINT or SIGTERM "
                         "ends the process at once, also while conversations "
                         "are written to the disk");
  return 0;
}

}  // namespace superroc::cli
