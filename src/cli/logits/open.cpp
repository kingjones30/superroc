#include <string>

#include "src/cli/logits/rows.hpp"

namespace superroc::cli {

std::unique_ptr<RowSource> OpenQwen4(const std::string& model,
                                     std::uint32_t context, std::string* error);
std::unique_ptr<RowSource> OpenGlimmer(const std::string& model,
                                       std::uint32_t context,
                                       std::string* error);
std::unique_ptr<RowSource> OpenFlint(const std::string& model,
                                     std::uint32_t context, std::string* error);
std::unique_ptr<RowSource> OpenInkling2(const std::string& model,
                                        std::uint32_t context,
                                        std::string* error);
std::unique_ptr<RowSource> OpenQwen35(const std::string& model,
                                      std::uint32_t context,
                                      std::string* error);
std::unique_ptr<RowSource> OpenNemoChonk(const std::string& model,
                                         std::uint32_t context,
                                         std::string* error);
std::unique_ptr<RowSource> OpenGemma4(const std::string& model,
                                      std::uint32_t context,
                                      std::string* error);
std::unique_ptr<RowSource> OpenLfm2(const std::string& model,
                                    std::uint32_t context, std::string* error);

std::unique_ptr<RowSource> OpenRowSource(const std::string& model,
                                         const std::string& arch,
                                         std::uint32_t context,
                                         std::string* error) {
  if (arch == "qwen4exp") {
    return OpenQwen4(model, context, error);
  }
  if (arch == "muse-glimmer") {
    return OpenGlimmer(model, context, error);
  }
  if (arch == "flint") {
    return OpenFlint(model, context, error);
  }
  if (arch == "inkling2_loop") {
    return OpenInkling2(model, context, error);
  }
  if (arch == "qwen35" || arch == "qwen35moe") {
    return OpenQwen35(model, context, error);
  }
  if (arch == "nemochonk") {
    return OpenNemoChonk(model, context, error);
  }
  if (arch == "lfm2") {
    return OpenLfm2(model, context, error);
  }
  if (arch == "gemma4") {
    return OpenGemma4(model, context, error);
  }
  *error = "logits does not support this model family";
  return nullptr;
}

}  // namespace superroc::cli
