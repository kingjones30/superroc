#include "src/cli/logits/executor_rows.hpp"

namespace superroc::cli {

std::unique_ptr<RowSource> OpenInkling2(const std::string& model,
                                        std::uint32_t context,
                                        std::string* error) {
  return logits::OpenExecutorRows(model, context, logits::FamilyRows::kInkling2,
                                  error);
}

}  // namespace superroc::cli
