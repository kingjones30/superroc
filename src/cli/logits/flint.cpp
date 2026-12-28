#include "src/cli/logits/executor_rows.hpp"

namespace superroc::cli {

std::unique_ptr<RowSource> OpenFlint(const std::string& model,
                                     std::uint32_t context,
                                     std::string* error) {
  return logits::OpenExecutorRows(model, context, logits::FamilyRows::kFlint,
                                  error);
}

}  // namespace superroc::cli
