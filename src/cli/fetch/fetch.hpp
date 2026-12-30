#ifndef SUPERROC_CLI_FETCH_FETCH_HPP_
#define SUPERROC_CLI_FETCH_FETCH_HPP_

#include <span>

namespace superroc::cli {

/// `superroc fetch loom:OWNER/PAGE[@REVISION] [--preset NAME] [--dir DIR]
/// [--yes]`: the page's model.json and tokenizer.json plus the weight,
/// drafter and picture files of one text preset, from huggingface.co into a
/// local package folder. Never fetches the page's program, gen or *.loom
/// files.
int RunFetch(std::span<const char* const> args);

}  // namespace superroc::cli

#endif  // SUPERROC_CLI_FETCH_FETCH_HPP_
