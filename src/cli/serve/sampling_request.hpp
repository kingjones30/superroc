#ifndef SUPERROC_SERVER_SAMPLING_REQUEST_HPP_
#define SUPERROC_SERVER_SAMPLING_REQUEST_HPP_

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/sampling.hpp"

namespace superroc::server {

struct SamplingRequestError {
  std::string message;
  std::string code;
};

namespace detail {

inline constexpr std::int64_t kMaxExactJsonInteger = INT64_C(9007199254740991);
inline constexpr std::size_t kMaxSamplingWindow =
    std::numeric_limits<std::uint32_t>::max();

inline std::string SamplingErrorCode(std::string_view field) {
  std::string code = "invalid_";
  code.append(field);
  for (char& character : code) {
    if (character == '-') {
      character = '_';
    }
  }
  return code;
}

inline std::optional<SamplingRequestError> ReadSamplingFloat(
    const json::Value& body, std::string_view field, float* output,
    bool nullable = false) {
  const json::Value* value = body.find(std::string(field));
  if (value == nullptr || (nullable && value->is_null())) {
    return std::nullopt;
  }
  if (!value->is_number() || !std::isfinite(value->as_double()) ||
      value->as_double() <
          -static_cast<double>(std::numeric_limits<float>::max()) ||
      value->as_double() >
          static_cast<double>(std::numeric_limits<float>::max())) {
    return SamplingRequestError{
        .message = "'" + std::string(field) + "' must be a finite number",
        .code = SamplingErrorCode(field),
    };
  }
  *output = static_cast<float>(value->as_double());
  return std::nullopt;
}

template<typename Integer>
inline std::optional<SamplingRequestError> ReadSamplingInteger(
    const json::Value& body, std::string_view field, Integer minimum,
    Integer maximum, Integer* output, bool nullable = false) {
  const json::Value* value = body.find(std::string(field));
  if (value == nullptr || (nullable && value->is_null())) {
    return std::nullopt;
  }
  const double number = value->is_number() ? value->as_double() : 0.0;
  if (!value->is_number() || !std::isfinite(number) ||
      std::floor(number) != number || number < static_cast<double>(minimum) ||
      number > static_cast<double>(maximum)) {
    return SamplingRequestError{
        .message = "'" + std::string(field) + "' must be an integer between " +
                   std::to_string(minimum) + " and " + std::to_string(maximum),
        .code = SamplingErrorCode(field),
    };
  }
  *output = static_cast<Integer>(number);
  return std::nullopt;
}

/// How a sampler field this server does not implement is judged:
/// not such a field, a value that leaves the sampler off, a value that turns
/// it on, or a value of the wrong type.
enum class OffSampler { kOther, kOff, kOn, kWrongType };

/// Clients send these fields with their "off" value on every request, so an
/// off value (or null) is accepted and ignored; only an on value is refused.
/// Each sampler is switched by one field and the others only tune it, so
/// every field is judged alone, whatever its place in the body.
inline OffSampler CheckOffSampler(std::string_view field,
                                  const json::Value& value) {
  if (field == "dry_sequence_breakers") {
    if (value.is_null()) {
      return OffSampler::kOff;
    }
    if (!value.is_array()) {
      return OffSampler::kWrongType;
    }
    for (const json::Value& item : value.items()) {
      if (!item.is_string()) {
        return OffSampler::kWrongType;
      }
    }
    return OffSampler::kOff;
  }
  // A sampler is off when its switch is not positive, or (typical, tail
  // free) when it is 1 or more. DRY is off only at 0: a negative multiplier
  // would still change the distribution.
  const bool off_unless_positive =
      field == "mirostat" || field == "dynatemp_range" ||
      field == "top_n_sigma" || field == "xtc_probability";
  const bool off_from_one = field == "typical_p" || field == "tfs_z";
  const bool off_at_zero = field == "dry_multiplier";
  const bool any_number = field == "mirostat_eta" || field == "mirostat_tau" ||
                          field == "dynatemp_exponent" ||
                          field == "xtc_threshold" || field == "dry_base" ||
                          field == "dry_allowed_length" ||
                          field == "dry_penalty_last_n";
  if (!off_unless_positive && !off_from_one && !off_at_zero && !any_number) {
    return OffSampler::kOther;
  }
  if (value.is_null()) {
    return OffSampler::kOff;
  }
  if (!value.is_number()) {
    return OffSampler::kWrongType;
  }
  const double number = value.as_double();
  if ((off_unless_positive && number > 0.0) || (off_from_one && number < 1.0) ||
      (off_at_zero && number != 0.0)) {
    return OffSampler::kOn;
  }
  return OffSampler::kOff;
}

/// `logit_bias`: token ids as strings, each with a number from -100 to 100
/// that is added to the token's logit. Values of 0 and an empty object ask for
/// nothing.
inline std::optional<SamplingRequestError> ReadLogitBias(
    const json::Value& body, std::shared_ptr<const sampling::LogitBias>* bias) {
  const json::Value* value = body.find("logit_bias");
  if (value == nullptr || value->is_null()) {
    return std::nullopt;
  }
  const auto refuse = [](std::string message) {
    return SamplingRequestError{
        .message = "'logit_bias' " + std::move(message),
        .code = "invalid_logit_bias",
    };
  };
  if (!value->is_object()) {
    return refuse("must be an object of token ids, each with a number");
  }
  auto read = std::make_shared<sampling::LogitBias>();
  for (const auto& [key, amount] : value->members()) {
    sampling::TokenId token = 0;
    const auto end = key.data() + key.size();
    const auto [stop, error] = std::from_chars(key.data(), end, token);
    if (error != std::errc{} || stop != end) {
      return refuse("has the key '" + key +
                    "', which is not a token id: ask /tokenize for the ids "
                    "of a text");
    }
    const double number = amount.is_number() ? amount.as_double() : 0.0;
    if (!amount.is_number() || !(number >= -100.0 && number <= 100.0)) {
      return refuse("must hold numbers from -100 to 100");
    }
    if (number != 0.0) {
      read->entries.emplace_back(token, static_cast<float>(number));
    }
  }
  std::ranges::sort(read->entries);
  const auto same = std::ranges::adjacent_find(
      read->entries, {}, &std::pair<sampling::TokenId, float>::first);
  if (same != read->entries.end()) {
    return refuse("names token " + std::to_string(same->first) + " twice");
  }
  if (!read->entries.empty()) {
    *bias = std::move(read);
  }
  return std::nullopt;
}

}  // namespace detail

/// Reads all shared sampling controls, using defaults for omitted fields.
inline std::optional<SamplingRequestError> ParseSamplingConfig(
    const json::Value& body, const sampling::SamplingConfig& defaults,
    sampling::SamplingConfig* output) {
  if (output == nullptr) {
    return SamplingRequestError{
        .message = "sampling output must not be null",
        .code = "invalid_sampling",
    };
  }
  *output = defaults;

  // These controls alter proposal/target probabilities. Reject unsupported
  // spellings instead of accepting a request with a different distribution.
  for (const auto& [field, value] : body.members()) {
    const detail::OffSampler off_sampler =
        detail::CheckOffSampler(field, value);
    if (off_sampler == detail::OffSampler::kOff) {
      continue;
    }
    if (off_sampler == detail::OffSampler::kWrongType) {
      return SamplingRequestError{
          .message = "'" + field + "' must be " +
                     (field == "dry_sequence_breakers" ? "an array of strings"
                                                       : "a number"),
          .code = "invalid_sampling",
      };
    }
    const bool draft_control = field.starts_with("draft_") ||
                               field.ends_with("_draft") || field == "draft" ||
                               field == "speculative";
    if (draft_control || field == "samplers" || field == "typical_p" ||
        field == "tfs_z" || field == "mirostat" || field == "mirostat_eta" ||
        field == "mirostat_tau" || field == "dynatemp_range" ||
        field == "dynatemp_exponent" || field.starts_with("xtc_") ||
        field.starts_with("dry_") || field == "top_n_sigma") {
      return SamplingRequestError{
          .message = "request field '" + field + "' is not supported",
          .code = "unsupported_sampling",
      };
    }
  }

  if (auto error = detail::ReadSamplingFloat(body, "temperature",
                                             &output->temperature, true)) {
    return error;
  }
  if (auto error = detail::ReadSamplingInteger(
          body, "top_k", std::int32_t{0},
          std::numeric_limits<std::int32_t>::max(), &output->top_k)) {
    return error;
  }
  if (auto error =
          detail::ReadSamplingFloat(body, "top_p", &output->top_p, true)) {
    return error;
  }
  if (auto error = detail::ReadSamplingFloat(body, "min_p", &output->min_p)) {
    return error;
  }
  if (auto error = detail::ReadSamplingInteger(body, "min_keep", std::size_t{0},
                                               detail::kMaxSamplingWindow,
                                               &output->min_keep)) {
    return error;
  }
  if (auto error = detail::ReadSamplingInteger(body, "seed", std::int64_t{-1},
                                               detail::kMaxExactJsonInteger,
                                               &output->seed, true)) {
    return error;
  }
  if (auto error = detail::ReadSamplingFloat(body, "repeat_penalty",
                                             &output->repeat_penalty)) {
    return error;
  }
  if (auto error = detail::ReadSamplingInteger(
          body, "repeat_last_n", std::size_t{0}, detail::kMaxSamplingWindow,
          &output->repeat_last_n)) {
    return error;
  }
  if (auto error = detail::ReadSamplingFloat(
          body, "frequency_penalty", &output->frequency_penalty, true)) {
    return error;
  }
  if (auto error = detail::ReadSamplingFloat(body, "presence_penalty",
                                             &output->presence_penalty, true)) {
    return error;
  }
  if (auto error = detail::ReadLogitBias(body, &output->logit_bias)) {
    return error;
  }

  // Check the original JSON number, not the narrowed float: 1.00000001 must
  // not round into the permitted top-p range. Native sampler controls may
  // be broader; these bounds implement the public API contract.
  for (const auto& [field, minimum, maximum] :
       {std::tuple{"temperature", 0.0, 2.0},
        {"top_p", 0.0, 1.0},
        {"min_p", 0.0, 1.0},
        {"frequency_penalty", -2.0, 2.0},
        {"presence_penalty", -2.0, 2.0}}) {
    const auto* value = body.find(field);
    if (value && value->is_number() &&
        (value->as_double() < minimum || value->as_double() > maximum)) {
      return SamplingRequestError{
          .message = "'" + std::string(field) + "' must be between " +
                     std::to_string(minimum) + " and " +
                     std::to_string(maximum),
          .code = detail::SamplingErrorCode(field),
      };
    }
  }

  try {
    output->Validate();
  } catch (const std::invalid_argument& exception) {
    return SamplingRequestError{
        .message = exception.what(),
        .code = "invalid_sampling",
    };
  }
  if (output->temperature > 2.0F) {
    return SamplingRequestError{
        .message = "'temperature' must be between 0 and 2",
        .code = "invalid_temperature",
    };
  }
  for (const auto& [field, value] :
       {std::pair{"frequency_penalty", output->frequency_penalty},
        std::pair{"presence_penalty", output->presence_penalty}}) {
    if (value < -2.0F || value > 2.0F) {
      return SamplingRequestError{
          .message = "'" + std::string(field) + "' must be between -2 and 2",
          .code = detail::SamplingErrorCode(field),
      };
    }
  }
  return std::nullopt;
}

}  // namespace superroc::server

#endif  // SUPERROC_SERVER_SAMPLING_REQUEST_HPP_
