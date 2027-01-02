#include "src/cli/serve/team.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#include "src/core/json.hpp"
#include "src/core/reasoning_fields.hpp"

namespace superroc::server::team {
namespace {

constexpr std::size_t kMaxTaskIdBytes = 128;
constexpr std::size_t kMaxDelegateTasks = 8;

std::vector<std::string> FindPlaceholders(const std::string& text) {
  std::vector<std::string> ids;
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t open = text.find("{{", pos);
    if (open == std::string::npos)
      break;
    const std::size_t close = text.find("}}", open + 2);
    if (close == std::string::npos)
      break;
    std::string inner = text.substr(open + 2, close - (open + 2));
    if (!inner.empty()) {
      if (const std::size_t dot = inner.find('.'); dot != std::string::npos)
        inner = inner.substr(0, dot);
      if (!inner.empty())
        ids.push_back(inner);
    }
    pos = close + 2;
  }
  return ids;
}

bool ReadPositiveSize(const json::Value& owner, const char* field,
                      std::optional<std::size_t>* output, std::string* error) {
  const json::Value* value = owner.find(field);
  if (value == nullptr || value->is_null())
    return true;
  const double number = value->is_number() ? value->as_double() : 0.0;
  if (!value->is_number() || !std::isfinite(number) ||
      std::floor(number) != number || number < 1.0 ||
      number > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
    *error = "'" + std::string(field) + "' must be a positive integer";
    return false;
  }
  *output = value->as_size();
  return true;
}

}  // namespace

bool StripTeamSuffix(std::string* model) {
  constexpr std::string_view kSuffix = ":team";
  if (model == nullptr)
    return false;
  if (model->size() < kSuffix.size() ||
      model->compare(model->size() - kSuffix.size(), kSuffix.size(), kSuffix) !=
          0)
    return false;
  model->erase(model->size() - kSuffix.size());
  return true;
}

tokenization::ChatTool DelegateTool() {
  tokenization::ChatTool tool;
  tool.name = "delegate";
  tool.description =
      "Run several independent subtasks in parallel with workers that "
      "already have this whole conversation. Use it when the work splits "
      "into parts that do not depend on each other. Each worker returns "
      "text only. You combine the results.";
  tool.parameters_json =
      R"({"type":"object","required":["tasks"],"properties":{"tasks":{"type":"array","minItems":1,"maxItems":8,"items":{"type":"object","required":["id","prompt"],"properties":{"id":{"type":"string"},"prompt":{"type":"string"},"depends_on":{"type":"array","items":{"type":"string"}},"context":{"type":"string","enum":["conversation","none"],"default":"conversation"},"max_tokens":{"type":"integer","minimum":1}}}}}})";
  json::Value definition = json::Value::object();
  definition["type"] = "function";
  json::Value function = json::Value::object();
  function["name"] = "delegate";
  function["description"] = tool.description;
  function["parameters"] = json::parse(tool.parameters_json);
  definition["function"] = std::move(function);
  tool.definition_json = definition.dump();
  return tool;
}

bool ParseDelegateArguments(const std::string& arguments_json,
                            const SubagentOptions& options,
                            std::vector<TeamTask>* out, std::string* error) {
  if (out == nullptr || error == nullptr)
    return false;
  out->clear();
  json::Value args;
  try {
    args = json::parse(arguments_json);
  } catch (const std::exception& e) {
    *error = e.what();
    return false;
  }
  if (!args.is_object()) {
    *error = "arguments must be an object";
    return false;
  }
  for (const auto& [field, unused] : args.members()) {
    (void)unused;
    if (field != "tasks") {
      *error = "request field '" + field + "' is not supported";
      return false;
    }
  }
  const json::Value* tasks = args.find("tasks");
  if (tasks == nullptr || !tasks->is_array() || tasks->empty()) {
    *error = "'tasks' must be a non-empty array";
    return false;
  }
  const std::size_t limit = std::min(kMaxDelegateTasks, options.max_tasks);
  if (tasks->size() > limit) {
    *error = "'tasks' exceeds the limit of " + std::to_string(limit) +
             " per request";
    return false;
  }
  std::vector<TeamTask> parsed;
  parsed.reserve(tasks->size());
  std::unordered_set<std::string> seen;
  for (const auto& item : tasks->items()) {
    if (!item.is_object()) {
      *error = "each task must be an object";
      return false;
    }
    for (const auto& [field, unused] : item.members()) {
      (void)unused;
      if (field != "id" && field != "prompt" && field != "depends_on" &&
          field != "context" && field != "max_tokens") {
        *error = "task field '" + field + "' is not supported";
        return false;
      }
    }
    const json::Value* id = item.find("id");
    if (id == nullptr || !id->is_string()) {
      *error = "task 'id' must be a string";
      return false;
    }
    if (id->str().empty() || id->str().size() > kMaxTaskIdBytes) {
      *error = "each task requires an 'id' string of 1 to " +
               std::to_string(kMaxTaskIdBytes) + " bytes";
      return false;
    }
    for (const unsigned char c : id->str()) {
      if (c < 0x20 || c == 0x7f) {
        *error = "task 'id' must not contain control characters";
        return false;
      }
    }
    if (!seen.insert(id->str()).second) {
      *error = "duplicate task id '" + id->str() + "'";
      return false;
    }
    const json::Value* prompt = item.find("prompt");
    if (prompt == nullptr || !prompt->is_string() || prompt->str().empty()) {
      *error = "task '" + id->str() + "' requires a non-empty 'prompt' string";
      return false;
    }
    if (prompt->str().size() > options.max_task_prompt_bytes) {
      *error = "task '" + id->str() + "' prompt exceeds the limit of " +
               std::to_string(options.max_task_prompt_bytes) + " bytes";
      return false;
    }
    TeamTask task;
    task.id = id->str();
    task.prompt = prompt->str();
    if (const json::Value* depends = item.find("depends_on");
        depends != nullptr && !depends->is_null()) {
      if (!depends->is_array()) {
        *error = "task '" + task.id + "' 'depends_on' must be an array";
        return false;
      }
      for (const auto& dep : depends->items()) {
        if (!dep.is_string() || dep.str().empty()) {
          *error =
              "task '" + task.id + "' 'depends_on' entries must be strings";
          return false;
        }
        task.depends_on.push_back(dep.str());
      }
    }
    if (const json::Value* context = item.find("context");
        context != nullptr && !context->is_null()) {
      if (!context->is_string() ||
          (context->str() != "conversation" && context->str() != "none")) {
        *error = "task '" + task.id +
                 "' 'context' must be \"conversation\" or \"none\"";
        return false;
      }
      task.context = context->str() == "none"
                         ? TeamTask::Context::kNone
                         : TeamTask::Context::kConversation;
    }
    std::optional<std::size_t> task_max;
    std::string number_error;
    if (!ReadPositiveSize(item, "max_tokens", &task_max, &number_error)) {
      *error = number_error;
      return false;
    }
    // The model does not know the limits: a wish above the limit of one task
    // gets that limit.
    task.max_tokens =
        std::min(task_max.value_or(0), options.max_completion_tokens_per_task);
    parsed.push_back(std::move(task));
  }
  std::unordered_map<std::string, std::size_t> index_of;
  for (std::size_t i = 0; i < parsed.size(); ++i)
    index_of[parsed[i].id] = i;
  // A part whose text names another one waits for it, said or not. Other braces
  // are text.
  for (auto& task : parsed)
    for (const auto& ref : FindPlaceholders(task.prompt))
      if (index_of.contains(ref) &&
          std::ranges::find(task.depends_on, ref) == task.depends_on.end())
        task.depends_on.push_back(ref);
  for (const auto& task : parsed) {
    for (const auto& dep : task.depends_on) {
      if (!index_of.contains(dep)) {
        *error = "unknown dependency '" + dep + "'";
        return false;
      }
      if (dep == task.id) {
        *error = "task '" + task.id + "' depends on itself";
        return false;
      }
    }
  }
  {
    std::vector<int> color(parsed.size(), 0);
    std::vector<std::size_t> stack;
    std::string cycle_names;
    std::function<bool(std::size_t)> visit = [&](std::size_t node) -> bool {
      color[node] = 1;
      stack.push_back(node);
      for (const auto& dep : parsed[node].depends_on) {
        const std::size_t next = index_of[dep];
        if (color[next] == 1) {
          cycle_names.clear();
          bool in_cycle = false;
          for (const std::size_t member : stack) {
            if (member == next)
              in_cycle = true;
            if (in_cycle) {
              if (!cycle_names.empty())
                cycle_names += ",";
              cycle_names += parsed[member].id;
            }
          }
          if (!cycle_names.empty())
            cycle_names += ",";
          cycle_names += parsed[next].id;
          return true;
        }
        if (color[next] == 0 && visit(next))
          return true;
      }
      stack.pop_back();
      color[node] = 2;
      return false;
    };
    for (std::size_t i = 0; i < parsed.size(); ++i) {
      if (color[i] == 0 && visit(i)) {
        *error = "dependency cycle: " + cycle_names;
        return false;
      }
    }
  }
  // Parts without a limit share the total. Limits that do not fit together are
  // all shared out: an error would cost the lead a whole turn.
  const std::vector<int> runs(parsed.size(), 1);
  std::vector<std::size_t> limits;
  for (const auto& task : parsed)
    limits.push_back(task.max_tokens);
  if (!orchestration::ShareTokenBudget(options.max_total_completion_tokens,
                                       options.max_completion_tokens_per_task,
                                       runs, &limits)) {
    limits.assign(parsed.size(), 0);
    if (!orchestration::ShareTokenBudget(options.max_total_completion_tokens,
                                         options.max_completion_tokens_per_task,
                                         runs, &limits)) {
      *error = "the token limits of the tasks do not fit into " +
               std::to_string(options.max_total_completion_tokens) +
               " tokens together";
      return false;
    }
  }
  for (std::size_t i = 0; i < parsed.size(); ++i)
    parsed[i].effective_max_tokens = limits[i];
  *out = std::move(parsed);
  return true;
}

namespace {
std::string WorkerPrompt(const TeamTask& task) {
  return "You are a worker. Do only this part and reply with the result. Do "
         "not call tools.\n\nPart " +
         task.id + ":\n" + task.prompt;
}
}  // namespace

void SetTurnBudget(ChatRequest* request, std::size_t length) {
  request->output_budget = length;
  auto& reasoning = request->reasoning;
  // A required JSON format may already have kept half of the reply. Remember
  // that shorter limit before the server budget is restored.
  const bool keep_format_half =
      request->response_format && reasoning.budget_tokens.has_value();
  const std::size_t format_half =
      keep_format_half ? *reasoning.budget_tokens : 0;
  // The lead may have reserved room for a different reply length.
  if (reasoning.answer_reserve) {
    // Made for the length of the whole reply, not of a step.
    reasoning.budget_tokens.reset();
    reasoning.budget_from_server = false;
    reasoning.answer_reserve = false;
  }
  if (reasoning.budget_from_server && reasoning.shortened_from) {
    reasoning.budget_tokens = reasoning.shortened_from;
    reasoning.shortened_from.reset();
  }
  LeaveRoomForAnswer(length, &reasoning);
  // Keep the smaller of the restored limit and the half left for the format.
  if (keep_format_half && reasoning.budget_tokens &&
      *reasoning.budget_tokens > format_half) {
    if (!reasoning.shortened_from)
      reasoning.shortened_from = reasoning.budget_tokens;
    reasoning.budget_tokens = format_half;
  }
}

ChatRequest WorkerRequest(const ChatRequest& lead, const TeamTask& task) {
  ChatRequest worker;
  if (task.context == TeamTask::Context::kNone) {
    tokenization::ChatMessage message(tokenization::ChatRole::kUser,
                                      WorkerPrompt(task));
    worker.messages.push_back(std::move(message));
    worker.tools.clear();
    worker.tool_choice = ChatRequest::ToolChoice::kNone;
    worker.tool_namespaces.clear();
    worker.forced_tool_name.clear();
    worker.client_id = lead.client_id;
    worker.reasoning = lead.reasoning;
    worker.add_vision_id = lead.add_vision_id;
    worker.cache_prompt = lead.cache_prompt;
  } else {
    worker = lead;
    tokenization::ChatMessage message(tokenization::ChatRole::kUser,
                                      WorkerPrompt(task));
    worker.messages.push_back(std::move(message));
  }
  worker.subagent = true;
  worker.team = false;
  worker.stop_sequences.clear();
  worker.response_format.reset();
  worker.response_format_description.clear();
  worker.constrained_tools = false;
  worker.return_progress = false;
  SetTurnBudget(&worker, task.effective_max_tokens);
  return worker;
}

std::string DelegateResult(const orchestration::Result& result) {
  json::Value out = json::Value::object();
  json::Value results = json::Value::array();
  for (const auto& entry : result.results) {
    json::Value item = json::Value::object();
    const std::string id = entry.member_str("id");
    const std::string status = entry.member_str("status");
    item["id"] = id;
    item["status"] = status;
    if (status == "completed") {
      std::string content = entry.member_str("content");
      const std::size_t marker = content.find(kWantsToolMarkerPrefix);
      if (marker != std::string::npos) {
        const std::size_t payload_begin =
            marker + kWantsToolMarkerPrefix.size();
        const std::size_t end =
            content.find(kWantsToolMarkerSuffix, payload_begin);
        if (end != std::string::npos) {
          const std::string payload =
              content.substr(payload_begin, end - payload_begin);
          item["content"] = content.substr(0, marker);
          try {
            item["wants_tool"] = json::parse(payload);
          } catch (...) {
            item["content"] = content;
          }
        } else {
          item["content"] = content;
        }
      } else {
        item["content"] = std::move(content);
      }
    } else {
      const json::Value* err = entry.find("error");
      std::string message = "generation failed";
      if (err != nullptr && err->is_object())
        message = err->member_str("message", message);
      else if (err != nullptr && err->is_string())
        message = err->str();
      item["error"] = std::move(message);
    }
    results.push_back(std::move(item));
  }
  out["results"] = std::move(results);
  return out.dump();
}

}  // namespace superroc::server::team
