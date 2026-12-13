// North Mini Code chat render dump.
// Usage: north_render <cases.json>
// cases.json is an array of {messages, tools?, enable_thinking?,
// add_generation_prompt?}. For each case, stdout is a decimal byte count,
// a newline, then that many exact rendered bytes (no extra newline).

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "src/core/json.hpp"
#include "src/models/north/north_chat.hpp"

namespace {

superroc::tokenization::ChatRole ParseRole(std::string_view role) {
  using superroc::tokenization::ChatRole;
  if (role == "system") {
    return ChatRole::kSystem;
  }
  if (role == "developer") {
    return ChatRole::kDeveloper;
  }
  if (role == "user") {
    return ChatRole::kUser;
  }
  if (role == "assistant") {
    return ChatRole::kAssistant;
  }
  if (role == "tool") {
    return ChatRole::kTool;
  }
  throw std::runtime_error("unknown role: " + std::string(role));
}

void AddArguments(superroc::tokenization::ChatMessage::ToolCall& call,
                  const superroc::json::Value& args) {
  if (!args.is_object()) {
    throw std::runtime_error("tool arguments must be an object");
  }
  for (const auto& member : args.members()) {
    superroc::tokenization::ChatMessage::ToolArgument arg;
    arg.name = member.first;
    if (member.second.is_string()) {
      arg.is_string = true;
      arg.value = member.second.str();
    } else {
      arg.is_string = false;
      arg.value = member.second.tojson();
    }
    call.arguments.push_back(std::move(arg));
  }
}

void AddToolCalls(superroc::tokenization::ChatMessage& message,
                  const superroc::json::Value& calls) {
  if (!calls.is_array()) {
    throw std::runtime_error("tool_calls must be an array");
  }
  for (const superroc::json::Value& call_value : calls.items()) {
    const superroc::json::Value* function = call_value.find("function");
    const superroc::json::Value& body =
        (function != nullptr && function->is_object()) ? *function : call_value;
    superroc::tokenization::ChatMessage::ToolCall call;
    call.id = call_value.member_str("id");
    call.name = body.member_str("name");
    if (call.name.empty()) {
      throw std::runtime_error("tool call is missing a name");
    }
    if (const superroc::json::Value* args = body.find("arguments")) {
      if (args->is_string()) {
        AddArguments(call, superroc::json::parse(args->str()));
      } else if (args->is_object()) {
        AddArguments(call, *args);
      } else if (!args->is_null()) {
        throw std::runtime_error("tool arguments must be an object or string");
      }
    }
    message.tool_calls.push_back(std::move(call));
  }
}

superroc::tokenization::ChatMessage MakeMessage(
    const superroc::json::Value& value) {
  superroc::tokenization::ChatMessage message;
  message.role = ParseRole(value.member_str("role"));
  message.content = value.member_str("content");
  message.tool_call_id = value.member_str("tool_call_id");
  if (const superroc::json::Value* thought = value.find("reasoning_content")) {
    if (!thought->is_string()) {
      throw std::runtime_error("reasoning_content must be a string");
    }
    message.thought = thought->str();
  }
  if (const superroc::json::Value* calls = value.find("tool_calls")) {
    AddToolCalls(message, *calls);
  }
  return message;
}

superroc::tokenization::ChatTool MakeTool(const superroc::json::Value& value) {
  superroc::tokenization::ChatTool tool;
  tool.definition_json = value.tojson();
  const superroc::json::Value* function = value.find("function");
  if (function != nullptr && function->is_object()) {
    tool.name = function->member_str("name");
    tool.description = function->member_str("description");
    if (const superroc::json::Value* parameters =
            function->find("parameters")) {
      tool.parameters_json = parameters->tojson();
    }
  } else {
    tool.name = value.member_str("name");
    tool.description = value.member_str("description");
  }
  return tool;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: north_render <cases.json>\n";
    return 2;
  }
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) {
    std::cerr << "cannot open " << argv[1] << "\n";
    return 1;
  }
  std::ostringstream raw;
  raw << in.rdbuf();
  if (!in && !in.eof()) {
    std::cerr << "read failed\n";
    return 1;
  }

  try {
    const superroc::json::Value root = superroc::json::parse(raw.str());
    if (!root.is_array()) {
      std::cerr << "cases.json must be an array\n";
      return 1;
    }
    for (const superroc::json::Value& item : root.items()) {
      std::vector<superroc::tokenization::ChatMessage> messages;
      if (const superroc::json::Value* listed = item.find("messages")) {
        if (!listed->is_array()) {
          throw std::runtime_error("messages must be an array");
        }
        for (const superroc::json::Value& message : listed->items()) {
          messages.push_back(MakeMessage(message));
        }
      }
      std::vector<superroc::tokenization::ChatTool> tools;
      if (const superroc::json::Value* listed = item.find("tools")) {
        if (!listed->is_array()) {
          throw std::runtime_error("tools must be an array");
        }
        for (const superroc::json::Value& tool : listed->items()) {
          tools.push_back(MakeTool(tool));
        }
      }
      superroc::tokenization::ChatTemplateOptions options;
      if (const superroc::json::Value* flag =
              item.find("add_generation_prompt")) {
        options.add_generation_prompt = flag->as_bool(true);
      }
      if (const superroc::json::Value* flag = item.find("enable_thinking")) {
        options.enable_thinking = flag->as_bool(true);
      }
      std::string error;
      const auto rendered =
          superroc::tokenization::NorthRender(messages, tools, options, &error);
      if (!rendered.has_value()) {
        std::cerr << "render failed: " << error << "\n";
        return 1;
      }
      std::cout << rendered->size() << '\n';
      std::cout.write(rendered->data(),
                      static_cast<std::streamsize>(rendered->size()));
    }
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }
  return 0;
}
