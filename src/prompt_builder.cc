// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "../include/mini-llama/prompt_builder.h"

#include <cctype>
#include <charconv>
#include <stack>
#include <string>
#include <string_view>
#include <vector>

namespace mini_llama {

namespace {

struct EvalContext {
  const std::vector<ChatMessage>* messages = nullptr;
  const ChatMessage* current_message = nullptr;
  std::size_t message_index = 0;
  bool add_generation_prompt = false;
};

// Trim whitespace from both ends
static std::string Trim(const std::string& s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
    ++a;
  }
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
    --b;
  }
  return s.substr(a, b - a);
}

static std::string StripJinjaTrimMarkers(const std::string& raw) {
  std::string value = Trim(raw);
  if (!value.empty() && value.front() == '-') {
    value = Trim(value.substr(1));
  }
  if (!value.empty() && value.back() == '-') {
    value.pop_back();
    value = Trim(value);
  }
  return value;
}

std::string Field(const ChatMessage* message, std::string_view key) {
  if (!message) {
    return {};
  }
  if (key == "['role']" || key == "[\"role\"]" || key == ".role") {
    return message->role;
  }
  if (key == "['content']" || key == "[\"content\"]" || key == ".content") {
    return message->content;
  }
  return {};
}

std::string Variable(const std::string& name, const EvalContext& ctx) {
  if (name == "add_generation_prompt") {
    return ctx.add_generation_prompt ? "true" : "false";
  }
  if (name == "loop.first") {
    return ctx.message_index == 0 ? "true" : "false";
  }
  if (name.compare(0, 8, "messages") == 0 && name.size() > 9 &&
      name[8] == '[') {
    const auto end = name.find(']', 9);
    if (end == std::string::npos) {
      return {};
    }
    std::size_t idx = 0;
    const auto result =
        std::from_chars(name.data() + 9, name.data() + end, idx);
    if (result.ec != std::errc{} || result.ptr != name.data() + end ||
        idx >= ctx.messages->size()) {
      return {};
    }
    return Field(&(*ctx.messages)[idx], std::string_view(name).substr(end + 1));
  }
  if (name.compare(0, 7, "message") == 0) {
    return Field(ctx.current_message, std::string_view(name).substr(7));
  }
  return {};
}

// 只解释字符串拼接和聊天模板用到的字段，消息内容直接写入输出。
std::string EvalExpr(const std::string& expr, const EvalContext& ctx) {
  std::string out;
  std::size_t pos = 0;
  while (pos < expr.size()) {
    const char ch = expr[pos];
    if (std::isspace(static_cast<unsigned char>(ch)) || ch == '+') {
      ++pos;
    } else if (ch == '\'' || ch == '"') {
      ++pos;
      while (pos < expr.size() && expr[pos] != ch) {
        char c = expr[pos++];
        if (c == '\\' && pos < expr.size()) {
          c = expr[pos++];
          if (c == 'n') {
            c = '\n';
          } else if (c == 't') {
            c = '\t';
          } else if (c == 'r') {
            c = '\r';
          } else if (c != '\\' && c != ch) {
            out += '\\';
          }
        }
        out += c;
      }
      if (pos < expr.size()) {
        ++pos;
      }
    } else {
      const auto end = expr.find('+', pos);
      out += Variable(Trim(expr.substr(pos, end - pos)), ctx);
      if (end == std::string::npos) {
        break;
      }
      pos = end + 1;
    }
  }
  return out;
}

// Evaluate a Jinja2 condition
static bool EvalCondition(const std::string& cond_raw, const EvalContext& ctx) {
  std::string cond = Trim(cond_raw);
  if (cond.empty()) {
    return false;
  }

  // Handle 'or'
  std::size_t or_pos = cond.find(" or ");
  if (or_pos != std::string::npos) {
    std::string left = Trim(cond.substr(0, or_pos));
    std::string right = Trim(cond.substr(or_pos + 4));
    return EvalCondition(left, ctx) || EvalCondition(right, ctx);
  }

  // Handle 'and'
  std::size_t and_pos = cond.find(" and ");
  if (and_pos != std::string::npos) {
    std::string left = Trim(cond.substr(0, and_pos));
    std::string right = Trim(cond.substr(and_pos + 5));
    return EvalCondition(left, ctx) && EvalCondition(right, ctx);
  }

  // Handle == and !=
  std::size_t neq_pos = cond.find(" != ");
  if (neq_pos != std::string::npos) {
    std::string left = EvalExpr(cond.substr(0, neq_pos), ctx);
    std::string right = EvalExpr(cond.substr(neq_pos + 4), ctx);
    return left != right;
  }
  std::size_t eq_pos = cond.find(" == ");
  if (eq_pos != std::string::npos) {
    std::string left = EvalExpr(cond.substr(0, eq_pos), ctx);
    std::string right = EvalExpr(cond.substr(eq_pos + 4), ctx);
    return left == right;
  }

  // Single variable
  std::string val = EvalExpr(cond, ctx);
  if (val == "true" || val == "True") {
    return true;
  }
  if (val == "false" || val == "False") {
    return false;
  }
  return !val.empty();
}

// Template instruction
struct Instr {
  enum Type { kText, kOutput, kIf, kEndIf, kFor, kEndFor } type;
  std::string text;      // TEXT content, OUTPUT/IF/FOR expression
  std::size_t jump = 0;  // jump target for IF and ENDFOR
};

// For-loop frame
struct ForFrame {
  std::size_t pc = 0;     // FOR instruction index
  std::size_t index = 0;  // current iteration index
};

// Compile a Jinja2 template string into an instruction sequence
static std::vector<Instr> CompileTemplate(const std::string& tmpl) {
  std::vector<Instr> instrs;
  std::stack<std::size_t> if_stack;
  std::stack<std::size_t> for_stack;

  std::size_t pos = 0;
  while (pos < tmpl.size()) {
    if (pos + 1 < tmpl.size() && tmpl[pos] == '{' && tmpl[pos + 1] == '%') {
      // Jinja2 statement
      pos += 2;
      std::size_t end = tmpl.find("%}", pos);
      if (end == std::string::npos) {
        break;
      }
      std::string stmt = StripJinjaTrimMarkers(tmpl.substr(pos, end - pos));
      pos = end + 2;

      if (stmt.rfind("for ", 0) == 0) {
        // {% for message in messages %}
        instrs.push_back({Instr::kFor, stmt});
        for_stack.push(instrs.size() - 1);
      } else if (stmt == "endfor") {
        if (for_stack.empty()) {
          continue;
        }
        std::size_t for_pc = for_stack.top();
        for_stack.pop();
        instrs.push_back({Instr::kEndFor, "", for_pc});
        instrs[for_pc].jump =
            instrs.size();  // FOR jumps to after ENDFOR when done
      } else if (stmt.rfind("if ", 0) == 0) {
        // {% if cond %}
        instrs.push_back({Instr::kIf, stmt.substr(3)});
        if_stack.push(instrs.size() - 1);
      } else if (stmt == "endif") {
        if (if_stack.empty()) {
          continue;
        }
        std::size_t if_pc = if_stack.top();
        if_stack.pop();
        instrs.push_back({Instr::kEndIf, ""});
        instrs[if_pc].jump =
            instrs.size();  // IF jumps to after ENDIF when false
      }
    } else if (pos + 1 < tmpl.size() && tmpl[pos] == '{' &&
               tmpl[pos + 1] == '{') {
      // Jinja2 expression
      pos += 2;
      std::size_t end = tmpl.find("}}", pos);
      if (end == std::string::npos) {
        break;
      }
      std::string expr = StripJinjaTrimMarkers(tmpl.substr(pos, end - pos));
      pos = end + 2;
      instrs.push_back({Instr::kOutput, expr});
    } else {
      // Plain text
      std::size_t end = pos;
      while (end < tmpl.size() &&
             !(tmpl[end] == '{' && end + 1 < tmpl.size() &&
               (tmpl[end + 1] == '%' || tmpl[end + 1] == '{'))) {
        ++end;
      }
      std::string text = tmpl.substr(pos, end - pos);
      pos = end;
      if (!text.empty()) {
        instrs.push_back({Instr::kText, text});
      }
    }
  }

  while (!if_stack.empty()) {
    instrs[if_stack.top()].jump = instrs.size();
    if_stack.pop();
  }

  while (!for_stack.empty()) {
    instrs[for_stack.top()].jump = instrs.size();
    for_stack.pop();
  }

  return instrs;
}

// Execute compiled template instructions.
static std::string ExecuteTemplate(const std::vector<Instr>& instrs,
                                   const std::vector<ChatMessage>& messages,
                                   bool add_gen) {
  std::string output;
  EvalContext ctx;
  ctx.messages = &messages;
  ctx.add_generation_prompt = add_gen;

  std::stack<ForFrame> for_stack;
  std::size_t pc = 0;

  while (pc < instrs.size()) {
    const Instr& instr = instrs[pc];
    switch (instr.type) {
      case Instr::kText:
        output += instr.text;
        ++pc;
        break;
      case Instr::kOutput:
        output += EvalExpr(instr.text, ctx);
        ++pc;
        break;
      case Instr::kIf:
        if (!EvalCondition(instr.text, ctx)) {
          pc = instr.jump;  // skip to after ENDIF
        } else {
          ++pc;
        }
        break;
      case Instr::kEndIf:
        ++pc;
        break;
      case Instr::kFor: {
        // Check if we're entering or continuing a loop
        if (for_stack.empty() || for_stack.top().pc != pc) {
          // New loop iteration
          ForFrame frame;
          frame.pc = pc;
          frame.index = 0;
          for_stack.push(frame);
          if (messages.empty()) {
            for_stack.pop();
            pc = instr.jump;  // skip loop body
          } else {
            ctx.current_message = &messages[0];
            ctx.message_index = 0;
            ++pc;
          }
        } else {
          // Continue to next iteration
          ForFrame& frame = for_stack.top();
          ++frame.index;
          if (frame.index >= messages.size()) {
            for_stack.pop();
            pc = instr.jump;  // exit loop
          } else {
            ctx.current_message = &messages[frame.index];
            ctx.message_index = frame.index;
            ++pc;
          }
        }
        break;
      }
      case Instr::kEndFor:
        pc = instr.jump;  // jump back to FOR
        break;
    }
  }

  return output;
}

}  // anonymous namespace

void PromptBuilder::SetChatTemplate(const std::string& template_str) {
  chat_template_ = template_str;
}

std::string PromptBuilder::Build(
    const std::vector<ChatMessage>& messages) const {
  if (chat_template_.empty()) {
    return BuildPlain(messages);
  }

  if (chat_template_.find("{%") != std::string::npos ||
      chat_template_.find("{{") != std::string::npos) {
    auto instrs = CompileTemplate(chat_template_);
    return ExecuteTemplate(instrs, messages, true);
  }

  if (chat_template_ == "qwen2") {
    return BuildQwen2(messages);
  }

  return BuildPlain(messages);
}

std::string PromptBuilder::BuildPlain(
    const std::vector<ChatMessage>& messages) const {
  std::string prompt;
  for (const auto& msg : messages) {
    if (msg.role == "system") {
      prompt += "System: " + msg.content + "\n";
    } else if (msg.role == "user") {
      prompt += "User: " + msg.content + "\n";
    } else if (msg.role == "assistant") {
      prompt += "Assistant: " + msg.content + "\n";
    }
  }
  prompt += "Assistant:";
  return prompt;
}

// Qwen2 chat template (built-in fallback):
//   If no system message, inject default system message.
//   Each message: <|im_start|>{role}\n{content}<|im_end|>\n
//   Final assistant prompt: <|im_start|>assistant\n
std::string PromptBuilder::BuildQwen2(
    const std::vector<ChatMessage>& messages) const {
  std::string prompt;

  bool has_system = false;
  for (const auto& msg : messages) {
    if (msg.role == "system") {
      has_system = true;
      break;
    }
  }

  if (!has_system) {
    prompt += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
  }

  for (const auto& msg : messages) {
    if (msg.role != "system" && msg.role != "user" && msg.role != "assistant") {
      continue;
    }
    prompt += "<|im_start|>" + msg.role + "\n" + msg.content + "<|im_end|>\n";
  }

  prompt += "<|im_start|>assistant\n";
  return prompt;
}

}  // namespace mini_llama
