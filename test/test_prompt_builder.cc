// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini-llama/prompt_builder.h"
#include "test_main.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace {
using mini_llama::ChatMessage;
using mini_llama::PromptBuilder;

static bool TestPromptBuilderEmptyHistory() {
  PromptBuilder builder;
  std::vector<ChatMessage> messages;
  std::string prompt = builder.Build(messages);
  MINI_LLAMA_ASSERT_TRUE(prompt == "Assistant:");
  return true;
}

static bool TestPromptBuilderMultiTurn() {
  PromptBuilder builder;
  std::vector<ChatMessage> messages = {{"system", "You are helpful."},
                                       {"user", "hi"},
                                       {"assistant", "Hello!"},
                                       {"user", "bye"}};
  std::string prompt = builder.Build(messages);
  MINI_LLAMA_ASSERT_TRUE(prompt == "System: You are helpful.\n"
                                   "User: hi\n"
                                   "Assistant: Hello!\n"
                                   "User: bye\n"
                                   "Assistant:");
  return true;
}

static bool TestPromptBuilderIgnoresUnknownRoles() {
  PromptBuilder builder;
  std::vector<ChatMessage> messages = {{"unknown", "ignored"},
                                       {"user", "hello"}};
  std::string prompt = builder.Build(messages);
  MINI_LLAMA_ASSERT_TRUE(prompt == "User: hello\nAssistant:");
  return true;
}

static bool TestPromptBuilderQwen2TemplateInjectsSystemAndPrefix() {
  PromptBuilder builder;
  builder.SetChatTemplate("qwen2");
  std::vector<ChatMessage> messages = {{"user", "你好"}};
  std::string prompt = builder.Build(messages);
  MINI_LLAMA_ASSERT_TRUE(prompt == "<|im_start|>system\n"
                                   "You are a helpful assistant.<|im_end|>\n"
                                   "<|im_start|>user\n"
                                   "你好<|im_end|>\n"
                                   "<|im_start|>assistant\n");
  return true;
}

static bool TestPromptBuilderQwen2TemplateKeepsExistingSystem() {
  PromptBuilder builder;
  builder.SetChatTemplate("qwen2");
  std::vector<ChatMessage> messages = {{"system", "Be concise."},
                                       {"user", "hi"}};
  std::string prompt = builder.Build(messages);
  MINI_LLAMA_ASSERT_TRUE(prompt == "<|im_start|>system\n"
                                   "Be concise.<|im_end|>\n"
                                   "<|im_start|>user\n"
                                   "hi<|im_end|>\n"
                                   "<|im_start|>assistant\n");
  return true;
}

static bool TestChatTemplateMalformedTemplateIsSafe() {
  PromptBuilder builder;
  builder.SetChatTemplate("{% endif %}{{ 'ok' }}");
  std::string prompt = builder.Build({});
  MINI_LLAMA_ASSERT_TRUE(prompt == "ok");

  builder.SetChatTemplate("{% if missing %}bad");
  prompt = builder.Build({});
  MINI_LLAMA_ASSERT_TRUE(prompt.empty());

  builder.SetChatTemplate("{% for message in messages %}bad");
  prompt = builder.Build({});
  MINI_LLAMA_ASSERT_TRUE(prompt.empty());
  return true;
}

static bool TestChatTemplateSupportsJinjaTrimMarkers() {
  PromptBuilder builder;
  builder.SetChatTemplate(
      "{%- for message in messages -%}{{- '<|im_start|>' + message['role'] + "
      "'\n' + message['content'] -}}{%- endfor -%}{{- "
      "'<|im_start|>assistant\n' -}}");
  std::string prompt = builder.Build({{"user", "Hello"}});

  MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>user") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(prompt.find("Hello") != std::string::npos);
  MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>assistant") !=
                         std::string::npos);
  return true;
}

inline std::string TinyQwen2Template() {
  return "{% for message in messages %}{% if loop.first and "
         "messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a "
         "helpful assistant.<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + "
         "message['role'] + '\n' + message['content'] + '<|im_end|>' + "
         "'\n'}}{% endfor %}{% if add_generation_prompt %}{{ "
         "'<|im_start|>assistant\n' }}{% endif %}";
}

bool TemplateLoop() {
  PromptBuilder builder, builtin;
  builder.SetChatTemplate(TinyQwen2Template());
  builtin.SetChatTemplate("qwen2");
  std::vector<ChatMessage> history{
      {"user", "Hello {{ message }}"}, {"assistant", "Hi"}, {"user", "Bye"}};
  MINI_LLAMA_ASSERT_EQ(builder.Build(history), builtin.Build(history));
  history.insert(history.begin(), ChatMessage{"system", "Be concise."});
  MINI_LLAMA_ASSERT_EQ(builder.Build(history), builtin.Build(history));
  builder.SetChatTemplate("unknown");
  MINI_LLAMA_ASSERT_EQ(builder.Build(history), PromptBuilder().Build(history));
  return true;
}

// 小文件只写 GGUF 头和元数据。模板前放一个词表数组，检查跳过逻辑。
std::string LoadFixture(const std::string &arch, bool with_template) {
  char path[] = "/tmp/mini-llama-template-XXXXXX";
  int fd = mkstemp(path);
  if (fd < 0) {
    throw std::runtime_error("mkstemp");
  }
  close(fd);
  std::ofstream out(path, std::ios::binary);
  auto number = [&](auto n) {
    out.write(reinterpret_cast<const char *>(&n), sizeof(n));
  };
  auto text = [&](const std::string &s) {
    number(std::uint64_t(s.size()));
    out << s;
  };
  out << "GGUF";
  number(std::uint32_t{3});
  number(std::uint64_t{0});
  number(std::uint64_t(2 + with_template));
  text("general.architecture");
  number(std::uint32_t{8});
  text(arch);
  text("tokenizer.ggml.tokens");
  number(std::uint32_t{9});
  number(std::uint32_t{8});
  number(std::uint64_t{2});
  text("a");
  text("b");
  if (with_template) {
    text("tokenizer.chat_template");
    number(std::uint32_t{8});
    text(TinyQwen2Template());
  }
  out.close();
  auto result = mini_llama::LoadChatTemplateFromGguf(path);
  std::remove(path);
  return result;
}

bool TemplateMetadata() {
  MINI_LLAMA_ASSERT_EQ(LoadFixture("qwen2", true), TinyQwen2Template());
  MINI_LLAMA_ASSERT_EQ(LoadFixture("qwen2", false), "qwen2");
  MINI_LLAMA_ASSERT_TRUE(LoadFixture("llama", false).empty());
  MINI_LLAMA_ASSERT_TRUE(mini_llama::LoadChatTemplateFromGguf("").empty());
  return true;
}

struct Registrar {
  Registrar() {
    RegistryTest("prompt_builder_empty_history", TestPromptBuilderEmptyHistory);
    RegistryTest("prompt_builder_multi_turn", TestPromptBuilderMultiTurn);
    RegistryTest("prompt_builder_ignores_unknown_roles",
                 TestPromptBuilderIgnoresUnknownRoles);
    RegistryTest("prompt_builder_qwen2_template_injects_system_and_prefix",
                 TestPromptBuilderQwen2TemplateInjectsSystemAndPrefix);
    RegistryTest("prompt_builder_qwen2_template_keeps_existing_system",
                 TestPromptBuilderQwen2TemplateKeepsExistingSystem);
    RegistryTest("template_malformed", TestChatTemplateMalformedTemplateIsSafe);
    RegistryTest("template_trim", TestChatTemplateSupportsJinjaTrimMarkers);
    RegistryTest("template_loop", TemplateLoop);
    RegistryTest("template_metadata", TemplateMetadata);
  }
} registrar;
} // namespace
