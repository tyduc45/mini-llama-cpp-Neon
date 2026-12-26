// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "mini-llama/chat.h"
#include "mini-llama/prompt_builder.h"
#include "mini-llama/tokenizer.h"
#include "test_main.h"

namespace {
using mini_llama::ChatMessage;
using mini_llama::ChatSession;

static bool TestChatMessageStoresRoleAndContent() {
  ChatMessage msg{"user", "hello"};
  MINI_LLAMA_ASSERT_TRUE(msg.role == "user");
  MINI_LLAMA_ASSERT_TRUE(msg.content == "hello");
  return true;
}

// ---------------------------------------------------------------------------
// ChatSession
// ---------------------------------------------------------------------------
static bool TestChatSessionStartsEmpty() {
  ChatSession session;
  MINI_LLAMA_ASSERT_TRUE(session.messages.empty());
  MINI_LLAMA_ASSERT_TRUE(session.token_history.empty());
  MINI_LLAMA_ASSERT_EQ(session.total_prompt_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(session.total_generated_tokens, 0);
  MINI_LLAMA_ASSERT_NEAR(session.total_time_ms, 0.0, 1e-6);
  return true;
}

static bool TestChatSessionAddMessageAppends() {
  ChatSession session;
  session.AddMessage("system", "You are helpful.");
  session.AddMessage("user", "hi");
  MINI_LLAMA_ASSERT_EQ(session.messages.size(), 2);
  MINI_LLAMA_ASSERT_TRUE(session.messages[0].role == "system");
  MINI_LLAMA_ASSERT_TRUE(session.messages[0].content == "You are helpful.");
  MINI_LLAMA_ASSERT_TRUE(session.messages[1].role == "user");
  MINI_LLAMA_ASSERT_TRUE(session.messages[1].content == "hi");
  return true;
}

static bool TestChatSessionClearResets() {
  ChatSession session;
  session.sampling_params.top_k = 4;
  session.AddMessage("user", "test");
  session.SetTokenHistory({1, 2, 3});
  session.RecordPrefix({1, 2, 3});
  session.RecordTurn(10, 5, 100.0);
  session.Clear();
  MINI_LLAMA_ASSERT_EQ(session.sampling_params.top_k, 4);
  MINI_LLAMA_ASSERT_TRUE(session.prefix_cache.empty());
  MINI_LLAMA_ASSERT_TRUE(session.messages.empty());
  MINI_LLAMA_ASSERT_TRUE(session.token_history.empty());
  MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 2, 3}), 0);
  MINI_LLAMA_ASSERT_EQ(session.total_prompt_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(session.total_generated_tokens, 0);
  MINI_LLAMA_ASSERT_NEAR(session.total_time_ms, 0.0, 1e-6);
  return true;
}

static bool TestChatSessionTracksTokenHistory() {
  ChatSession session;
  session.SetTokenHistory({1, 10, 11});
  session.AppendToken(12);
  MINI_LLAMA_ASSERT_EQ(session.token_history.size(), 4);
  MINI_LLAMA_ASSERT_EQ(session.token_history[0], 1);
  MINI_LLAMA_ASSERT_EQ(session.token_history[3], 12);
  return true;
}

static bool TestChatSessionRecordsPrefixCache() {
  ChatSession session;
  session.RecordPrefix({1, 2, 3, 4});
  session.RecordPrefix({1, 2, 9});
  MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 2, 3}), 3);
  MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 2, 9, 8}), 3);
  MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 8}), 1);
  return true;
}

static bool TestChatSessionRecordTurnAccumulates() {
  ChatSession session;
  session.RecordTurn(10, 5, 100.0);
  session.RecordTurn(20, 8, 200.0);
  MINI_LLAMA_ASSERT_EQ(session.total_prompt_tokens, 30);
  MINI_LLAMA_ASSERT_EQ(session.total_generated_tokens, 13);
  MINI_LLAMA_ASSERT_NEAR(session.total_time_ms, 300.0, 1e-6);
  return true;
}

bool TwoTurns() {
  ChatSession session;
  mini_llama::AsciiTokenizer tokenizer;
  mini_llama::PromptBuilder builder;
  session.AddMessage("user", "hi");
  const auto first = tokenizer.Encode(builder.Build(session.messages));
  session.SetTokenHistory(first);
  session.RecordPrefix(first);
  session.AddMessage("assistant", "Hello");
  session.AddMessage("user", "bye");
  auto second = tokenizer.Encode(builder.Build(session.messages));
  MINI_LLAMA_ASSERT_TRUE(second.size() > first.size());
  MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix(second), first.size());
  session.SetTokenHistory(second);
  session.RecordPrefix(second);
  MINI_LLAMA_ASSERT_EQ(session.token_history, second);
  MINI_LLAMA_ASSERT_EQ(session.prefix_cache.size(), 2u);

  // 改掉第二条提问的第一个字节，之前的完整对话仍然匹配。
  session.messages.back().content = "why";
  const auto edited = tokenizer.Encode(builder.Build(session.messages));
  const auto shared = tokenizer.Encode("User: hi\nAssistant: Hello\nUser: ");
  MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix(edited), shared.size());
  MINI_LLAMA_ASSERT_EQ(session.token_history, second);
  return true;
}

struct Registrar {
  Registrar() {
    RegistryTest("chat_message_stores_role_and_content",
                 TestChatMessageStoresRoleAndContent);
    RegistryTest("chat_session_starts_empty", TestChatSessionStartsEmpty);
    RegistryTest("chat_session_add_message_appends",
                 TestChatSessionAddMessageAppends);
    RegistryTest("chat_session_clear_resets", TestChatSessionClearResets);
    RegistryTest("chat_session_record_turn_accumulates",
                 TestChatSessionRecordTurnAccumulates);
    RegistryTest("chat_session_tracks_token_history",
                 TestChatSessionTracksTokenHistory);
    RegistryTest("chat_session_records_prefix_cache",
                 TestChatSessionRecordsPrefixCache);
    RegistryTest("two_turns", TwoTurns);
  }
} registrar;
} // namespace
