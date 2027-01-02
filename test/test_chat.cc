// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include <type_traits>

#include "alphabet_model.h"
#include "mini-llama/chat.h"
#include "mini-llama/cpu/backend.h"
#include "mini-llama/prompt_builder.h"
#include "mini-llama/tokenizer.h"
#include "test_main.h"

namespace {
using mini_llama::ChatMessage;
using mini_llama::AlphabetModel;
using Engine = mini_llama::MiniLLamaEngine<mini_llama::CpuBackend>;
using Session = mini_llama::ChatSession<mini_llama::CpuBackend>;
static_assert(!std::is_base_of_v<Engine, Session>);
static_assert(!std::is_constructible_v<Session, Engine&&>);
static_assert(!std::is_constructible_v<Engine, mini_llama::MiniLlamaModel&&>);

static bool TestChatMessageStoresRoleAndContent() {
  ChatMessage msg{"user", "hello"};
  MINI_LLAMA_ASSERT_TRUE(msg.role == "user");
  MINI_LLAMA_ASSERT_TRUE(msg.content == "hello");
  return true;
}

static bool TestChatSessionStartsEmpty() {
  const auto model = AlphabetModel();
  Engine engine(model);
  Session session(engine);
  MINI_LLAMA_ASSERT_TRUE(&session.engine() == &engine);
  MINI_LLAMA_ASSERT_TRUE(session.messages().empty());
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().prompt_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 0);
  MINI_LLAMA_ASSERT_NEAR(engine.GetTotals().total_ms, 0.0, 1e-6);
  return true;
}

static bool TestChatSessionAddMessageAppends() {
  const auto model = AlphabetModel();
  Engine engine(model);
  Session session(engine);
  session.AddMessage("system", "You are helpful.");
  session.AddMessage("user", "hi");
  MINI_LLAMA_ASSERT_EQ(session.messages().size(), 2u);
  MINI_LLAMA_ASSERT_EQ(session.messages()[0].role, "system");
  MINI_LLAMA_ASSERT_EQ(session.messages()[0].content, "You are helpful.");
  MINI_LLAMA_ASSERT_EQ(session.messages()[1].role, "user");
  MINI_LLAMA_ASSERT_EQ(session.messages()[1].content, "hi");
  session.DiscardLastMessage();
  MINI_LLAMA_ASSERT_EQ(session.messages().size(), 1u);
  return true;
}

static bool TestChatSessionClearResets() {
  const auto model = AlphabetModel();
  Engine engine(model, {0, 4, 42});
  Session session(engine);
  session.AddMessage("user", "a");
  engine.Generate({'a'}, {2});
  session.Clear();
  MINI_LLAMA_ASSERT_EQ(engine.GetSamplingParams().top_k, 4);
  MINI_LLAMA_ASSERT_TRUE(session.messages().empty());
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({'a', 'b'}), 0u);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().prompt_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 0);
  MINI_LLAMA_ASSERT_NEAR(engine.GetTotals().total_ms, 0.0, 1e-6);
  return true;
}

static bool TestChatSessionTracksTokenHistory() {
  const auto model = AlphabetModel();
  Engine engine(model);
  {
    Session session(engine);
    session.engine().Generate({'a'}, {2});
  }
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({'a', 'b', 'c'}), 2u);
  engine.Generate({'a', 'b', 'c'}, {1});
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 2);
  return true;
}

static bool TestChatSessionRecordsPrefixCache() {
  const auto model = AlphabetModel();
  Engine engine(model);
  Session session(engine);
  session.engine().Generate({1, 2, 3, 4}, {1});
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({1, 2, 3}), 3u);
  session.engine().Generate({1, 2, 9}, {1});
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 2);
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({1, 2, 9, 8}), 3u);
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({1, 8}), 1u);
  return true;
}

static bool TestChatSessionRecordTurnAccumulates() {
  const auto model = AlphabetModel();
  Engine engine(model);
  Session session(engine);
  session.engine().Generate({'a'}, {2});
  const auto first = engine.GetStats();
  session.engine().Generate({'a', 'b', 'c'}, {1});
  const auto& totals = engine.GetTotals();
  MINI_LLAMA_ASSERT_EQ(totals.prompt_tokens, 4);
  MINI_LLAMA_ASSERT_EQ(totals.generated_tokens, 3);
  MINI_LLAMA_ASSERT_EQ(totals.reused_tokens, 2);
  MINI_LLAMA_ASSERT_NEAR(totals.total_ms, first.total_ms + engine.GetStats().total_ms, 1e-6);
  return true;
}

bool TwoTurns() {
  auto model = AlphabetModel();
  model.config.max_seq_len = 128;
  Engine engine(model);
  Session session(engine);
  mini_llama::AsciiTokenizer tokenizer;
  mini_llama::PromptBuilder builder;
  session.AddMessage("user", "hi");
  const auto first = tokenizer.Encode(builder.Build(session.messages()));
  engine.Generate(first, {1});
  session.AddMessage("assistant", "Hello");
  session.AddMessage("user", "bye");
  const auto second = tokenizer.Encode(builder.Build(session.messages()));
  MINI_LLAMA_ASSERT_TRUE(second.size() > first.size());
  engine.Generate(second, {1});
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, static_cast<int>(first.size()));
  session.DiscardLastMessage();
  session.AddMessage("user", "why");
  const auto edited = tokenizer.Encode(builder.Build(session.messages()));
  const auto shared = tokenizer.Encode("User: hi\nAssistant: Hello\nUser: ");
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix(edited), shared.size());
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix(second), second.size());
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
