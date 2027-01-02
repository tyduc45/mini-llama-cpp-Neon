#include "alphabet_model.h"
#include "mini-llama/cpu/backend.h"
#include "mini-llama/engine.h"
#include "mini-llama/generate.h"
#include "mini-llama/tokenizer.h"
#include "test_main.h"

#include <stdexcept>
#include <vector>

namespace {

using mini_llama::AlphabetModel;
using mini_llama::AsciiTokenizer;
using mini_llama::Generate;
using Engine = mini_llama::MiniLLamaEngine<mini_llama::CpuBackend>;

bool GenerateUntilEos() {
  const auto model = AlphabetModel();
  const AsciiTokenizer tokenizer;
  const int eos = tokenizer.eos_id();
  const auto prompt = tokenizer.Encode("a");
  const auto tokens = Generate(model, prompt, 6, {}, eos);
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(tokens), "bc<eos>");
  MINI_LLAMA_ASSERT_EQ(Generate<mini_llama::CpuBackend>(model, prompt, 6, {}, eos),
                       tokens);
  MINI_LLAMA_ASSERT_EQ(Generate(model, tokenizer.Encode("c"), 4, {}, eos),
                       std::vector<int>({eos}));
  MINI_LLAMA_ASSERT_EQ(Generate(model, prompt, 1), std::vector<int>({'b'}));
  MINI_LLAMA_ASSERT_TRUE(Generate(model, prompt, 0).empty());
  return true;
}

bool GenerateWithPromptHistory() {
  auto model = AlphabetModel();
  // Q、K 全为零，注意力取历史均值。a 对 b 的第一维贡献约为 3 * sqrt(2) / (pos + 1)。
  // 在位置 2 和 3 贡献大于 1，位置 4 降到 1 以下，预测才从 b 变成 c。
  model.layers[0].wv.at2(0, 0) = 1;
  model.layers[0].wo.at2(0, 0) = 3;
  const AsciiTokenizer tokenizer;
  const auto ids = Generate(model, tokenizer.Encode("a"), 4);
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(ids), "bbbc");
  MINI_LLAMA_ASSERT_EQ(Generate(model, {'b'}, 1), std::vector<int>({'c'}));
  return true;
}

bool GenerateWithOneRandomSequence() {
  auto model = AlphabetModel();
  // 每步都让 b 和 c 并列，逐步重置随机种子就会一直选中 b。
  for (int id : {'b', 'c'}) {
    model.token_embedding.OwnedTensor().at2(id, 0) = 1;
    model.token_embedding.OwnedTensor().at2(id, 1) = 0;
    model.lm_head.at2(id, 0) = 1;
  }
  const AsciiTokenizer tokenizer;
  const auto ids = Generate(model, tokenizer.Encode("a"), 5, {0.8f, 2, 42});
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(ids), "bccbc");
  return true;
}

bool InvalidGenerationRequest() {
  const auto model = AlphabetModel();
  MINI_LLAMA_ASSERT_THROWS_WITH(Generate(model, {}, 1), std::invalid_argument,
                                "prompt");
  MINI_LLAMA_ASSERT_THROWS_WITH(Generate(model, {'a'}, -1), std::invalid_argument,
                                "n_predict");
  MINI_LLAMA_ASSERT_THROWS_WITH(Generate(model, {'a'}, 8), std::out_of_range,
                                "context window");
  return true;
}

bool ReusePromptAndDecodedTokens() {
  auto model = AlphabetModel();
  model.layers[0].wv.at2(0, 0) = 1;
  model.layers[0].wo.at2(0, 0) = 3;
  Engine engine(model);
  const auto first = engine.Generate({'a'}, {2});
  MINI_LLAMA_ASSERT_EQ(first, Generate(model, {'a'}, 2));
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({'a', 'b', 'b'}), 2u);

  // 第二轮扩容。只有保留首个 a 的 V，下一步才能继续预测 b。
  const std::vector<int> next{'a', 'b', 'b'};
  const auto output = engine.Generate(next, {3});
  MINI_LLAMA_ASSERT_EQ(output, Generate(model, next, 3));
  MINI_LLAMA_ASSERT_EQ(output.front(), 'b');
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 2);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().prompt_tokens, 4);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 5);
  return true;
}

bool ReuseStopsAtBranchAndResets() {
  const auto model = AlphabetModel();
  Engine engine(model);
  const std::vector<int> a{'a', 'b', 'a'};
  const std::vector<int> b{'a', 'c', 'a'};
  engine.Generate(a, {1});
  MINI_LLAMA_ASSERT_EQ(engine.Generate(a, {1}), Generate(model, a, 1));
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 2);
  MINI_LLAMA_ASSERT_EQ(engine.Generate(b, {1}), Generate(model, b, 1));
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 1);
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix(a), 1u);
  engine.Generate(a, {1});
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 1);

  const auto other = AlphabetModel();
  Engine independent(other);
  MINI_LLAMA_ASSERT_EQ(independent.Generate(b, {1}), Generate(other, b, 1));
  MINI_LLAMA_ASSERT_EQ(independent.GetStats().reused_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix(a), a.size());
  engine.Reset();
  engine.Generate(a, {1});
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 0);
  return true;
}

bool ReuseAfterEosAndFailedForward() {
  const auto model = AlphabetModel();
  Engine engine(model);
  const int eos = AsciiTokenizer().eos_id();
  const auto ids = engine.Generate({'a'}, {6, eos});
  MINI_LLAMA_ASSERT_EQ(ids, std::vector<int>({'b', 'c', eos}));
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({'a', 'b', 'c', eos}), 3u);
  const std::vector<int> next{'a', 'b', 'c', eos, 'b'};
  MINI_LLAMA_ASSERT_EQ(engine.Generate(next, {1}), Generate(model, next, 1));
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 3);
  MINI_LLAMA_ASSERT_THROWS_WITH(engine.Generate(next, {4}),
                                std::out_of_range, "context window");
  MINI_LLAMA_ASSERT_TRUE(engine.Generate(next, {0}).empty());
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix(next), next.size());

  MINI_LLAMA_ASSERT_THROWS_WITH(engine.Generate({'a', 'a', -1}, {1}),
                                std::out_of_range, "token id");
  MINI_LLAMA_ASSERT_EQ(engine.Generate(next, {1}), Generate(model, next, 1));
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 0);
  return true;
}

bool EngineStatsAndReset() {
  const auto model = AlphabetModel();
  Engine engine(model, {0.0f, 0, 42});
  const int eos = AsciiTokenizer().eos_id();
  std::vector<int> streamed;
  auto output = engine.Generate({'a'}, {6, eos, [&](int id) { streamed.push_back(id); }});
  MINI_LLAMA_ASSERT_EQ(output, std::vector<int>({'b', 'c', eos}));
  MINI_LLAMA_ASSERT_EQ(streamed, std::vector<int>({'b', 'c'}));
  const auto first = engine.GetStats();
  MINI_LLAMA_ASSERT_EQ(first.generated_tokens, 3);
  MINI_LLAMA_ASSERT_EQ(first.decode_tokens, 2);
  MINI_LLAMA_ASSERT_EQ(first.prompt_tokens, 1);
  MINI_LLAMA_ASSERT_EQ(first.reused_tokens, 0);
  MINI_LLAMA_ASSERT_TRUE(first.total_ms >= first.prefill_ms + first.decode_ms +
                                             first.sample_ms);
  MINI_LLAMA_ASSERT_NEAR(first.TokensPerSecond() * first.total_ms, 3000.0, 1e-6);

  engine.SetSamplingParams({0.7f, 1, 7});
  engine.Generate({'a', 'b', 'c', eos}, {1, eos});
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 3);
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().decode_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 4);
  MINI_LLAMA_ASSERT_THROWS_WITH(engine.Generate({'a'}, {8}), std::out_of_range,
                                "context window");
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 4);
  engine.Reset();
  MINI_LLAMA_ASSERT_EQ(engine.GetSamplingParams().seed, 7u);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().TokensPerSecond(), 0.0);
  engine.Generate({'a', 'b'}, {1});
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 0);
  return true;
}

bool FirstEosAndInterruptedTurn() {
  const auto model = AlphabetModel();
  Engine engine(model);
  const int eos = AsciiTokenizer().eos_id();
  const auto ids = engine.Generate({'c'}, {3, eos});
  MINI_LLAMA_ASSERT_EQ(ids, std::vector<int>({eos}));
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({'c', eos}), 1u);
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().generated_tokens, 1);
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().decode_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().decode_ms, 0.0);

  // 第二次回调时，旧 KV 已被改写，不能再命中上一轮的前缀。
  const mini_llama::GenerationConfig stop{3, eos, [](int id) {
    if (id == 'c') {
      throw std::runtime_error("interrupted");
    }
  }};
  MINI_LLAMA_ASSERT_THROWS_WITH(engine.Generate({'a'}, stop),
                                std::runtime_error, "interrupted");
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({'c'}), 0u);
  MINI_LLAMA_ASSERT_EQ(engine.GetTotals().generated_tokens, 1);
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().generated_tokens, 1);
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().decode_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.Generate({'a', 'b'}, {1, eos}),
                       std::vector<int>({'c'}));
  MINI_LLAMA_ASSERT_EQ(engine.GetStats().reused_tokens, 0);
  MINI_LLAMA_ASSERT_EQ(engine.LongestCachedPrefix({'a', 'b'}), 2u);
  return true;
}

bool SamplingChangesApplyNextTurn() {
  auto model = AlphabetModel();
  for (int id : {'b', 'c'}) {
    model.token_embedding.OwnedTensor().at2(id, 0) = 1;
    model.token_embedding.OwnedTensor().at2(id, 1) = 0;
    model.lm_head.at2(id, 0) = 1;
  }
  Engine engine(model, {0.8f, 2, 42});
  const auto ids = engine.Generate({'a'}, {5, -1, [&](int) {
    engine.SetSamplingParams({0.8f, 1, 7});
  }});
  MINI_LLAMA_ASSERT_EQ(AsciiTokenizer().Decode(ids), "bccbc");
  MINI_LLAMA_ASSERT_THROWS_WITH(engine.SetSamplingParams({-1, 2, 9}),
                                std::invalid_argument, "temperature");
  MINI_LLAMA_ASSERT_THROWS_WITH(engine.SetSamplingParams({1, -2, 9}),
                                std::invalid_argument, "top_k");
  MINI_LLAMA_ASSERT_EQ(engine.GetSamplingParams().seed, 7u);
  MINI_LLAMA_ASSERT_EQ(engine.GetSamplingParams().top_k, 1);
  MINI_LLAMA_ASSERT_EQ(engine.Generate({'a'}, {5}), std::vector<int>(5, 'b'));
  return true;
}

struct GenerateTests {
  GenerateTests() {
    RegistryTest("first_eos_and_interrupted_turn", FirstEosAndInterruptedTurn);
    RegistryTest("engine_stats_and_reset", EngineStatsAndReset);
    RegistryTest("sampling_changes_next_turn", SamplingChangesApplyNextTurn);
    RegistryTest("reuse_prompt_and_decoded_tokens", ReusePromptAndDecodedTokens);
    RegistryTest("reuse_branch_and_reset", ReuseStopsAtBranchAndResets);
    RegistryTest("reuse_eos_and_failed_forward", ReuseAfterEosAndFailedForward);
    RegistryTest("generate_until_eos", GenerateUntilEos);
    RegistryTest("generate_prompt_history", GenerateWithPromptHistory);
    RegistryTest("generate_one_random_sequence", GenerateWithOneRandomSequence);
    RegistryTest("generate_invalid_request", InvalidGenerationRequest);
  }
} generate_tests;

} // namespace
