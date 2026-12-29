#include "mini-llama/generate.h"
#include "mini-llama/tokenizer.h"
#include "test_main.h"

#include <stdexcept>
#include <vector>

namespace {

using mini_llama::AsciiTokenizer;
using mini_llama::Generate;
using mini_llama::LayerWeights;
using mini_llama::MiniLlamaModel;
using mini_llama::QuantizedTensor;
using mini_llama::Tensor;

MiniLlamaModel AlphabetModel() {
  MiniLlamaModel model;
  auto &c = model.config;
  c.dim = c.hidden_dim = c.head_dim = 2;
  c.n_layers = c.n_heads = c.n_kv_heads = 1;
  c.max_seq_len = 8;
  c.vocab_size = AsciiTokenizer::kVocabSize;

  // 两个残差分支都输出零，让词表投影直接决定 a -> b -> c -> EOS。
  LayerWeights w;
  w.attention_norm = w.ffn_norm = QuantizedTensor{Tensor({2}, 1.0f)};
  w.wq = w.wk = w.wv = w.wo = QuantizedTensor{Tensor({2, 2})};
  w.w_gate = w.w_up = w.w_down = QuantizedTensor{Tensor({2, 2})};
  model.layers = {w};
  model.final_norm = QuantizedTensor{Tensor({2}, 1.0f)};
  model.token_embedding = QuantizedTensor{Tensor({c.vocab_size, 2})};
  model.token_embedding.OwnedTensor().at2('a', 0) = 1;
  model.token_embedding.OwnedTensor().at2('b', 1) = 1;
  model.token_embedding.OwnedTensor().at2('c', 0) = -1;
  model.lm_head = QuantizedTensor{Tensor({c.vocab_size, 2})};
  model.lm_head.OwnedTensor().at2('b', 0) = 1;
  model.lm_head.OwnedTensor().at2('c', 1) = 1;
  model.lm_head.OwnedTensor().at2(AsciiTokenizer().eos_id(), 0) = -1;
  return model;
}

bool GenerateUntilEos() {
  const auto model = AlphabetModel();
  const AsciiTokenizer tokenizer;
  const int eos = tokenizer.eos_id();
  const auto prompt = tokenizer.Encode("a");
  const auto tokens = Generate(model, prompt, 6, {}, eos);
  MINI_LLAMA_ASSERT_EQ(tokenizer.Decode(tokens), "bc<eos>");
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
  model.layers[0].wv.OwnedTensor().at2(0, 0) = 1;
  model.layers[0].wo.OwnedTensor().at2(0, 0) = 3;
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
    model.lm_head.OwnedTensor().at2(id, 0) = 1;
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

struct GenerateTests {
  GenerateTests() {
    RegistryTest("generate_until_eos", GenerateUntilEos);
    RegistryTest("generate_prompt_history", GenerateWithPromptHistory);
    RegistryTest("generate_one_random_sequence", GenerateWithOneRandomSequence);
    RegistryTest("generate_invalid_request", InvalidGenerationRequest);
  }
} generate_tests;

} // namespace
