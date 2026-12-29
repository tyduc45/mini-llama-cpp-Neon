#include "mini-llama/forward.h"
#include "test_main.h"

#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

using mini_llama::AttentionForward;
using mini_llama::ForwardBatch;
using mini_llama::ForwardLayer;
using mini_llama::ForwardToken;
using mini_llama::KVCache;
using mini_llama::LayerWeights;
using mini_llama::MiniLlamaModel;
using mini_llama::ModelConfig;
using mini_llama::QuantizedTensor;
using mini_llama::RopeType;
using mini_llama::Tensor;

bool FirstTokenMha() {
  KVCache cache(1, 1, 2, 3);
  Tensor q({2, 3}, 1.0f);
  Tensor k({2, 3}, 2.0f);
  Tensor v({2, 3});
  v.data = {1, 2, 3, 4, 5, 6};
  const Tensor out = AttentionForward(q, k, v, 0, 0, cache);
  MINI_LLAMA_ASSERT_EQ(out.shape, q.shape);
  MINI_LLAMA_ASSERT_EQ(out.data, v.data);
  MINI_LLAMA_ASSERT_EQ(cache.keys.data, k.data);
  MINI_LLAMA_ASSERT_EQ(cache.values.data, v.data);
  return true;
}

bool GroupedQueries() {
  KVCache cache(2, 3, 2, 2);
  Tensor q({4, 2});
  q.data = {1, 0, -1, 0, 0, 0, 0, 1};
  Tensor k({2, 2});
  Tensor v({2, 2});
  v.data = {0, 4, 10, 14};
  // 其他层和未来位置不能参与当前层的计算。
  Tensor sentinel({2, 2}, 100.0f);
  cache.Write(0, 0, k, sentinel);
  cache.Write(1, 2, k, sentinel);
  const Tensor first = AttentionForward(q, k, v, 0, 1, cache);
  MINI_LLAMA_ASSERT_EQ(first.data, std::vector<float>({0, 4, 0, 4, 10, 14, 10, 14}));

  // 除以 sqrt(2) 后，当前 token 的分数分别为 ln(3)、-ln(3)、0、ln(3)。
  // 历史分数为 0，当前 token 的权重依次为 3/4、1/4、1/2、3/4。
  const float gain = std::sqrt(2.0f) * std::log(3.0f);
  k.data = {gain, 0, 0, gain};
  v.data = {4, 0, 14, 10};
  const Tensor out = AttentionForward(q, k, v, 1, 1, cache);
  const std::vector<float> expected = {3, 1, 1, 3, 12, 12, 13, 11};
  MINI_LLAMA_ASSERT_EQ(out.shape, q.shape);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(out.data[i]));
    MINI_LLAMA_ASSERT_NEAR(out.data[i], expected[i], 1e-5f);
  }
  MINI_LLAMA_ASSERT_EQ(cache.ValuePtr(1, 2, 0)[0], 100.0f);
  return true;
}

bool SharedKvLongerHistory() {
  KVCache cache(1, 3, 1, 1);
  Tensor q({3, 1});
  q.data = {1, 0, -1};
  Tensor k({1, 1});
  Tensor v({1, 1});
  Tensor out;
  for (int pos = 0; pos < 3; ++pos) {
    k.data[0] = 1000.0f * pos;
    v.data[0] = 3.0f * pos;
    out = AttentionForward(q, k, v, pos, 0, cache);
  }
  // 正、零、负查询分别选中末项、均值和首项。
  MINI_LLAMA_ASSERT_EQ(out.data, std::vector<float>({6, 3, 0}));
  return true;
}

bool RejectInvalidInputsBeforeWrite() {
  KVCache cache(1, 1, 2, 2);
  Tensor kv({2, 2}, 1.0f);
  Tensor q({4, 2});
  MINI_LLAMA_ASSERT_THROWS_WITH(
      AttentionForward(Tensor({3, 2}), kv, kv, 0, 0, cache),
      std::invalid_argument, "n_kv_heads");
  MINI_LLAMA_ASSERT_THROWS_WITH(
      AttentionForward(Tensor({4, 3}), kv, kv, 0, 0, cache),
      std::invalid_argument, "head_dim");
  MINI_LLAMA_ASSERT_THROWS_WITH(
      AttentionForward(q, kv, Tensor({1, 2}), 0, 0, cache),
      std::out_of_range, "head_dim");
  MINI_LLAMA_ASSERT_THROWS_WITH(AttentionForward(q, kv, kv, 1, 0, cache),
                                std::out_of_range, "out of range");
  q.data.pop_back();
  MINI_LLAMA_ASSERT_THROWS_WITH(AttentionForward(q, kv, kv, 0, 0, cache),
                                std::runtime_error, "storage");
  MINI_LLAMA_ASSERT_EQ(cache.keys.data, std::vector<float>(4, 0.0f));
  MINI_LLAMA_ASSERT_EQ(cache.values.data, std::vector<float>(4, 0.0f));
  return true;
}

ModelConfig TinyConfig() {
  ModelConfig c;
  c.dim = 4;
  c.hidden_dim = 5;
  c.n_heads = 2;
  c.n_kv_heads = 1;
  c.head_dim = 4;
  c.rope_theta = 16.0f;
  c.rms_norm_eps = 0.001f;
  return c;
}

Tensor Sample(const std::vector<int> &shape, int seed) {
  Tensor t(shape);
  for (float &v : t.data) {
    seed = (seed * 17 + 3) % 101;
    v = (seed - 50) / 80.0f;
  }
  return t;
}

LayerWeights TinyWeights(bool bias) {
  LayerWeights w;
  w.attention_norm = QuantizedTensor{Tensor({4}, 1.0f)};
  w.wq = QuantizedTensor{Sample({8, 4}, 1)};
  w.wk = QuantizedTensor{Sample({4, 4}, 2)};
  w.wv = QuantizedTensor{Sample({4, 4}, 3)};
  w.wo = QuantizedTensor{Sample({4, 8}, 4)};
  w.ffn_norm = QuantizedTensor{Tensor({4}, 0.75f)};
  w.w_gate = QuantizedTensor{Sample({5, 4}, 5)};
  w.w_up = QuantizedTensor{Sample({5, 4}, 6)};
  w.w_down = QuantizedTensor{Sample({4, 5}, 7)};
  if (bias) {
    w.bq = QuantizedTensor{Sample({8}, 8)};
    w.bk = QuantizedTensor{Sample({4}, 9)};
    w.bv = QuantizedTensor{Sample({4}, 10)};
  }
  return w;
}

bool CheckLayer(RopeType type, bool bias, const std::vector<float> &expected) {
  ModelConfig c = TinyConfig();
  c.rope_type = type;
  const LayerWeights w = TinyWeights(bias);
  KVCache cache(2, 2, 1, 4);
  const Tensor first = ForwardLayer(Sample({4}, 11), w, c, 0, 1, cache);
  const Tensor second = ForwardLayer(Sample({4}, 12), w, c, 1, 1, cache);
  MINI_LLAMA_ASSERT_EQ(first.shape, std::vector<int>({4}));
  MINI_LLAMA_ASSERT_EQ(second.shape, first.shape);
  MINI_LLAMA_ASSERT_EQ(cache.KeyPtr(0, 1, 0)[0], 0.0f);
  for (int i = 0; i < c.dim; ++i) {
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(second.data[i]));
    MINI_LLAMA_ASSERT_NEAR(second.data[i], expected[i], 2e-6f);
  }
  return true;
}

bool LayerMatchesReference() {
  // 固定权重和连续两个 token，核对 ref 的第二步输出，覆盖历史 K、V 的复用。
  return CheckLayer(RopeType::kNormal, false,
                    {0.57758993f, 3.22411776f, -0.93227398f, -2.52111864f}) &&
         CheckLayer(RopeType::kNeoX, false,
                    {0.55382454f, 2.99368548f, -0.77990460f, -2.39138031f}) &&
         CheckLayer(RopeType::kNormal, true,
                    {0.69253987f, 3.39277554f, -0.93525595f, -2.04929376f}) &&
         CheckLayer(RopeType::kNeoX, true,
                    {0.71956533f, 3.21252203f, -0.77682430f, -2.02523851f});
}

bool LayerResiduals() {
  ModelConfig c = TinyConfig();
  LayerWeights w = TinyWeights(false);
  KVCache cache(1, 1, 1, 4);
  const Tensor x = Sample({4}, 11);
  w.wo = QuantizedTensor{Tensor({4, 8})};
  w.w_down = QuantizedTensor{Tensor({4, 5})};
  const Tensor out = ForwardLayer(x, w, c, 0, 0, cache);
  MINI_LLAMA_ASSERT_EQ(out.data, x.data);
  return true;
}

bool LayerRejectsInvalidWeights() {
  const ModelConfig c = TinyConfig();
  LayerWeights w = TinyWeights(false);
  KVCache cache(1, 1, 1, 4);
  const Tensor x = Sample({4}, 11);
  w.bk = QuantizedTensor{Tensor({8})};
  MINI_LLAMA_ASSERT_THROWS_WITH(ForwardLayer(x, w, c, 0, 0, cache),
                                std::invalid_argument, "bias");
  w.bk = QuantizedTensor{};
  w.w_down = QuantizedTensor{Tensor({5, 4})};
  MINI_LLAMA_ASSERT_THROWS_WITH(ForwardLayer(x, w, c, 0, 0, cache),
                                std::invalid_argument, "w_down");
  w.w_down = QuantizedTensor{Tensor({4, 5})};
  w.wq.OwnedTensor().data.pop_back();
  MINI_LLAMA_ASSERT_THROWS_WITH(ForwardLayer(x, w, c, 0, 0, cache),
                                std::runtime_error, "storage");
  MINI_LLAMA_ASSERT_EQ(cache.keys.data, std::vector<float>(4, 0.0f));
  MINI_LLAMA_ASSERT_EQ(cache.values.data, std::vector<float>(4, 0.0f));
  return true;
}

MiniLlamaModel TinyModel() {
  MiniLlamaModel model;
  model.config = TinyConfig();
  model.config.vocab_size = 6;
  model.token_embedding = QuantizedTensor{Sample({6, 4}, 11)};
  model.layers = {TinyWeights(false), TinyWeights(true)};
  model.final_norm = QuantizedTensor{Sample({4}, 12)};
  model.lm_head = QuantizedTensor{Sample({6, 4}, 13)};
  return model;
}

bool LogitsMatchReference() {
  const auto model = TinyModel();
  KVCache cache(2, 4, 1, 4);
  const Tensor prompt = ForwardBatch(model, {2, 1, 5}, 0, cache);
  const Tensor next = ForwardToken(model, 2, 3, cache);

  // ref 用相同的两层权重处理提示词，再把贪心选中的 token 2 送回位置 3。
  const float prefill[] = {-0.25728256f, -0.21582213f, 0.32232136f,
                           0.27108419f, 0.16924849f, -0.25728256f};
  const float decode[] = {-0.20585290f, -0.24668267f, 0.25931656f,
                          0.26634032f, 0.22078940f, -0.20585290f};
  MINI_LLAMA_ASSERT_EQ(prompt.shape, std::vector<int>({6}));
  MINI_LLAMA_ASSERT_EQ(next.shape, prompt.shape);
  for (int i = 0; i < model.config.vocab_size; ++i) {
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(prompt.data[i]));
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(next.data[i]));
    MINI_LLAMA_ASSERT_NEAR(prompt.data[i], prefill[i], 2e-6f);
    MINI_LLAMA_ASSERT_NEAR(next.data[i], decode[i], 2e-6f);
  }
  return true;
}

bool InvalidTokenInputs() {
  auto model = TinyModel();
  KVCache cache(2, 4, 1, 4);
  MINI_LLAMA_ASSERT_THROWS_WITH(ForwardBatch(model, {}, 0, cache),
                                std::invalid_argument, "empty");
  MINI_LLAMA_ASSERT_THROWS_WITH(ForwardToken(model, 6, 0, cache),
                                std::out_of_range, "token id");
  MINI_LLAMA_ASSERT_THROWS_WITH(ForwardToken(model, 0, -1, cache),
                                std::out_of_range, "position");
  model.lm_head.OwnedTensor().data.pop_back();
  MINI_LLAMA_ASSERT_THROWS_WITH(ForwardToken(model, 0, 0, cache),
                                std::runtime_error, "storage");
  MINI_LLAMA_ASSERT_EQ(cache.keys.data, std::vector<float>(32, 0.0f));
  return true;
}

struct ForwardTestRegistrar {
  ForwardTestRegistrar() {
    RegistryTest("attention_first_token_mha", FirstTokenMha);
    RegistryTest("attention_grouped_queries", GroupedQueries);
    RegistryTest("attention_shared_kv_history", SharedKvLongerHistory);
    RegistryTest("attention_invalid_inputs", RejectInvalidInputsBeforeWrite);
    RegistryTest("forward_layer_matches_reference", LayerMatchesReference);
    RegistryTest("forward_layer_residuals", LayerResiduals);
    RegistryTest("forward_layer_invalid_weights", LayerRejectsInvalidWeights);
    RegistryTest("forward_logits_match_reference", LogitsMatchReference);
    RegistryTest("forward_invalid_token_inputs", InvalidTokenInputs);
  }
} forward_test_registrar;

} // namespace
