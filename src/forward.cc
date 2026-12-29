#include "../include/mini-llama/forward.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

#include "../include/mini-llama/ops.h"
#include "../include/mini-llama/thread_pool.h"
#include "../include/mini-llama/validation.h"

namespace mini_llama {

Tensor AttentionForward(const Tensor& q, const Tensor& k, const Tensor& v,
                        int pos, int layer, KVCache& kv_cache) {
  if (q.num_dims() != 2 || k.num_dims() != 2 || q.shape[1] != k.shape[1]) {
    throw std::invalid_argument(
        "AttentionForward: expected 2D Q and K with the same head_dim");
  }
  q.ValidateStorage("AttentionForward Q");
  const int n_heads = q.shape[0];
  const int n_kv_heads = k.shape[0];
  const int head_dim = q.shape[1];
  if (n_kv_heads <= 0 || n_heads % n_kv_heads != 0) {
    throw std::invalid_argument(
        "AttentionForward: n_heads must be divisible by positive n_kv_heads");
  }

  // Write 校验 K、V 和缓存形状。所有查询头都要读到当前 token。
  kv_cache.Write(layer, pos, k, v);
  const int group_size = n_heads / n_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  Tensor attn_out(q.shape);

  parallel_for(0, n_heads, [&](int h) {
    const int kv_head = h / group_size;
    const std::size_t offset = static_cast<std::size_t>(h) * head_dim;
    const float* query = q.data.data() + offset;
    Tensor scores({pos + 1});
    for (int t = 0; t <= pos; ++t) {
      const float* key = kv_cache.KeyPtr(layer, t, kv_head);
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) {
        dot += query[d] * key[d];
      }
      scores.data[t] = dot * scale;
    }

    // GQA: 同组查询头共享 K、V，各自计算概率，只写自己的输出行。
    const Tensor probs = Softmax(scores);
    float* out = attn_out.data.data() + offset;
    for (int t = 0; t <= pos; ++t) {
      const float* value = kv_cache.ValuePtr(layer, t, kv_head);
      for (int d = 0; d < head_dim; ++d) {
        out[d] += probs.data[t] * value[d];
      }
    }
  });
  return attn_out;
}

namespace {

void RequireShape(const Tensor& t, std::initializer_list<int> expected,
                  const char* name) {
  if (!std::equal(t.shape.begin(), t.shape.end(), expected.begin(),
                  expected.end())) {
    throw std::invalid_argument(std::string("forward: bad shape for ") + name);
  }
  t.ValidateStorage(name);
}

void RequireShape(const QuantizedTensor& weight,
                  std::initializer_list<int> expected, const char* name) {
  const auto& shape = weight.Shape();
  if (!std::equal(shape.begin(), shape.end(), expected.begin(),
                  expected.end())) {
    throw std::invalid_argument(std::string("forward: bad shape for ") + name);
  }
  weight.ValidateStorage();
}

void ValidateLayer(const Tensor& x, const LayerWeights& w,
                   const ModelConfig& c) {
  if (c.dim <= 0 || c.hidden_dim <= 0 || c.head_dim <= 0 ||
      c.head_dim % 2 != 0 || c.n_heads <= 0 || c.n_kv_heads <= 0 ||
      c.n_heads % c.n_kv_heads != 0 ||
      c.n_heads > std::numeric_limits<int>::max() / c.head_dim) {
    throw std::invalid_argument(
        "ForwardLayer: invalid dimensions or head counts");
  }
  if (!validation::IsNonnegativeFinite(c.rms_norm_eps)) {
    throw std::invalid_argument("ForwardLayer: invalid rms_norm_eps");
  }

  // 在写入 KV 前校验整层，避免 FFN 权重错误留下半步推理的缓存。
  const int q_dim = c.n_heads * c.head_dim;
  const int kv_dim = c.n_kv_heads * c.head_dim;
  RequireShape(x, {c.dim}, "x");
  RequireShape(w.attention_norm, {c.dim}, "attention_norm");
  RequireShape(w.wq, {q_dim, c.dim}, "wq");
  RequireShape(w.wk, {kv_dim, c.dim}, "wk");
  RequireShape(w.wv, {kv_dim, c.dim}, "wv");
  RequireShape(w.wo, {c.dim, q_dim}, "wo");
  RequireShape(w.ffn_norm, {c.dim}, "ffn_norm");
  RequireShape(w.w_gate, {c.hidden_dim, c.dim}, "w_gate");
  RequireShape(w.w_up, {c.hidden_dim, c.dim}, "w_up");
  RequireShape(w.w_down, {c.dim, c.hidden_dim}, "w_down");
}

void AddInPlace(Tensor& out, const Tensor& delta) {
  for (std::size_t i = 0; i < out.size(); ++i) {
    out.data[i] += delta.data[i];
  }
}

Tensor ProjectHeads(const Tensor& h, const QuantizedTensor& weight,
                    const QuantizedTensor& bias, int heads, int head_dim) {
  Tensor projected = Linear(h, weight.OwnedTensor());
  if (!bias.Empty()) {
    RequireShape(bias, {heads * head_dim}, "QKV bias");
    AddInPlace(projected, bias.OwnedTensor());
  }
  // Linear 的输出按头连续存放，分头只需修改形状。
  projected.shape = {heads, head_dim};
  return projected;
}

Tensor FfnForward(const Tensor& h, const LayerWeights& w) {
  const Tensor gate = Linear(h, w.w_gate.OwnedTensor());
  const Tensor up = Linear(h, w.w_up.OwnedTensor());
  return Linear(SwiGlu(gate, up), w.w_down.OwnedTensor());
}

}  // namespace

Tensor ForwardLayer(const Tensor& x, const LayerWeights& w,
                    const ModelConfig& c, int pos, int layer,
                    KVCache& kv_cache) {
  if (layer < 0 || layer >= c.n_layers || pos < 0 || pos >= c.max_seq_len) {
    throw std::out_of_range("ForwardLayer: layer or position out of range");
  }
  ValidateLayer(x, w, c);

  // attention projection calculate q k v
  const Tensor h = RmsNorm(x, w.attention_norm.OwnedTensor(), c.rms_norm_eps);
  Tensor q = ProjectHeads(h, w.wq, w.bq, c.n_heads, c.head_dim);
  Tensor k = ProjectHeads(h, w.wk, w.bk, c.n_kv_heads, c.head_dim);
  const Tensor v = ProjectHeads(h, w.wv, w.bv, c.n_kv_heads, c.head_dim);
  Rope(q, k, pos, c.rope_theta, c.rope_type);

  // attention calculation
  Tensor attn = AttentionForward(q, k, v, pos, layer, kv_cache);
  attn.shape = {c.n_heads * c.head_dim};
  Tensor x_attn = Linear(attn, w.wo.OwnedTensor());
  AddInPlace(x_attn, x);

  // nural network calculation
  const Tensor h2 = RmsNorm(x_attn, w.ffn_norm.OwnedTensor(), c.rms_norm_eps);
  Tensor out = FfnForward(h2, w);
  AddInPlace(out, x_attn);
  return out;
}

Tensor ForwardToken(const MiniLlamaModel& model, int token, int pos,
                    KVCache& kv_cache) {
  const ModelConfig& c = model.config;
  if (token < 0 || token >= c.vocab_size) {
    throw std::out_of_range("ForwardToken: token id out of range");
  }
  if (pos < 0 || pos >= c.max_seq_len) {
    throw std::out_of_range("ForwardToken: position out of range");
  }
  if (c.n_layers <= 0 ||
      model.layers.size() != static_cast<std::size_t>(c.n_layers)) {
    throw std::invalid_argument("ForwardToken: invalid layer count");
  }
  RequireShape(model.token_embedding, {c.vocab_size, c.dim}, "token_embedding");
  RequireShape(model.final_norm, {c.dim}, "final_norm");
  RequireShape(model.lm_head, {c.vocab_size, c.dim}, "lm_head");

  Tensor x = model.token_embedding.ReadRow(token);
  for (int layer = 0; layer < c.n_layers; ++layer) {
    x = ForwardLayer(x, model.layers[layer], c, pos, layer, kv_cache);
  }
  const auto h = RmsNorm(x, model.final_norm.OwnedTensor(), c.rms_norm_eps);
  return Linear(h, model.lm_head.OwnedTensor());
}

Tensor ForwardBatch(const MiniLlamaModel& model, const std::vector<int>& tokens,
                    int start_pos, KVCache& kv_cache) {
  if (tokens.empty()) {
    throw std::invalid_argument("ForwardBatch: empty batch");
  }
  const int limit = model.config.max_seq_len;
  if (start_pos < 0 || start_pos >= limit ||
      tokens.size() > static_cast<std::size_t>(limit - start_pos)) {
    throw std::out_of_range("ForwardBatch: positions exceed context window");
  }

  Tensor logits;
  int pos = start_pos;
  for (int token : tokens) {
    logits = ForwardToken(model, token, pos++, kv_cache);
  }
  return logits;
}

}  // namespace mini_llama
