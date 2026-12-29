#include "../include/mini-llama/generate.h"

#include <stdexcept>

#include "../include/mini-llama/forward.h"

namespace mini_llama {

std::vector<int> Generate(const MiniLlamaModel& model,
                          const std::vector<int>& prompt, int n_predict,
                          const SamplingParams& params, int eos_id) {
  const ModelConfig& c = model.config;
  if (prompt.empty() || n_predict < 0) {
    throw std::invalid_argument("Generate: empty prompt or negative n_predict");
  }
  if (n_predict > c.max_seq_len ||
      prompt.size() > static_cast<std::size_t>(c.max_seq_len - n_predict)) {
    throw std::out_of_range("Generate: request exceeds context window");
  }
  if (n_predict == 0) {
    return {};
  }

  KVCache cache(c.n_layers, c.max_seq_len, c.n_kv_heads, c.head_dim);
  MiniSampler sampler(params);
  Tensor logits = ForwardBatch(model, prompt, 0, cache);

  // 提示词末位已经给出首个预测，只有还要继续生成时才回送新 token。
  std::vector<int> generated;
  generated.reserve(n_predict);
  int pos = static_cast<int>(prompt.size());
  for (int step = 0; step < n_predict; ++step) {
    const int next = sampler.Sample(logits, params);
    generated.push_back(next);
    if (next == eos_id || step + 1 == n_predict) {
      break;
    }
    logits = ForwardToken(model, next, pos++, cache);
  }
  return generated;
}

}  // namespace mini_llama
