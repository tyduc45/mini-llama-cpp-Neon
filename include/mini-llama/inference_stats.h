#pragma once

namespace mini_llama {

struct InferenceStats {
  int prompt_tokens = 0;
  int reused_tokens = 0;
  int generated_tokens = 0;
  int decode_tokens = 0;
  double prefill_ms = 0;
  double decode_ms = 0;
  double sample_ms = 0;
  double total_ms = 0;

  double TokensPerSecond() const {
    return total_ms > 0 ? generated_tokens * 1000.0 / total_ms : 0;
  }
};

}  // namespace mini_llama
