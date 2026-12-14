#include "../include/mini-llama/ops_optimized.h"
#include "../include/mini-llama/thread_pool.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define MINI_LLAMA_USE_NEON_
#endif

#if defined(__AVX2__) || defined(__FMA__)
#include <immintrin.h>
#define MINI_LLAMA_USE_AVX2_
#endif

namespace mini_llama {

#ifdef MINI_LLAMA_TEST_WORKERS
void RecordOutputWorker(int index);
#endif

Tensor MatmulNaive(const Tensor &a, const Tensor &b) {
  const int m = a.shape[0];
  const int k = a.shape[1];
  const int n = b.shape[1];
  Tensor c{{m, n}, 0.0f};
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      float sum = 0.0f;
      for (int w = 0; w < k; w++) {
        sum += a.at2(i, w) * b.at2(w, j);
      }
      c.at2(i, j) = sum;
    }
  }
  return c;
}

Tensor MatmulThreaded(const Tensor &a, const Tensor &b) {
  const int m = a.shape[0];
  const int k = a.shape[1];
  const int n = b.shape[1];
  Tensor c{{m, n}, 0.0f};
  parallel_for(0, m * n, [&](int idx) {
    int i = idx / n;
    int j = idx % n;
    float sum = 0.0f;
    for (int w = 0; w < k; w++) {
      sum += a.at2(i, w) * b.at2(w, j);
    }
    c.at2(i, j) = sum;
#ifdef MINI_LLAMA_TEST_WORKERS
    RecordOutputWorker(idx);
#endif
  });
  return c;
}

Tensor MatmulSimd(const Tensor &a, const Tensor &b);
Tensor MatmulThreadedSimd(const Tensor &a, const Tensor &b);

Tensor LinearNaive(const Tensor &x, const Tensor &weight) {
  int in_features = weight.shape[1];
  int out_features = weight.shape[0];
  bool is_1d = x.shape.size() == 1;
  Tensor result(is_1d ? std::vector<int>{out_features}
                      : std::vector<int>{1, out_features},
                0.0f);
  for (int j = 0; j < out_features; j++) {
    float sum = 0.0f;
    for (int k = 0; k < in_features; k++) {
      sum += x.data[k] * weight.data[j * in_features + k];
    }
    result.data[j] = sum;
  }
  return result;
}
Tensor LinearThreaded(const Tensor &x, const Tensor &weight) {
  int in_features = weight.shape[1];
  int out_features = weight.shape[0];
  bool is_1d = x.shape.size() == 1;
  Tensor result(is_1d ? std::vector<int>{out_features}
                      : std::vector<int>{1, out_features},
                0.0f);
  parallel_for(0, out_features, [&](int j) {
    float sum = 0.0f;
    for (int k = 0; k < in_features; k++) {
      sum += x.data[k] * weight.data[j * in_features + k];
    }
    result.data[j] = sum;
#ifdef MINI_LLAMA_TEST_WORKERS
    RecordOutputWorker(j);
#endif
  });
  return result;
}
Tensor LinearSimd(const Tensor &x, const Tensor &weight);
Tensor LinearThreadedSimd(const Tensor &x, const Tensor &weight);
} // namespace mini_llama
