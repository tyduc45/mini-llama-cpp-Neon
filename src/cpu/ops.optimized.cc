#include <algorithm>

#include "mini-llama/cpu/ops_optimized.h"
#include "mini-llama/cpu/thread_pool.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define MINI_LLAMA_USE_NEON 1
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MINI_LLAMA_USE_AVX2 1
#endif

namespace mini_llama {

#ifdef MINI_LLAMA_TEST_WORKERS
void RecordOutputWorker(int index);
#endif

Tensor MatmulNaive(const Tensor& a, const Tensor& b) {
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

Tensor MatmulThreaded(const Tensor& a, const Tensor& b) {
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

// ---------------------------------------------------------------------------
// SIMD dot-product helpers (platform-specific)
// ---------------------------------------------------------------------------

#ifdef MINI_LLAMA_USE_NEON
static float DotSimdNeon(const float* a, const float* b, int n) {
  float32x4_t sum = vdupq_n_f32(0.0f);
  int i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t va = vld1q_f32(a + i);
    float32x4_t vb = vld1q_f32(b + i);
    sum = vfmaq_f32(sum, va, vb);
  }
  float32x2_t r = vadd_f32(vget_low_f32(sum), vget_high_f32(sum));
  r = vpadd_f32(r, r);
  float result = vget_lane_f32(r, 0);
  for (; i < n; ++i) {
    result += a[i] * b[i];
  }
  return result;
}
#endif

#ifdef MINI_LLAMA_USE_AVX2
static float DotSimdAvx2(const float* a, const float* b, int n) {
  __m256 sum = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m256 vb = _mm256_loadu_ps(b + i);
    sum = _mm256_fmadd_ps(va, vb, sum);
  }
  // Horizontal reduce
  __m128 sum_lo = _mm256_castps256_ps128(sum);
  __m128 sum_hi = _mm256_extractf128_ps(sum, 1);
  sum_lo = _mm_add_ps(sum_lo, sum_hi);
  sum_lo = _mm_hadd_ps(sum_lo, sum_lo);
  sum_lo = _mm_hadd_ps(sum_lo, sum_lo);
  float result = _mm_cvtss_f32(sum_lo);
  for (; i < n; ++i) {
    result += a[i] * b[i];
  }
  return result;
}
#endif

static float DotSimd(const float* a, const float* b, int n) {
#if defined(MINI_LLAMA_USE_AVX2)
  return DotSimdAvx2(a, b, n);
#elif defined(MINI_LLAMA_USE_NEON)
  return DotSimdNeon(a, b, n);
#else
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
#endif
}

Tensor LinearNaive(const Tensor& x, const Tensor& weight) {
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
Tensor LinearThreaded(const Tensor& x, const Tensor& weight) {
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
Tensor LinearSimd(const Tensor& x, const Tensor& weight) {
  int in_features = weight.shape[1];
  int out_features = weight.shape[0];
  bool is_1d = x.shape.size() == 1;
  Tensor result(is_1d ? std::vector<int>{out_features}
                      : std::vector<int>{1, out_features},
                0.0f);
  for (int j = 0; j < out_features; j++) {
    result.data[j] = DotSimd(x.data.data(),
                             weight.data.data() + j * in_features, in_features);
  }
  return result;
}
Tensor LinearThreadedSimd(const Tensor& x, const Tensor& weight) {
  int in_features = weight.shape[1];
  int out_features = weight.shape[0];
  bool is_1d = x.shape.size() == 1;
  Tensor result(is_1d ? std::vector<int>{out_features}
                      : std::vector<int>{1, out_features},
                0.0f);
  // 窄投影的每个输出只算一次点积，避免给线程池提交大量小任务。
  auto& pool = GetThreadPool();
  const int chunk = std::max(64, (out_features - 1) / (4 * pool.Size()) + 1);
  parallel_for_chunks(pool, 0, out_features, chunk, [&](int first, int count) {
    for (int j = first; j < first + count; ++j) {
      result.data[j] = DotSimd(x.data.data(),
                               weight.data.data() + j * in_features, in_features);
#ifdef MINI_LLAMA_TEST_WORKERS
      RecordOutputWorker(j);
#endif
    }
  });
  return result;
}
}  // namespace mini_llama
