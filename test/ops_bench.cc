#include "mini-llama/ops_optimized.h"
#include "mini-llama/thread_pool.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using mini_llama::Tensor;
using Operator = Tensor (*)(const Tensor &, const Tensor &);
using Clock = std::chrono::steady_clock;
constexpr int kLinearRounds = 101;

void Check(const Tensor &actual, const Tensor &expected) {
  if (actual.shape != expected.shape || actual.data != expected.data) {
    throw std::runtime_error("operator output differs from the naive reference");
  }
}

double Measure(Operator op, const Tensor &x, const Tensor &weight, const Tensor &expected) {
  const auto start = Clock::now();
  const Tensor result = op(x, weight);
  const auto stop = Clock::now();
  Check(result, expected);
  return std::chrono::duration<double, std::micro>(stop - start).count();
}

template <int Rounds, std::size_t N>
void Compare(const char *name, const Tensor &x, const Tensor &weight,
             const std::array<Operator, N> &ops) {
  const Tensor expected = ops[0](x, weight);
  for (std::size_t i = 1; i < N; ++i) {
    Check(ops[i](x, weight), expected);
  }
  std::array<std::array<double, Rounds>, N> samples{};
  for (int r = 0; r < Rounds; ++r) {
    for (std::size_t offset = 0; offset < N; ++offset) {
      const auto i = (r + offset) % N;
      samples[i][r] = Measure(ops[i], x, weight, expected);
    }
  }
  std::array<double, N> us{};
  for (std::size_t i = 0; i < N; ++i) {
    std::sort(samples[i].begin(), samples[i].end());
    us[i] = samples[i][Rounds / 2];
  }
  std::cout << name << " k=" << x.shape[1] << " n=" << expected.shape[1]
            << " rounds=" << Rounds
            << " naive_us=" << us[0] << " threaded_us=" << us[1]
            << " speedup=" << us[0] / us[1] << "x";
  if constexpr (N == 4) {
    std::cout << " simd_us=" << us[2] << " threaded_simd_us=" << us[3]
              << " simd_vs_naive=" << us[0] / us[2] << "x"
              << " threaded_simd_vs_naive=" << us[0] / us[3] << "x"
              << " threaded_simd_vs_threaded=" << us[1] / us[3] << "x"
              << " threaded_simd_vs_simd=" << us[2] / us[3] << "x";
  }
  std::cout << std::endl;
}

void Run(int k, int n, bool include_matmul) {
  Tensor x({1, k});
  Tensor weight({n, k});
  for (int w = 0; w < k; ++w) {
    x.data[w] = (w % 13 - 6) * 0.25f;
  }
  for (int j = 0; j < n; ++j) {
    for (int w = 0; w < k; ++w) {
      weight.data[j * k + w] = ((w + 3 * j) % 19 - 9) * 0.125f;
    }
  }
  Compare<kLinearRounds>("Linear", x, weight,
      std::array{mini_llama::LinearNaive, mini_llama::LinearThreaded,
                 mini_llama::LinearSimd, mini_llama::LinearThreadedSimd});
  if (include_matmul) {
    Tensor b({k, n});
    for (int w = 0; w < k; ++w) {
      for (int j = 0; j < n; ++j) {
        b.data[w * n + j] = weight.data[j * k + w];
      }
    }
    Compare<11>("Matmul", x, b,
                std::array{mini_llama::MatmulNaive, mini_llama::MatmulThreaded});
  }
}
} // namespace

int main(int argc, char **argv) {
  const bool linear_only = argc == 2 && std::string(argv[1]) == "--linear-only";
  if (argc > 1 && !linear_only) {
    std::cerr << "Usage: ops_bench [--linear-only]" << std::endl;
    return 2;
  }
  std::cout << std::fixed << std::setprecision(3)
            << "m=1 workers=" << mini_llama::GetThreadPool().Size()
            << " median after warm-up" << std::endl;
  Run(3, 2, !linear_only);
  Run(3, 4096, !linear_only);
  Run(128, 128, false);
  Run(256, 1024, false);
  Run(1024, 1024, false);
  Run(1024, 4096, !linear_only);
  Run(1025, 4096, false);
  Run(4096, 4096, !linear_only);
}
