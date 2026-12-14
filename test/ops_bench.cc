#include "mini-llama/ops_optimized.h"
#include "mini-llama/thread_pool.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using mini_llama::Tensor;
using Operator = Tensor (*)(const Tensor &, const Tensor &);
using Clock = std::chrono::steady_clock;
constexpr int kRounds = 11;

void Check(const Tensor &actual, const Tensor &expected) {
  if (actual.shape != expected.shape || actual.data != expected.data) {
    throw std::runtime_error("threaded and naive results differ");
  }
}

double Measure(Operator op, const Tensor &x, const Tensor &weight, const Tensor &expected) {
  const auto start = Clock::now();
  const Tensor result = op(x, weight);
  const auto stop = Clock::now();
  Check(result, expected);
  return std::chrono::duration<double, std::micro>(stop - start).count();
}

double Median(std::array<double, kRounds> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[kRounds / 2];
}

void Compare(const char *name, Operator naive, Operator threaded,
             const Tensor &x, const Tensor &weight) {
  // 先预热两个实现，计时只覆盖从调用算子到得到结果的过程。
  const Tensor expected = naive(x, weight);
  Check(threaded(x, weight), expected);
  std::array<double, kRounds> serial_us{}, parallel_us{};
  for (int r = 0; r < kRounds; ++r) {
    if (r % 2 == 0) {
      serial_us[r] = Measure(naive, x, weight, expected);
      parallel_us[r] = Measure(threaded, x, weight, expected);
    } else {
      parallel_us[r] = Measure(threaded, x, weight, expected);
      serial_us[r] = Measure(naive, x, weight, expected);
    }
  }
  const double serial = Median(serial_us);
  const double parallel = Median(parallel_us);
  std::cout << name << " k=" << x.shape[1] << " n=" << expected.shape[1]
            << " naive_us=" << serial << " threaded_us=" << parallel
            << " speedup=" << serial / parallel << "x" << std::endl;
}

void Run(int k, int n) {
  Tensor x({1, k});
  Tensor b({k, n});
  Tensor weight({n, k});
  for (int w = 0; w < k; ++w) {
    x.data[w] = (w % 13 - 6) * 0.25f;
    for (int j = 0; j < n; ++j) {
      const float value = ((w + 3 * j) % 19 - 9) * 0.125f;
      b.data[w * n + j] = value;
      weight.data[j * k + w] = value;
    }
  }
  Compare("Matmul", mini_llama::MatmulNaive, mini_llama::MatmulThreaded, x, b);
  Compare("Linear", mini_llama::LinearNaive, mini_llama::LinearThreaded, x, weight);
}
} // namespace

int main() {
  std::cout << std::fixed << std::setprecision(3)
            << "m=1 workers=" << mini_llama::GetThreadPool().Size()
            << " median of " << kRounds << " runs after warm-up" << std::endl;
  Run(3, 2);
  Run(3, 4096);
  Run(1024, 4096);
  Run(4096, 4096);
}
