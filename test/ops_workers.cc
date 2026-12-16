#include "mini-llama/ops_optimized.h"
#include "mini-llama/thread_pool.h"
#include "test_main.h"

#include <iostream>
#include <map>
#include <thread>
#include <vector>

namespace mini_llama {
namespace {
// 测试在调用前分配好记录槽。每个输出元素只由计算它的线程写入。
std::vector<std::thread::id> owners;
} // namespace

void RecordOutputWorker(int index) {
  owners.at(index) = std::this_thread::get_id();
}

namespace {
bool CheckWorkers(const char *name, int outputs,
                  Tensor (*op)(const Tensor &, const Tensor &)) {
  constexpr int k = 1024;
  const Tensor x({1, k}, 1.0f);
  const Tensor weight(op == MatmulThreaded ? std::vector<int>{k, outputs}
                                           : std::vector<int>{outputs, k}, 0.5f);
  owners.assign(outputs, std::thread::id{});
  const Tensor result = op(x, weight);

  const std::vector<int> shape{1, outputs};
  MINI_LLAMA_ASSERT_EQ(result.shape, shape);
  std::map<std::thread::id, int> counts;
  for (int i = 0; i < outputs; ++i) {
    MINI_LLAMA_ASSERT_EQ(result.data.at(i), k * 0.5f);
    MINI_LLAMA_ASSERT_TRUE(owners[i] != std::thread::id{});
    MINI_LLAMA_ASSERT_TRUE(owners[i] != std::this_thread::get_id());
    ++counts[owners[i]];
  }

  const int capacity = GetThreadPool().Size();
  std::cout << name << " outputs=" << outputs << " workers=" << counts.size()
            << "/" << capacity << " outputs_per_worker=";
  for (const auto &entry : counts) {
    std::cout << ' ' << entry.second;
  }
  std::cout << '\n';

  MINI_LLAMA_ASSERT_TRUE(counts.size() <= static_cast<std::size_t>(capacity));
  if (outputs > 1 && capacity > 1) {
    MINI_LLAMA_ASSERT_TRUE(counts.size() > 1);
  }
  return true;
}

struct WorkerTests {
  WorkerTests() {
    RegistryTest("matmul_output_workers", [] {
      return CheckWorkers("Matmul", 1, MatmulThreaded) &&
             CheckWorkers("Matmul", 4096, MatmulThreaded);
    });
    RegistryTest("linear_output_workers", [] {
      return CheckWorkers("Linear", 1, LinearThreaded) &&
             CheckWorkers("Linear", 4096, LinearThreaded);
    });
    RegistryTest("linear_threaded_simd_output_workers", [] {
      return CheckWorkers("LinearThreadedSimd", 1, LinearThreadedSimd) &&
             CheckWorkers("LinearThreadedSimd", 4096, LinearThreadedSimd);
    });
  }
} worker_tests;
} // namespace
} // namespace mini_llama
