#include "../include/mini-llama/thread_pool.h"
#include "test_main.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using mini_llama::parallel_for;
using mini_llama::parallel_for_chunks;
using mini_llama::ThreadPool;
using namespace std::chrono_literals;

bool AutoChunkIndices() {
  ThreadPool pool(2);
  std::atomic<int> hits[20]{};
  parallel_for(pool, -3, 17, [&](int i) {
    if (i < -3 || i >= 17) {
      throw std::runtime_error("index out of range");
    }
    ++hits[i + 3];
  });
  for (auto &hit : hits) {
    MINI_LLAMA_ASSERT_EQ(hit.load(), 1);
  }

  const auto fail = [](int) { throw std::runtime_error("empty range"); };
  parallel_for(pool, 4, 4, fail);
  parallel_for(5, 4, fail);
  return true;
}

bool AutoChunkNested() {
  ThreadPool pool(1);
  int sum = 0;
  parallel_for(pool, 0, 1, [&](int) {
    const auto worker = std::this_thread::get_id();
    parallel_for(pool, 1, 8, [&](int i) {
      if (std::this_thread::get_id() != worker) {
        throw std::runtime_error("nested call switched workers");
      }
      sum += i;
    });
  });
  MINI_LLAMA_ASSERT_EQ(sum, 28);
  return true;
}

bool DefaultPoolLoop() {
  const auto fail = [](int) { throw std::runtime_error("index callback"); };
  MINI_LLAMA_ASSERT_THROWS_WITH(parallel_for(0, 1, fail),
                                std::runtime_error, "index callback");

  std::atomic<int> hits[37]{};
  const auto caller = std::this_thread::get_id();
  parallel_for(0, 37, [&](int i) {
    if (i < 0 || i >= 37 || std::this_thread::get_id() == caller) {
      throw std::runtime_error("wrong index or worker");
    }
    ++hits[i];
  });
  for (auto &hit : hits) {
    MINI_LLAMA_ASSERT_EQ(hit.load(), 1);
  }
  return true;
}

bool ReuseWorkers() {
  ThreadPool pool(2);
  const auto caller = std::this_thread::get_id();
  for (int round = 1; round <= 100; ++round) {
    std::promise<void> ready[2];
    auto first = ready[0].get_future();
    auto second = ready[1].get_future();
    int visits[2] = {};
    parallel_for_chunks(pool, 0, 2, 1, [&](int start, int count) {
      if (start < 0 || start >= 2 || count != 1 ||
          std::this_thread::get_id() == caller) {
        throw std::runtime_error("expected one item per worker");
      }
      // 两个任务互相等待，确保同一个线程不能连续执行两个分块。
      ready[start].set_value();
      auto &other = start == 0 ? second : first;
      if (other.wait_for(3s) != std::future_status::ready) {
        throw std::runtime_error("second worker did not start");
      }
      thread_local int calls = 0;
      visits[start] = ++calls;
    });
    if (round == 50) {
      MINI_LLAMA_ASSERT_THROWS_WITH(
          parallel_for_chunks(
              pool, 0, 1, 1,
              [](int, int) { throw std::runtime_error("failed batch"); }),
          std::runtime_error, "failed batch");
    }
    MINI_LLAMA_ASSERT_EQ(visits[0], round);
    MINI_LLAMA_ASSERT_EQ(visits[1], round);
  }
  return true;
}

bool CoverRangeOnce() {
  ThreadPool pool(3);
  for (int n : {-1, 0, 1, 2, 10}) {
    std::atomic<int> hits[10]{};
    parallel_for_chunks(pool, 0, n, 3, [&](int start, int count) {
      if (start < 0 || count <= 0 || start + count > n) {
        throw std::runtime_error("invalid range");
      }
      for (int i = start; i < start + count; ++i) {
        ++hits[i];
      }
    });
    for (int i = 0; i < n; ++i) {
      MINI_LLAMA_ASSERT_EQ(hits[i].load(), 1);
    }
  }
  return true;
}

bool NestedLoopAndException() {
  ThreadPool pool(1);
  const auto fail = [&](int, int) {
    parallel_for_chunks(pool, 0, 1, 1,
                 [](int, int) { throw std::runtime_error("callback"); });
  };
  MINI_LLAMA_ASSERT_THROWS_WITH(parallel_for_chunks(pool, 0, 1, 1, fail),
                                std::runtime_error, "callback");
  int total = 0;
  parallel_for_chunks(pool, 0, 1, 1, [&](int, int) {
    parallel_for_chunks(pool, 0, 7, 2, [&](int, int count) { total += count; });
  });
  MINI_LLAMA_ASSERT_EQ(total, 7);
  return true;
}

bool UnevenRange() {
  ThreadPool pool(4);
  std::mutex mutex;
  std::vector<std::pair<int, int>> blocks;
  parallel_for_chunks(pool, 0, 11, 3, [&](int start, int count) {
    std::lock_guard<std::mutex> lock(mutex);
    blocks.emplace_back(start, count);
  });
  std::sort(blocks.begin(), blocks.end());
  const std::vector<std::pair<int, int>> expected{
      {0, 3}, {3, 3}, {6, 3}, {9, 2}};
  MINI_LLAMA_ASSERT_EQ(blocks, expected);
  return true;
}

bool NonpositiveRanges() {
  ThreadPool pool(2);
  std::atomic<int> calls{0};
  const auto callback = [&](int, int) { ++calls; };
  parallel_for_chunks(pool, 0, 0, 4, callback);
  parallel_for_chunks(pool, 0, -8, 4, callback);
  MINI_LLAMA_ASSERT_EQ(calls.load(), 0);
  return true;
}

bool FixedChunkTail() {
  ThreadPool pool(10);
  std::mutex mutex;
  std::vector<std::pair<int, int>> blocks;
  std::atomic<int> hits[18]{};
  parallel_for_chunks(pool, 0, 18, 4, [&](int start, int count) {
    if (start < 0 || count <= 0 || count > 4 || start > 18 - count) {
      throw std::runtime_error("invalid chunk");
    }
    for (int i = start; i < start + count; ++i) {
      ++hits[i];
    }
    std::lock_guard<std::mutex> lock(mutex);
    blocks.emplace_back(start, count);
  });
  std::sort(blocks.begin(), blocks.end());
  const std::vector<std::pair<int, int>> expected{
      {0, 4}, {4, 4}, {8, 4}, {12, 4}, {16, 2}};
  MINI_LLAMA_ASSERT_EQ(blocks, expected);
  for (auto &hit : hits) {
    MINI_LLAMA_ASSERT_EQ(hit.load(), 1);
  }
  return true;
}

bool ExplicitPoolReuse() {
  ThreadPool pool(1);
  const auto worker =
      pool.Submit([] { return std::this_thread::get_id(); }).get();
  for (int round = 1; round <= 100; ++round) {
    int visits = 0;
    int next = 5;
    parallel_for_chunks(pool, 4, 5, 1, [&](int, int) {
      thread_local int calls = 0;
      visits = ++calls;
      parallel_for_chunks(pool, 5, 12, 3, [&](int start, int count) {
        if (std::this_thread::get_id() != worker || start != next ||
            count != std::min(3, 12 - start)) {
          throw std::runtime_error("wrong nested worker or chunk");
        }
        next += count;
      });
    });
    MINI_LLAMA_ASSERT_EQ(visits, round);
    MINI_LLAMA_ASSERT_EQ(next, 12);
  }
  return true;
}

bool ExplicitPoolException() {
  ThreadPool pool(1);
  std::atomic<int> completed{0};
  const auto run = [&](int start, int count) {
    if (start == 0) {
      throw std::runtime_error("failed chunk");
    }
    completed += count;
  };
  MINI_LLAMA_ASSERT_THROWS_WITH(parallel_for_chunks(pool, 0, 18, 4, run),
                                std::runtime_error, "failed chunk");
  MINI_LLAMA_ASSERT_EQ(completed.load(), 18 - 4);
  parallel_for_chunks(pool, 1, 5, 4, run);
  MINI_LLAMA_ASSERT_EQ(completed.load(), 18);
  return true;
}

bool FixedChunkBoundaries() {
  ThreadPool pool(2);
  std::mutex mutex;
  std::vector<std::pair<int, int>> blocks;
  const auto record = [&](int start, int count) {
    std::lock_guard<std::mutex> lock(mutex);
    blocks.emplace_back(start, count);
  };
  parallel_for_chunks(pool, 5, 5, 1, record);
  parallel_for_chunks(pool, 6, 5, 1, record);
  parallel_for_chunks(pool, 0, 7, 0, record);
  parallel_for_chunks(pool, 0, 7, -1, record);
  MINI_LLAMA_ASSERT_TRUE(blocks.empty());

  parallel_for_chunks(pool, -3, 9, 3, record);
  parallel_for_chunks(pool, 10, 12, 8, record);
  std::sort(blocks.begin(), blocks.end());
  const std::vector<std::pair<int, int>> expected{
      {-3, 3}, {0, 3}, {3, 3}, {6, 3}, {10, 2}};
  MINI_LLAMA_ASSERT_EQ(blocks, expected);
  return true;
}

bool FixedChunkNestedAndException() {
  ThreadPool pool(1);
  std::atomic<int> completed{0};
  const auto run = [&](int start, int) {
    if (start == 0) {
      throw std::runtime_error("first chunk");
    }
    parallel_for_chunks(pool, 3, 8, 2, [&](int, int count) { completed += count; });
  };
  MINI_LLAMA_ASSERT_THROWS_WITH(parallel_for_chunks(pool, 0, 3, 1, run),
                                std::runtime_error, "first chunk");
  MINI_LLAMA_ASSERT_EQ(completed.load(), 2 * 5);
  return true;
}

bool IndependentPools() {
  ThreadPool first(1);
  ThreadPool second(3);
  std::promise<void> entered, resume;
  auto gate = resume.get_future();
  auto active = first.Submit([&] {
    const auto worker = std::this_thread::get_id();
    entered.set_value();
    if (gate.wait_for(3s) != std::future_status::ready) {
      throw std::runtime_error("second pool did not progress");
    }
    int total = 0;
    parallel_for_chunks(first, 0, 6, 2, [&](int, int count) {
      if (std::this_thread::get_id() != worker) {
        throw std::runtime_error("nested call switched pools");
      }
      total += count;
    });
    return total;
  });

  MINI_LLAMA_ASSERT_EQ(entered.get_future().wait_for(3s),
                       std::future_status::ready);
  std::atomic<int> blocks{0};
  parallel_for_chunks(second, 0, 6, 2, [&](int, int) { ++blocks; });
  resume.set_value();
  MINI_LLAMA_ASSERT_EQ(active.get(), 6);
  MINI_LLAMA_ASSERT_EQ(blocks.load(), 3);
  return true;
}

bool MoreWorkersThanItems() {
  ThreadPool pool(5);
  std::atomic<int> hits[2]{};
  parallel_for_chunks(pool, 0, 2, 1, [&](int start, int count) {
    if (start < 0 || start >= 2 || count != 1) {
      throw std::runtime_error("unexpected block");
    }
    ++hits[start];
  });
  MINI_LLAMA_ASSERT_EQ(hits[0].load(), 1);
  MINI_LLAMA_ASSERT_EQ(hits[1].load(), 1);
  return true;
}

bool ChunkSizeIndependentOfPoolSize() {
  for (int size : {2, 4, 1, 3}) {
    ThreadPool pool(size);
    MINI_LLAMA_ASSERT_EQ(pool.Size(), size);
    std::atomic<int> hits[4]{};
    parallel_for_chunks(pool, 0, 12, 3, [&](int start, int count) {
      if (start < 0 || start >= 12 || start % 3 != 0 || count != 3) {
        throw std::runtime_error("chunk size changed with pool size");
      }
      ++hits[start / 3];
    });
    for (auto &hit : hits) {
      MINI_LLAMA_ASSERT_EQ(hit.load(), 1);
    }
  }
  return true;
}

bool ConcurrentStop() {
  ThreadPool pool(1);
  std::promise<void> entered, release;
  auto gate = release.get_future();
  auto job = pool.Submit([&] {
    entered.set_value();
    if (gate.wait_for(3s) != std::future_status::ready) {
      throw std::runtime_error("timed out waiting for release");
    }
  });
  entered.get_future().wait();
  auto queued = pool.Submit([] { return 42; });

  auto stop = [&] { pool.Stop(); };
  auto first = std::async(std::launch::async, stop);
  auto second = std::async(std::launch::async, stop);
  const auto first_status = first.wait_for(50ms);
  const auto second_status = second.wait_for(50ms);
  release.set_value();
  first.get();
  second.get();
  MINI_LLAMA_ASSERT_EQ(first_status, std::future_status::timeout);
  MINI_LLAMA_ASSERT_EQ(second_status, std::future_status::timeout);
  MINI_LLAMA_ASSERT_EQ(queued.wait_for(0s), std::future_status::ready);
  MINI_LLAMA_ASSERT_EQ(queued.get(), 42);
  job.get();
  return true;
}

bool RejectWorkerStop() {
  ThreadPool pool(1);
  auto attempt = pool.Submit([&] { pool.Stop(); });
  MINI_LLAMA_ASSERT_THROWS_WITH(attempt.get(), std::logic_error, "own worker");
  MINI_LLAMA_ASSERT_EQ(pool.Submit([] { return 42; }).get(), 42);
  return true;
}

bool RejectInvalidCapacity() {
  for (int n : {0, -1}) {
    try {
      ThreadPool invalid(n);
      MINI_LLAMA_ASSERT_FAIL("accepted non-positive capacity");
    } catch (const std::exception &) {
    }
  }
  return true;
}

bool DestroyIdlePool() {
  ThreadPool pool(2);
  std::this_thread::sleep_for(40ms);
  return true;
}

bool StopTwice() {
  ThreadPool pool(2);
  std::this_thread::sleep_for(40ms);
  pool.Stop();
  pool.Stop();
  return true;
}

bool RejectAfterStop() {
  ThreadPool pool(1);
  pool.Stop();
  try {
    pool.Submit([] {});
  } catch (const std::exception &) {
    return true;
  }
  MINI_LLAMA_ASSERT_FAIL("Submit accepted a task after Stop");
}

bool DrainQueue() {
  std::atomic<int> count{0};
  ThreadPool pool(2);
  std::vector<std::future<void>> results;
  for (int i = 0; i < 16; ++i) {
    results.push_back(pool.Submit([&] {
      std::this_thread::sleep_for(5ms);
      ++count;
    }));
  }
  pool.Stop();
  for (auto &result : results) {
    MINI_LLAMA_ASSERT_EQ(result.wait_for(0s), std::future_status::ready);
    result.get();
  }
  MINI_LLAMA_ASSERT_EQ(count.load(), 16);
  return true;
}

bool WakeAndReturnValue() {
  ThreadPool pool(1);
  std::this_thread::sleep_for(60ms);
  auto value = pool.Submit([](int a, int b) { return a + b; }, 2, 3);
  MINI_LLAMA_ASSERT_EQ(value.get(), 2 + 3);
  return true;
}

bool ForwardException() {
  ThreadPool pool(1);
  auto result = pool.Submit([] { throw std::runtime_error("task failed"); });
  MINI_LLAMA_ASSERT_THROWS_WITH(result.get(), std::runtime_error,
                                "task failed");
  return true;
}

bool ConcurrentProducers() {
  constexpr int producers = 4;
  constexpr int per_producer = 32;
  std::atomic<int> hits[producers * per_producer]{};
  ThreadPool pool(2);
  std::vector<std::future<void>> writers;
  for (int i = 0; i < producers; ++i) {
    writers.push_back(std::async(std::launch::async, [&, i] {
      std::vector<std::future<void>> results;
      for (int j = 0; j < per_producer; ++j) {
        const int index = i * per_producer + j;
        results.push_back(pool.Submit([&, index] { ++hits[index]; }));
      }
      for (auto &result : results) {
        result.get();
      }
    }));
  }
  for (auto &writer : writers) {
    writer.get();
  }
  pool.Stop();
  for (auto &hit : hits) {
    MINI_LLAMA_ASSERT_EQ(hit.load(), 1);
  }
  return true;
}

struct ThreadPoolTests {
  ThreadPoolTests() {
    RegistryTest("auto_chunk_indices", AutoChunkIndices);
    RegistryTest("auto_chunk_nested", AutoChunkNested);
    RegistryTest("default_pool_loop", DefaultPoolLoop);
    RegistryTest("parallel_for_reuses_workers", ReuseWorkers);
    RegistryTest("parallel_for_covers_range_once", CoverRangeOnce);
    RegistryTest("parallel_for_nested_and_exception", NestedLoopAndException);
    RegistryTest("parallel_for_uneven_range", UnevenRange);
    RegistryTest("parallel_for_nonpositive_ranges_never_invoke_callback",
                 NonpositiveRanges);
    RegistryTest("parallel_for_skips_empty_chunks_when_workers_exceed_range",
                 MoreWorkersThanItems);
    RegistryTest("chunk_size_independent_of_pool_size",
                 ChunkSizeIndependentOfPoolSize);
    RegistryTest("fixed_chunk_tail", FixedChunkTail);
    RegistryTest("explicit_pool_reuse", ExplicitPoolReuse);
    RegistryTest("explicit_pool_exception", ExplicitPoolException);
    RegistryTest("fixed_chunk_boundaries", FixedChunkBoundaries);
    RegistryTest("fixed_chunk_nested_and_exception",
                 FixedChunkNestedAndException);
    RegistryTest("independent_pools", IndependentPools);
    RegistryTest("concurrent_stop", ConcurrentStop);
    RegistryTest("reject_worker_stop", RejectWorkerStop);
    RegistryTest("capacity", RejectInvalidCapacity);
    RegistryTest("destructor", DestroyIdlePool);
    RegistryTest("stop", StopTwice);
    RegistryTest("reject", RejectAfterStop);
    RegistryTest("drain", DrainQueue);
    RegistryTest("wakeup", WakeAndReturnValue);
    RegistryTest("exception", ForwardException);
    RegistryTest("producers", ConcurrentProducers);
  }
} thread_pool_tests;
} // namespace
