#include "../include/mini-llama/thread_pool.h"

#include <algorithm>
#include <cstdint>

namespace mini_llama {
namespace {
thread_local ThreadPool *current_pool = nullptr;
} // namespace

ThreadPool::ThreadPool(int capacity) {
  try {
    if (capacity <= 0) {
      throw std::runtime_error("capacity should be greater than 0\n");
    }
    workers_.reserve(capacity);
    for (int i = 0; i < capacity; i++) {
      workers_.emplace_back([this]() { WorkingLoop(); });
    }
  } catch (...) {
    Stop();
    throw;
  }
}

ThreadPool::~ThreadPool() { Stop(); }

void ThreadPool::Stop() {
  if (current_pool == this) {
    throw std::logic_error("cannot stop a pool from its own worker");
  }
  // 所有调用者都要等到 join 完成，stop_ 只表示已停止接收任务。
  std::call_once(stop_once_, [this] {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      stop_ = true;
    }
    should_continue_.notify_all();
    for (auto &worker : workers_) {
      worker.join();
    }
  });
}

void ThreadPool::WorkingLoop() {
  current_pool = this;
  for (;;) {
    Task task;
    {
      std::unique_lock<std::mutex> lock(mtx_);
      should_continue_.wait(lock,
                            [this]() { return stop_ || !queue_.empty(); });
      if (stop_ && queue_.empty()) {
        return;
      }
      task = std::move(queue_.front());
      queue_.pop();
    }
    task();
  }
}

ThreadPool &GetThreadPool() {
  static ThreadPool pool(8);
  return pool;
}

void parallel_for_chunks(ThreadPool &pool, int start, int end, int chunk,
                         std::function<void(int, int)> op) {
  if (start >= end || chunk <= 0) {
    return;
  }

  std::int64_t n = static_cast<std::int64_t>(end) - start;
  std::vector<std::future<void>> result;
  if (current_pool != &pool) {
    result.reserve((n - 1) / chunk + 1);
  }

  try {
    while (n > 0) {
      const int local_start = static_cast<int>(end - n);
      const int local_chunk =
          static_cast<int>(std::min<std::int64_t>(chunk, n));

      // 同池嵌套时就地执行，避免所有工作线程都在等待子任务。
      if (current_pool == &pool) {
        op(local_start, local_chunk);
      } else {
        result.emplace_back(pool.Submit(op, local_start, local_chunk));
      }
      n -= local_chunk;
    }

    for (auto &f : result) {
      f.get();
    }
  } catch (...) {
    // 其他分块可能仍在使用调用方栈上的数据。
    for (auto &f : result) {
      if (f.valid()) {
        f.wait();
      }
    }
    throw;
  }
}

} // namespace mini_llama
