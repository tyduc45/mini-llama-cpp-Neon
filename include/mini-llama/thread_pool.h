#ifndef MINI_LLAMA_THREAD_POOL_H_
#define MINI_LLAMA_THREAD_POOL_H_

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace mini_llama {

class ThreadPool {
public:
  explicit ThreadPool(int capacity);
  ~ThreadPool();
  int Size() const { return static_cast<int>(workers_.size()); }
  void Stop();

  template <typename F, typename... Args>
  auto Submit(F &&f,
              Args &&...args) -> std::future<std::invoke_result_t<F, Args...>> {
    using Return = std::invoke_result_t<F, Args...>;
    auto task = std::make_shared<std::packaged_task<Return()>>(
        std::bind(std::forward<F>(f), std::forward<Args>(args)...));
    auto result = task->get_future();
    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (stop_) {
        throw std::runtime_error("add work in a stopped thread pool");
      }
      queue_.push([task]() { (*task)(); });
    }
    should_continue_.notify_one();
    return result;
  }

private:
  using Task = std::function<void()>;
  void WorkingLoop();

  std::mutex mtx_;
  std::vector<std::thread> workers_;
  std::queue<Task> queue_;
  std::condition_variable should_continue_;
  std::once_flag stop_once_;
  bool stop_ = false;
};

ThreadPool &GetThreadPool();

// op 接收分块起点和实际长度。空区间或 chunk <= 0 时不提交任务。
// 所有已提交的分块完成后才返回或抛出异常。同池嵌套时由当前线程执行。
void parallel_for_chunks(ThreadPool &pool, int start, int end, int chunk,
                         std::function<void(int, int)> op);

// 每个分块只提交一次，块内逐个调用 loop_body(i)。
template <typename F>
void parallel_for(ThreadPool &pool, int start, int end, F loop_body) {
  if (start >= end) {
    return;
  }

  // 以线程数的 4 倍为目标分块数，让先完成的线程可以继续领取任务。
  const std::int64_t n = static_cast<std::int64_t>(end) - start;
  const std::int64_t target_tasks = 4LL * pool.Size();
  const int chunk = static_cast<int>((n - 1) / target_tasks + 1);

  auto run_chunk = [loop_body = std::move(loop_body)](int first,
                                                      int count) mutable {
    for (int i = first; i < first + count; ++i) {
      loop_body(i);
    }
  };
  parallel_for_chunks(pool, start, end, chunk, std::move(run_chunk));
}

template <typename F> void parallel_for(int start, int end, F loop_body) {
  parallel_for(GetThreadPool(), start, end, std::move(loop_body));
}

} // namespace mini_llama

#endif // MINI_LLAMA_THREAD_POOL_H_
