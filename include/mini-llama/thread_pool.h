#ifndef MINI_LLAMA_THREAD_POOL_H_
#define MINI_LLAMA_THREAD_POOL_H_

#include <condition_variable>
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
  auto Submit(F &&f, Args &&...args)
      -> std::future<std::invoke_result_t<F, Args...>> {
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

// 调用方持有并复用 pool。op 收到分块起点和实际长度，最后一块可以短于 chunk。
// 空区间或 chunk <= 0 时不提交任务。所有已提交的任务完成后才返回或抛出异常。
void parallel_for(ThreadPool &pool, int start, int end, int chunk,
                  std::function<void(int start, int count)> op);

} // namespace mini_llama

#endif  // MINI_LLAMA_THREAD_POOL_H_
