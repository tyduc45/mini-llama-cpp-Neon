#include "../include/mini-llama/thread_pool.h"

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

using Task = std::function<void()>;

namespace mini_llama {
class ThreadPool {
public:
  explicit ThreadPool(int capacity) {
    try {
      stop_ = false;
      if (capacity <= 0) {
        throw std::runtime_error("capacity should be greater than 0\n");
      }
      for (int i = 0; i < capacity; i++) {
        workers_.emplace_back([this]() { WorkingLoop(); });
      }
    } catch (...) {
      Stop();
      throw;
    }
  }
  ~ThreadPool() { Stop(); }
  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (stop_) {
        return;
      }
      stop_ = true;
    }
    should_continue_.notify_all();
    for (auto &worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }
  // submit（add ， 3，4）， asnyc call , get result
  template <typename F, typename... Args>
  auto Submit(F &&f,
              Args &&...args) -> std::future<std::invoke_result_t<F, Args...>> {
    using return_type = std::invoke_result_t<F, Args...>;
    // using pointer points to the same package object, which is non copyable
    auto task = std::make_shared<std::packaged_task<return_type()>>(
        std::bind(std::forward<F>(f), std::forward<Args>(args)...));

    std::future<return_type> result =
        task->get_future(); // get result in the future

    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (!stop_) {
        queue_.push([task]() { (*task)(); }); // call in other thread
      } else {
        throw std::runtime_error("add work in a stopped thread pool\n");
      }
    }

    should_continue_.notify_one();
    return result;
  }

private:
  void WorkingLoop() {
    Task task;
    for (;;) {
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
  std::mutex mtx_;
  std::vector<std::thread> workers_;
  std::queue<Task> queue_;
  std::condition_variable should_continue_;
  bool stop_;
};
} // namespace mini_llama