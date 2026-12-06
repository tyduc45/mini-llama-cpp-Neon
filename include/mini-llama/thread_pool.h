#ifndef MINI_LLAMA_THREAD_POOL_H_
#define MINI_LLAMA_THREAD_POOL_H_
#endif

#include <functional>

namespace mini_llama {

enum class SchedulePolicy {
  kStatic,
  kDynamic,
  kGuided,
};

int GetThreadCount();
void SetThreadCount(int n);

// chunk_size <= 0 表示使用各调度策略的默认分块规则
void ParallelFor(int n, const std::function<void(int begin, int end)> &fn,
                 SchedulePolicy policy = SchedulePolicy::kStatic,
                 int chunk_size = 0);

} // namespace mini_llama