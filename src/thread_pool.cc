#include "../include/mini-llama/thread_pool.h"

namespace mini_llama {
void ThreadPool::ParallelForDynamic(int start, int end, Task task) {
  int thread_idx = 0; // indicate thread
  // initial_assign task
  int i = start;
  for (; i + chunk_ < end; i += chunk_) {
    for (int j = i; j < i + chunk_; j++) {
    }
  }
  // init handle rest
  for (; i < end; i++) {
  }
}
void ThreadPool::ParallelForStatic(int start, int end, ChunkTask task) {
  return;
}
void ThreadPool::ParallelForGuided(int start, int end, ChunkTask task) {
  return;
}
void ThreadPool::ParallelFor(int start, int end, ChunkTask task,
                             DispatchStrategy schedule) {
  switch (schedule) {
  case DispatchStrategy::kDynamic:
    ParallelForDynamic(start, end, task);
  case DispatchStrategy::kStatic:
    ParallelForStatic(start, end, task);
  case DispatchStrategy::kGuided:
    ParallelForGuided(start, end, task);
  }
}
} // namespace mini_llama