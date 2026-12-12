for 循环
就是
设定初始条件， 和终止条件， 沿着一个固定的跟新逻辑向终点推进进度的重复过程

for(int i = 0 ; i < n; i++)

什么是parallelfor ， 就是设定多个起点，多个终点，每一个小部分都沿着一个固定的跟新逻辑向重点推进的并行重复过程

for(int i = start , i < start + chunk; i++) 
for(int i = start , i < start + chunk; i++) 
for(int i = start , i < start + chunk; i++) 
for(int i = start , i < start + chunk; i++) 

这个需求又如下的问题
1， 每一个线程，他的起点和重点应该如何划分？
start = tid * chunk  , end = start + chuck

for 循环的组成部分： 

for(int i = 0 ; i < n; i++) { op(i); }==> FOR(start, end, inc, op)
FOR(0, 16, 1, op);
迭代空间
[0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]
 └──────────────────────────→
                 一个线程

PARALLELFOR(start, end, inc , op) 问题是， tid怎么传递？
PARALLEL_FOR(0, 16, 1, op);
原始迭代空间

[0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 14 15]
    ↓         ↓          ↓           ↓
 Thread 0  Thread 1   Thread 2    Thread 3

等价于：
// 以下四个 FOR 并行执行

FOR(0,  4,  1, op);
FOR(4,  8,  1, op);
FOR(8,  12, 1, op);
FOR(12, 16, 1, op);

其实每一个线程都在问： 我的start和end是多少？ 换言之， 什么是start，什么是chunk？
因此
PARALLEL_FOR(0, 16, 1, op);
=》
```cpp
void parallel_for(int start , int end, std::function<void(int /*tid*/, int /*chunk*/)> op) {
    int chunk = (end - start) / num_thread;
    但是tid怎么知道？ chunk最后一个的收尾怎么算
}
```
思考：谁创建线程： parallel_for
因此有：
```cpp
void parallel_for(int start , int end, std::function<void(int /*start*/, int /*chunk*/)> op) {
    constexpr int num_thread = 4;
    int chunk = (end - start) / num_thread;
    int remainder = (end - start) % num_thread;
    std::thread workers[num_thread];
    for(int tid = 0 ; tid < num_thread; tid++) {
        // 计算本地实际工作范围
        int local_start = start + tid * chunk;
        int local_chunk = (tid == num_thread - 1) ? chunk + remainder : chunk;
        worker[tid] = std::thread(op , local_start , local_chunk);
    }
    for(auto t : workers) {
        if(t.joinable()) {
            t.join();
        }
    }
}

parallel_for(0 , 18 , [](int start, int chunk){ for(int i = start, i < start + chunk ; i++) {
    op(i);
}};
);
```

那么如何结合线程池呢？

```cpp
void parallel_for(ThreadPool &pool, int start , int end, std::function<void(int /*start*/, int /*chunk*/)> op) {
    if (start >= end) {
        return;
    }
    int n = end - start; // 迭代次数
    int task_num = std::min(pool.Size(), n); // 任务数量
    int chunk = n / task_num;
    int remainder = n % task_num;

    using Future = decltype(pool.Submit(op , start , chunk));
    std::vector<Future> result;
    result.reserve(num_thread);

    for(int task_id = 0 ; task_id < task_num; task_id++) {
        // 计算本地实际工作范围
        int local_start = start + task_id * chunk;
        int local_chunk = (task_id == task_num - 1) ? chunk + remainder : chunk;
        result.emplace_back(pool.submit(op, local_start , local_chunk));
    }
    for(auto& f : result) {
        f.get();
    }
}

ThreadPool pool(10);
parallel_for(pool, 0 , 18 , [](int start, int chunk){ for(int i = start, i < start + chunk ; i++) {
    op(i);
}};
);
```
int local_chunk = (task_id == task_num - 1) ? chunk + remainder : chunk;
容易出现负载不均衡问题， 如：
int task_num = std::min(10, 18); // 10
int chunk = 18 / 10;             // 1
int remainder = 18 % 10;         // 8
：
Task 0    [0, 1)     ■
Task 1    [1, 2)     ■
Task 2    [2, 3)     ■
Task 3    [3, 4)     ■
Task 4    [4, 5)     ■
Task 5    [5, 6)     ■
Task 6    [6, 7)     ■
Task 7    [7, 8)     ■
Task 8    [8, 9)     ■
Task 9    [9, 18)    ■■■■■■■■■
那么能不能将最后一个线程的问题均摊到之前的线程上？：
Task 0    ■■
Task 1    ■■
Task 2    ■■
Task 3    ■■
Task 4    ■■
Task 5    ■■
Task 6    ■■
Task 7    ■■
Task 8    ■
Task 9    ■
```cpp
void parallel_for(
    ThreadPool& pool,
    int start,
    int end,
    int chunk,
    std::function<void(int, int)> op
) {
    if (start >= end || chunk <= 0) {
        return;
    }

    int n = end - start;
    int task_num = std::min(pool.Size(), n);

    using Future = decltype(pool.Submit(op, start, chunk));

    std::vector<Future> result;
    result.reserve((n - 1) / chunk + 1);
    while (n > 0) {
        int local_start = end - n;
        int local_chunk = std::min(chunk, n);
        result.emplace_back(
            pool.Submit(op, local_start, local_chunk)
        );
        n -= local_chunk;
   }
   for (auto& f : result) {
        f.get();
    }
}

ThreadPool pool(10);
parallel_for(pool, 0 , 18 , 4 , [](int start, int chunk){ for(int i = start, i < start + chunk ; i++) {
    op(i);
}};
);
```


