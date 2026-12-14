# mini-llama-cpp-Neon

# preconditions
- linux
```bash
sudo apt update
sudo apt install -y build-essential clang cmake python3 python3-numpy
```

# compile / build
```bash
cmake -S . -B ./build
cmake --build build -j4 
```

# inference
```bash
./build/mini-llama generate --config models/tiny/model.json --model models/tiny/model.bin -p "hello" -n 16
```

# terminal mode
```bash
./build/mini-llama run models/chat/Qwen2-0-0.5B-Instruct-Q8-0.gguf -n 8
```

# Unit tests

Configure once and run a module from the repository root.

```bash
cmake -S . -B build-test -DBUILD_TESTING=ON
cmake --build build-test --target thread_pool_tests -j4
(cd build-test && ctest -L '^module:thread_pool$' --output-on-failure)
```

Use `tensor_tests` with `module:tensor` or `ops_tests` with `module:ops` for the other suites.
The thread pool label includes the public API tests and eight isolated internal checks.
For the full suite, build the aggregate target and run CTest without a filter.

```bash
cmake --build build-test --target mini_llama_tests -j4
(cd build-test && ctest --output-on-failure)
```

Add `test/test_<module>.cc` and register each case with `RegistryTest` from `test_main.h`.
CMake discovers the new file and creates the module target and CTest labels automatically.
See [the test guide](doc/test_writing.md) for an example.

## 如何验证单行输入的并行度和耗时？

```bash
cmake -S . -B build-ops-release -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-ops-release --target ops_workers ops_bench -j4
./build-ops-release/test/ops_workers
./build-ops-release/test/ops_bench
```

- `ops_workers` 记录写完每个输出元素的线程 ID。单行输入只有一个输出时，
  一个线程就能完成计算。增加到 4096 个输出后，测试检查是否有多个线程参与。
- `ops_bench` 使用不记录线程 ID 的算子。固定输入为一行，改变点积长度 `k`
  和输出数 `n`。每个实现预热一次，再交替计时 11 轮，逐次核对结果。
- `naive_us` 和 `threaded_us` 是单次调用耗时的中位数，单位为微秒。
  `speedup = naive_us / threaded_us`，大于 1 表示多线程版更快。
