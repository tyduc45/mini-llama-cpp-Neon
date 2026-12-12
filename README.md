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
