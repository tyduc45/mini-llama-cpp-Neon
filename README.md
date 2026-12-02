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

# unit test
```bash
cmake -S . -B build-test -DBUILD_TESTING=ON
cmake --build build-test --target mini_llama_tests
ctest --test-dir build-test --output-on-failure
```

# build google test suite
```bash
cmake -S . -B build-gtest -DMINI_LLAMA_BUILD_GTEST=ON
cmake --build build-gtest -j4
ctest --test-dir build-gtest -R mini-llama-gtests --output-on-failure
```

