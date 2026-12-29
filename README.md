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

# Inspect a GGUF file

```bash
cmake --build build --target gguf_inspector -j4
./build/gguf_inspector models/tiny/model.gguf
./build/gguf_inspector --tensors /path/to/model.gguf
```

The inspector prints the file summary, all metadata keys and the first six tensors.
Arrays show their element type and count. Use --tensors to list every tensor.
Dimensions follow GGUF order. Tensor offsets are in bytes from the start of the data section.

# Load and verify GGUF weights

```cpp
#include "mini-llama/gguf_loader.h"

auto model = mini_llama::LoadGgufModel("models/tiny/model.gguf");
const auto &wk = model.layers.at(0).wk;
```

The loader binds Qwen2 and Llama weights to a read-only file mapping.
Each weight keeps the mapping alive and exposes its original encoding through
`Type()`, `Data()` and `ByteSize()`. The last dimension of `Shape()` is the row width.
Use `PrepareModel(model, MiniLlamaDeviceType::kCpu)` before running CPU inference.

```bash
cmake -S . -B build-weights -DBUILD_TESTING=ON
cmake --build build-weights --target verify_gguf_weights -j4
./build-weights/test/verify_gguf_weights /path/to/model.gguf
```

The verifier opens the file again to compare every model field with the tensor directory.
It checks shapes, types, relative offsets, every stored byte and output weight sharing.

# How do I compare Qwen2 CPU logits with PyTorch and ref?

```cpp
#include "mini-llama/forward.h"
#include "mini-llama/gguf_loader.h"

mini_llama::Tensor FirstStep(const std::string& path, int token) {
  using namespace mini_llama;
  const auto model = LoadGgufModel(path);
  const auto device = MiniLlamaDeviceType::kCpu;
  const auto cpu_model = PrepareModel(model, device);
  const auto& c = cpu_model.config;
  KVCache cache(c.n_layers, 1, c.n_kv_heads, c.head_dim);
  return ForwardToken(cpu_model, token, 0, cache);
}
```

Prepare the model once before processing a sequence. CPU preparation expands F32 and Q8_0
weights into FP32 tensors. Input embeddings stay mapped and decode one row per token.
A tied output projection needs only one full FP32 copy. For multiple steps, reuse the
same cache and allocate enough positions for all input tokens.

From the project root, build the C++ tools and install the Python CPU dependencies.
The comparison also requires a local ref executable with `generate --dump-logits`.

```bash
cmake -S . -B build-forward -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-forward --target verify_qwen2_forward verify_gguf_weights -j4
python3 -m venv build-forward/venv
source build-forward/venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r script/requirements.txt

ref=../mini-llama-ref/mini-llama-cpp
model="$ref/models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf"
python script/compare_qwen2.py --model "$model" --ref "$ref/build/mini-llama"
```

The default prompt is `The capital of France is` with four greedy predictions.
Use `--prompt` and `--predict` to change them. Each run creates a fresh directory under
`build-forward/comparisons` with the reference log, raw scores and `report.json`.

- Ref supplies the token IDs for prompt and decode. The final prediction is never fed back.
- NumPy checks all decoded Q8_0 weights against streamed C++ values for exact equality.
- PyTorch uses full-sequence causal attention. C++ processes one token at a time with a KV cache.
- Each pair must have finite scores, matching top-1, maximum absolute error at most 1e-3,
  mean absolute error at most 1e-4 and cosine similarity at least 0.999999 at every step.
  The report also records top-5 overlap. A failed comparison returns a nonzero exit status.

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
- `ops_bench` 固定输入为一行，改变点积长度 `k` 和输出数 `n`。加上 `--linear-only`
  可以只测 Linear 的朴素、多线程、SIMD 和多线程 SIMD 实现。
- 每个实现先预热一次。Linear 轮换顺序计时 101 轮，Matmul 计时 11 轮。
  每次计时结束后，逐项核对输出形状和数值是否与朴素版一致。
- `_us` 表示单次调用耗时的中位数，单位为微秒。`speedup = naive_us / threaded_us`。
  `threaded_simd_vs_simd = simd_us / threaded_simd_us`，大于 1 表示多线程 SIMD 更快。
