# mini-llama-cpp-Neon

## 如何在 WSL 里用 CUDA 对话？

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DMINI_LLAMA_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-cuda -j8
./chat
```

- 本机 RTX 4070 使用架构 89。需要支持异步显存分配的 CUDA 设备。
- `./chat` 默认读取相邻 ref 目录的 Qwen2-0.5B-Instruct Q8_0 模型。
  可以通过 `MINI_LLAMA_MODEL` 指定其他使用 Qwen2 分词器和聊天模板的 GGUF。
- 交互模式逐 token 输出，每轮默认最多生成 256 个 token。
  输入 `/clear` 清空对话和 KV，输入 `/exit` 退出。用 `./chat -n 512` 调整上限。
- 原始程序默认使用 CPU，指定 `--device cuda` 启用 GPU。
  加 `--tokens` 可以检查每轮复用的 token 数量。

```bash
model=../mini-llama-ref/mini-llama-cpp/models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf
./build-cuda/mini-llama run "$model" --device cuda --tokens
./build-cuda/mini-llama generate --model "$model" --device cuda -p "Hello" -n 16
```

## 如何让 clangd 找到 CUDA 头文件？

- 在 WSL 中执行上面的 CMake 配置命令，生成 `build-cuda/compile_commands.json`。
  项目根目录的 `.clangd` 从这里读取头文件路径和编译宏。
- 如果只构建 CPU 或改用了其他构建目录，把 `.clangd` 中的
  `CompilationDatabase` 指向对应目录。
- 在 VS Code 中选择与 CUDA Toolkit 兼容的 clangd，然后执行
  `clangd: Restart language server` 重新加载配置。

## 如何调整采样参数？

```bash
./chat --help
./chat --temperature 0.7 --top-k 20 --seed 42
./build-cuda/mini-llama generate --model "$model" --backend cuda \
  --prompt "Hello" --n-predict 32 --temperature 0.7 --top-k 20 --seed 42
```

- `run` 和 `generate` 共用采样参数。`--temperature` 默认为 0，使用贪心采样。
  想随机采样时设为正数，例如 0.7。
- `--top-k` 限制参与采样的候选数量。默认 0 保留整个词表，1 始终选最高分。
- `--seed` 默认为 0，表示随机种子。非零值让每轮从指定种子开始采样。
  `/clear` 清空历史，保留当前采样参数。
- `--backend` 与 `--device` 都接受 `cpu` 和 `cuda`。
  `--prompt`、`--n-predict` 分别与 `-p`、`-n` 等价。

## 如何在对话中调参、查看推理速度？

```text
/params
/set temperature 0.7
/set top_k 20
/set seed 42
请解释 CPU 缓存的作用。
/stats
```

- `/set` 每次修改一个参数，下一轮生效，保留对话和 KV。`top-k` 与 `top_k` 等价。
  参数无效时整份配置保持不变。`/clear` 清空对话、KV 和统计，保留最新采样参数。
- `/stats` 显示最近一轮及累计吞吐量。给 `run` 或 `generate` 加 `--stats`，
  每轮结束后会自动把统计写入标准错误流。
- `prompt` 是完整输入长度。`prefill = prompt - reused` 是实际预填充长度。
  `generated` 包括采样到的结束符。末位无需回送，生成 64 个 token 要解码 64 - 1 = 63 次。
- `prefill_ms`、`decode_ms` 和 `sample_ms` 分别统计预填充、逐词前向和采样耗时。
  `total_ms` 还包含缓存管理和流式回调，排除模型加载、提示词分词和生成后的整段解码。
  `tokens/s = generated × 1000 / total_ms`。累计速度用累计生成量除以累计用时。

## 如何在启动时选定后端并复用引擎？

```cpp
#include "mini-llama/chat.h"
#include "mini-llama/cpu/backend.h"
#ifdef MINI_LLAMA_USE_CUDA
#include "mini-llama/cuda/backend.h"
#endif

template <class Backend>
void RunPrompt(const mini_llama::ModelWeights& weights,
               const std::vector<int>& prompt, int eos_id) {
  const auto model = Backend::Prepare(weights);
  mini_llama::MiniLLamaEngine<Backend> engine(model);
  mini_llama::ChatSession<Backend> session(engine);
  engine.SetSamplingParams({0.7f, 20, 42});
  const auto ids = engine.Generate(prompt, {64, eos_id});
  const auto stats = engine.GetStats();
}
```

- 同一条提示词可以在 CPU 或 GPU 上运行。`Backend` 本质上就是一组编译期确定的类型和函数。
  `Run` 只在初始化时判断设备，构造对应的引擎，再把引擎引用传给 `RunSession`。
- `CpuBackend` 使用 `MiniLlamaModel` 和 `KVCache`。
  `CudaBackend` 使用 `cuda::CudaModel` 和 `cuda::CudaKVCache`。
  两端共用 `Generate`，分别调用各自的 `ForwardBatch`、`ForwardToken` 和算子。
- `ChatSession` 管理消息并借用引擎，引擎借用模型。按模型、引擎、会话的顺序构造。
  每轮传入完整提示词，`RadixTree` 索引当前 KV 序列，只计算未命中的部分。
  完全命中时仍需重算最后一个位置来获得词表分数。
- `GenerationConfig` 依次指定生成上限、结束符和可选的逐 token 回调。
  `GetStats()` 返回最近一轮统计，`GetTotals()` 返回累计统计。
  `session.Clear()` 清空消息并调用 `engine.Reset()`，保留模型与采样参数。

## 如何分别用 CPU 和 GPU 做一次生成？

```cpp
#include "mini-llama/cpu/backend.h"
#include "mini-llama/cuda/backend.h"
#include "mini-llama/generate.h"
#include "mini-llama/gguf_loader.h"

void Compare(const std::string& path, const std::vector<int>& prompt, int eos_id) {
  using namespace mini_llama;
  const ModelWeights weights = LoadGgufModel(path);
  const auto cpu = PrepareCpuModel(weights);
  const cuda::CudaModel gpu(weights);
  const auto cpu_ids = Generate<CpuBackend>(cpu, prompt, 64, {}, eos_id);
  const auto gpu_ids = Generate<CudaBackend>(gpu, prompt, 64, {}, eos_id);
}
```

- 这段对比代码需要启用 CUDA。只使用一个后端时只需包含对应的 `backend.h`。
  `Generate(cpu, ...)` 和 `Generate(gpu, ...)` 也可以直接从模型类型推导后端。
- `LoadGgufModel` 返回 `model_weights.h` 定义的原始权重 `ModelWeights`。
  CPU 在 `src/cpu/model.cc` 展开计算权重，CUDA 在 `src/cuda/model.cc` 上传权重。
  两端共享 `model_config.h` 中的配置和 `host_tensor.h` 中的主机张量。
- `generate.h` 中的自由函数每次创建一个引擎，适合单次推理。
  多轮会话直接复用引擎，`engine.tpp` 中的生成循环负责缓存管理、采样和计时。
  `inference_stats.h` 定义每轮与累计统计使用的数据结构。

## 如何给命令行添加新参数？

```cpp
void RegisterSamplingArgs(ArgumentParser& parser, SamplingParams& params) {
  parser.add_argument("--temperature", params.temperature)
      .min(0.0f)
      .help("Sampling temperature (default 0 = greedy)");
  parser.add_argument("--top-k", params.top_k)
      .min(0)
      .help("Candidate count (default 0 = all, 1 = greedy)");
  parser.add_argument("--seed", params.seed)
      .help("Random seed (default 0 = random)");
}
```

- `add_argument` 通过引用绑定已初始化的字段，字段初值就是默认值。
  绑定对象要存活到 `parse_args` 结束。
- `add_subcommand` 为每个命令单独注册参数，`add_positional` 注册必填位置参数。
  `parse_args` 只将选中命令的参数写回配置，打印帮助时返回 `false`。
- `src/chat.cc` 为命令行和 `/set` 复用采样参数注册逻辑，`src/sampler.cc` 负责采样。

## 如何验证 CUDA 推理？

```bash
ctest --test-dir build-cuda --output-on-failure
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 2 \
  ./build-cuda/test/cuda_tests
cmake --build build-cuda --target verify_cuda_forward -j8
./build-cuda/test/verify_cuda_forward "$model" 151644 8948 198 2610 525 264
```

- `cuda_tests` 覆盖显存所有权、权重解码、两端单次生成、缓存扩容和会话复用。
- 当 KV 序列长度不超过 128 时，`ShortAttention` 在一个 CUDA 内核里完成
  打分、Softmax 和加权求和。更长序列走分步实现。
  `cuda_attention_shared_limit` 与 CPU 逐项对比长度 127、128、129 的结果。
- `verify_cuda_forward` 比较每个位置的整份词表分数，检查首选 token、
  最大绝对误差、平均绝对误差和余弦相似度。任一位置不达标就返回失败。

## 如何给已有的量化布局增加 CUDA 算子？

给定 Q8_0 权重，线性层和词嵌入都需要将同一行中的某个元素还原成浮点值。
`Decode` 本质上就是给定行首地址和逻辑列号，读取并还原一个权重的函数。

```cpp
struct Q80 {
  using Block = BlockQ80;
  static constexpr int kElements = Block::kElements;

  __device__ static float Decode(const Block* row, int i) {
    const Block& block = row[i / kElements];
    const float scale = __half2float(__ushort_as_half(block.scale));
    return scale * block.weights[i % kElements];
  }
};

QuantOps MakeOps_q8_0() {
  return {GgmlType::kQ8_0, LaunchLinear<Q80>, LaunchReadRow<Q80>};
}
```

- 当前 CUDA 矩阵支持 F32 和 Q8_0。`CudaQuantizedTensor` 按原始字节上传，
  `CudaTensor` 保存 FP32 激活值。`CudaKVCache` 持有两个四维的 `CudaTensor`。
- 对于加载器已经认识的布局，参照 `src/cuda/quant/q8_0.cu` 新建
  `src/cuda/quant/<name>.cu`，复用 `quantized_block.h` 中的块并实现 `Decode`。
- 在同一文件定义 `MakeOps_<name>()`，返回对应的编码、线性层和读行函数。
  CMake 按文件名生成工厂调用。重建后，静态库会链接新格式。
- `src/cuda/forward.cc` 保留整层计算顺序。权重格式由 `ops.cc` 分发，
  缓存写入和 Attention 都使用投影后的浮点值。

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
Use `CpuBackend::Prepare(model)` before running CPU inference.

```bash
cmake -S . -B build-weights -DBUILD_TESTING=ON
cmake --build build-weights --target verify_gguf_weights -j4
./build-weights/test/verify_gguf_weights /path/to/model.gguf
```

The verifier opens the file again to compare every model field with the tensor directory.
It checks shapes, types, relative offsets, every stored byte and output weight sharing.

# How do I compare Qwen2 CPU logits with PyTorch and ref?

```cpp
#include "mini-llama/cpu/backend.h"
#include "mini-llama/gguf_loader.h"

mini_llama::Tensor FirstStep(const std::string& path, int token) {
  using namespace mini_llama;
  const auto model = LoadGgufModel(path);
  const auto cpu_model = CpuBackend::Prepare(model);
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

# How do I run Qwen2 on the CPU?

Use a Qwen2 GGUF with embedded GPT-2 BPE tokens and merges. The example uses the
local Q8_0 model from the comparison above. Adjust the model path if needed.

```bash
cmake -S . -B build-inference -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build-inference -j8
ref=../mini-llama-ref/mini-llama-cpp
model="$ref/models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf"
./build-inference/mini-llama run "$model" -p "法国的首都是哪里？只回答城市名。" -n 16
```

- `run` applies the model's chat template. Omit `-p` for interactive chat and press
  Ctrl+D to exit. The session re-encodes the conversation and uses a radix tree to
  match the token IDs against the current KV cache. Only the unmatched suffix runs
  through the model. A full match replays the last token to recover its logits.
- With `run --tokens`, `reused` counts skipped prompt tokens and `prefill` counts
  the remaining prompt tokens. The final sampled token enters the cache only when
  the next turn feeds it back. Editing history replaces the old branch in the cache.
- `generate` continues the raw text. Both commands default to greedy sampling and stop at
  the end-of-sequence token or after `-n` new tokens. Add `--tokens` to print IDs to stderr.

```bash
./build-inference/mini-llama run "$model" -n 32 --tokens
./build-inference/mini-llama generate --model "$model" -p "The capital of France is" -n 4 --tokens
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
