#ifndef TESTS_TEST_NAMES_H_
#define TESTS_TEST_NAMES_H_

#include "mini-llama/gguf.h"
#include "mini-llama/cpu/ops.h"
#include "mini-llama/cpu/ops_dispatch.h"
#include "mini-llama/cpu/ops_optimized.h"
#include "mini-llama/cpu/tensor.h"
#include "mini-llama/cpu/thread_pool.h"
#include "mini-llama/tokenizer.h"

using mini_llama::AsciiTokenizer;
using mini_llama::BpeTokenizer;

using mini_llama::MakeTensor1D;
using mini_llama::Tensor;

using mini_llama::GetThreadPool;
using mini_llama::parallel_for;
using mini_llama::parallel_for_chunks;
using mini_llama::ThreadPool;

using mini_llama::ArgMax;
using mini_llama::ElementwiseMul;
using mini_llama::Linear;
using mini_llama::LinearDispatch;
using mini_llama::LinearNaive;
using mini_llama::LinearSimd;
using mini_llama::LinearThreaded;
using mini_llama::LinearThreadedSimd;
using mini_llama::Matmul;
using mini_llama::MatmulDispatch;
using mini_llama::MatmulMode;
using mini_llama::MatmulNaive;
using mini_llama::MatmulThreaded;
using mini_llama::RmsNorm;
using mini_llama::Silu;
using mini_llama::Softmax;
using mini_llama::SwiGlu;

#endif
