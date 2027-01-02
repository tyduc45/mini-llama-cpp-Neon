#include "tensor.h"

namespace mini_llama {
Tensor MatmulNaive(const Tensor &a, const Tensor &b);
Tensor MatmulThreaded(const Tensor &a, const Tensor &b);
// Tensor MatmulSimd(const Tensor &a, const Tensor &b);
// Tensor MatmulThreadedSimd(const Tensor &a, const Tensor &b);
Tensor LinearNaive(const Tensor &x, const Tensor &weight);
Tensor LinearThreaded(const Tensor &x, const Tensor &weight);
Tensor LinearSimd(const Tensor &x, const Tensor &weight);
Tensor LinearThreadedSimd(const Tensor &x, const Tensor &weight);
} // namespace mini_llama
