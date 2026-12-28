#ifndef INCLUDE_MINI_LLAMA_GGUF_INSPECTOR_H_
#define INCLUDE_MINI_LLAMA_GGUF_INSPECTOR_H_

#include <iosfwd>

namespace mini_llama {

struct GgufContent;

void InspectGguf(const GgufContent &content, std::ostream &out,
                 bool all_tensors = false);

} // namespace mini_llama

#endif // INCLUDE_MINI_LLAMA_GGUF_INSPECTOR_H_
