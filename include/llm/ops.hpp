#pragma once
#include <cstdint>
#include "llm/tensor.hpp"

namespace llm
{
    void add(Tensor &out, const Tensor &a, const Tensor &b);
    void mul(Tensor &out, const Tensor &a, const Tensor &b);
    void scale(Tensor &out, const Tensor &in, float s);
    void add_inplace(Tensor &a, const Tensor &b);

    template <typename F>
    inline void apply_unary(Tensor &out, const Tensor &in, F f)
    {
        LLM_ASSERT(out.is_contiguous() && in.is_contiguous(), "apply_unary: tensors must be contiguous");
        LLM_ASSERT(out.numel() == in.numel(), "apply_unary: size mismatch");
        float *o = out.data_ptr<float>();
        const float *x = in.data_ptr<float>();
        const int64_t n = in.numel();
        for (int64_t i = 0; i < n; ++i)
            o[i] = f(x[i]);
    }
}
