#pragma once
#include <cstdint>
#include <cmath>
#include <numbers>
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

    inline float sigmoidf(float x)
    {
        if (x < 0)
            return std::exp(x) / (1 + std::exp(-x));
        else
            return 1 / (1 + std::exp(-x));
    }

    inline float siluf(float x)
    {
        return x * sigmoidf(x);
    }

    inline float geluf(float x)
    {
        return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
    }

    inline float gelu_exactf(float x)
    {
        return 0.5 * x * (1 + std::erf(x * std::numbers::sqrt2 / 2));
    }

    void sigmoid(Tensor &out, const Tensor &in);
    void silu(Tensor &out, const Tensor &in);
    void gelu(Tensor &out, const Tensor &in);
    void swiglu(Tensor &out, const Tensor &gate, const Tensor& up);

    void rmsnorm(Tensor &out, const Tensor &in, const Tensor &weight, float eps = 1e-5f);

    // Numerically-stable softmax over the last dimension, row by row.
    void softmax_lastdim(Tensor &out, const Tensor &in);
}
