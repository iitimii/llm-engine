#include "llm/ops.hpp"

namespace llm
{
    static void require_same(const Tensor &a, const Tensor &b)
    {
        LLM_ASSERT(a.is_contiguous() && b.is_contiguous(), "elementwise: need contiguous");
        LLM_ASSERT(a.numel() == b.numel(), "elementwise: size mismatch");
    }

    void add(Tensor &out, const Tensor &a, const Tensor &b)
    {
        require_same(a, b);
        require_same(out, a);
        float *o = out.data_ptr<float>();
        const float *x = a.data_ptr<float>();
        const float *y = b.data_ptr<float>();
        const int64_t n = a.numel();
        for (int64_t i = 0; i < n; ++i)
            o[i] = x[i] + y[i];
    }

    void mul(Tensor &out, const Tensor &a, const Tensor &b)
    {
        require_same(a, b);
        require_same(out, a);
        float *o = out.data_ptr<float>();
        const float *x = a.data_ptr<float>();
        const float *y = b.data_ptr<float>();
        const int64_t n = a.numel();
        for (int64_t i = 0; i < n; ++i)
            o[i] = x[i] * y[i];
    }

    void scale(Tensor &out, const Tensor &in, float s)
    {
        require_same(out, in);
        float *o = out.data_ptr<float>();
        const float *x = in.data_ptr<float>();
        const int64_t n = in.numel();
        for (int64_t i = 0; i < n; ++i)
            o[i] = s * x[i];
    }

    void add_inplace(Tensor &a, const Tensor &b)
    {
        require_same(a, b);
        float *x = a.data_ptr<float>();
        const float *y = b.data_ptr<float>();
        const int64_t n = a.numel();
        for (int64_t i = 0; i < n; ++i)
            x[i] += y[i];
    }
}

