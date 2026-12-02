#include "llm/ops.hpp"
#include <algorithm>
#include <cmath>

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

    void sigmoid(Tensor &out, const Tensor &in)
    {
        apply_unary(out, in, sigmoidf);
    }
    void silu(Tensor &out, const Tensor &in)
    {
        apply_unary(out, in, [](float v){return siluf(v);});
    }
    void gelu(Tensor &out, const Tensor &in)
    {
        apply_unary(out, in, [](float v){return geluf(v);});
    }
    void swiglu(Tensor &out, const Tensor &gate, const Tensor& up)
    {
        require_same(gate, up);
        require_same(out, gate);
        float *o = out.data_ptr<float>();
        const float *g = gate.data_ptr<float>();
        const float *u = up.data_ptr<float>();
        const int64_t n = gate.numel();
        for (int64_t i = 0; i < n; ++i)
            o[i] = siluf(g[i]) * u[i];
    }

    void rmsnorm(Tensor &out, const Tensor &in, const Tensor &weight, float eps)
    {
        LLM_ASSERT(in.is_contiguous() && out.is_contiguous() && weight.is_contiguous(),
                   "rmsnorm: tensors must be contiguous");
        LLM_ASSERT(in.numel() == out.numel(), "rmsnorm: in/out size mismatch");
        LLM_ASSERT(in.ndim() > 0, "rmsnorm: input must have a last dimension");
        const int64_t D = in.shape().back();
        LLM_ASSERT(D > 0, "rmsnorm: last dimension must be positive");
        LLM_ASSERT(weight.numel() == D, "rmsnorm: weight length must equal last dim");
        const int64_t rows = in.numel() / D;

        const float *x = in.data_ptr<float>();
        const float *w = weight.data_ptr<float>();
        float *o = out.data_ptr<float>();
        for (int64_t r = 0; r < rows; ++r)
        {
            const float *xr = x + r * D;
            float *orow = o + r * D;
            float ss = 0.0f;
            for (int64_t j = 0; j < D; ++j)
                ss += xr[j] * xr[j];

            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
            for (int64_t j = 0; j < D; ++j)
                orow[j] = xr[j] * inv_rms * w[j];
        }
    }

    void softmax_lastdim(Tensor &out, const Tensor &in)
    {
        LLM_ASSERT(in.is_contiguous() && out.is_contiguous(),
                   "softmax: tensors must be contiguous");
        LLM_ASSERT(in.numel() == out.numel(), "softmax: size mismatch");
        LLM_ASSERT(in.ndim() > 0, "softmax: input must have a last dimension");
        const int64_t D = in.shape().back();
        LLM_ASSERT(D > 0, "softmax: last dimension must be positive");
        const int64_t rows = in.numel() / D;

        const float *x = in.data_ptr<float>();
        float *o = out.data_ptr<float>();

        for (int64_t r = 0; r < rows; ++r)
        {
            const float *xr = x + r * D;
            float *orow = o + r * D;

            // 1) row max
            float m = xr[0];
            for (int64_t j = 1; j < D; ++j)
                m = std::max(m, xr[j]);

            // 2) shifted exp + sum (exponent <= 0: no overflow)
            float sum = 0.0f;
            for (int64_t j = 0; j < D; ++j)
            {
                const float e = std::exp(xr[j] - m);
                orow[j] = e;
                sum += e;
            }

            // 3) normalize
            const float inv = 1.0f / sum;
            for (int64_t j = 0; j < D; ++j)
                orow[j] *= inv;
        }
    }
}
