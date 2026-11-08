#include "test_framework.hpp"
#include "llm/ops.hpp"
#include <cmath>
using namespace llm;

static Tensor vec(std::initializer_list<float> xs)
{
    Tensor t = Tensor::empty({(int64_t)xs.size()}, DType::F32);
    float *p = t.data_ptr<float>();
    int i = 0;
    for (float x : xs)
        p[i++] = x;
    return t;
}

TEST(elementwise_add_mul_scale)
{
    Tensor a = vec({0, 1, 2, 3});
    Tensor b = vec({0, 2, 4, 6});
    Tensor o = Tensor::empty({4}, DType::F32);
    add(o, a, b);
    CHECK_CLOSE(o.at<float>({3}), 9.0f, 1e-6);
    mul(o, a, b);
    CHECK_CLOSE(o.at<float>({3}), 18.0f, 1e-6);
    scale(o, a, 10.0f);
    CHECK_CLOSE(o.at<float>({2}), 20.0f, 1e-6);
}

TEST(add_inplace_is_residual)
{
    Tensor x = vec({1, 1, 1});
    Tensor d = vec({2, 3, 4});
    add_inplace(x, d);
    CHECK_CLOSE(x.at<float>({0}), 3.0f, 1e-6);
    CHECK_CLOSE(x.at<float>({2}), 5.0f, 1e-6);
}

TEST(apply_unary_maps_a_function)
{
    Tensor in = vec({-2, 0, 3});
    Tensor out = Tensor::empty({3}, DType::F32);
    apply_unary(out, in, [](float v) { return v * v; });
    CHECK_CLOSE(out.at<float>({0}), 4.0f, 1e-6);
    CHECK_CLOSE(out.at<float>({2}), 9.0f, 1e-6);
}
