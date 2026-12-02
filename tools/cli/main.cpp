#include <cstdio>
#include <vector>
#include "llm/gemm.hpp"

namespace llm
{
    const char* version();
}

using namespace llm;

int bench_demo()
{
    const int M = 512, N = 512, K = 512;
    std::vector<float> A(M * K, 1.0f), B(K * N, 1.0f), C(M * N);
    const double gf_naive = bench_gflops(
        [&] { matmul_naive(C.data(), A.data(), B.data(), M, N, K); }, M, N, K);
    const double gf_ikj = bench_gflops(
        [&] { matmul_ikj(C.data(), A.data(), B.data(), M, N, K); }, M, N, K);
    const double gf_ikj_book = bench_gflops(
        [&] { matmul_ikj_book(C.data(), A.data(), B.data(), M, N, K); }, M, N, K);
    std::printf("naive:    %.2f GFLOP/s\n", gf_naive);
    std::printf("ikj:      %.2f GFLOP/s\n", gf_ikj);
    std::printf("ikj_book: %.2f GFLOP/s\n", gf_ikj_book);
    return 0;
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    std::printf("llm-engine %s \n", llm::version());
    return bench_demo();
}