#pragma once
#include <chrono>
#include "llm/tensor.hpp"

namespace llm
{
    void matmul_naive(float *C, const float *A, const float *B, int64_t M, int64_t N, int64_t K);
    void matmul_ikj(float *C, const float *A, const float *B, int64_t M, int64_t N, int64_t K);
    void matmul_ikj_book(float *C, const float *A, const float *B, int M, int N, int K);

    // Throughput of a matmul callable, in GFLOP/s. fn() must perform one M-N-K multiply.
    template <typename F>
    double bench_gflops(F &&fn, int M, int N, int K, int iters = 10)
    {
        fn(); // warm up: page in memory, settle caches
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it)
            fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(t1 - t0).count();
        const double flop = 2.0 * M * N * K * iters;
        return flop / (secs * 1e9);
    }
}