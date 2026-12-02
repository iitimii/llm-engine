#include "llm/gemm.hpp"
namespace llm
{
    void matmul_naive(float *C, const float *A, const float *B, int64_t M, int64_t N, int64_t K)
    {
        for (int64_t i{0}; i < M; ++i)
        {
            for (int64_t j{0}; j < N; ++j)
            {
                float acc{0};
                for (int64_t k{0}; k < K; ++k)
                {
                    acc += A[i * K + k] * B[k * N + j];
                }
                C[i * N + j] = acc;
            }
        }
    }

    void matmul_ikj(float *C, const float *A, const float *B, int64_t M, int64_t N, int64_t K)
    {
        for (int64_t i{0}; i < M; ++i)
        {
            std::fill_n(&C[i * N], N, 0.0f);
            for (int64_t k{0}; k < K; ++k)
            {
                float a = A[i * K + k];
                for (int64_t j{0}; j < N; ++j)
                {
                    C[i * N + j] += a * B[k * N + j];
                }
            }
        }
    }

    void matmul_ikj_book(float *C, const float *A, const float *B, int M, int N, int K)
    {
        std::memset(C, 0, sizeof(float) * (size_t)M * N); // ikj accumulates
        for (int i = 0; i < M; ++i)
        {
            float *crow = C + (int64_t)i * N;
            for (int k = 0; k < K; ++k)
            {
                const float a = A[(int64_t)i * K + k]; // scalar, hoisted
                const float *brow = B + (int64_t)k * N; // contiguous row of B
                for (int j = 0; j < N; ++j)
                    crow[j] += a * brow[j]; // contiguous stream
            }
        }
    }

}