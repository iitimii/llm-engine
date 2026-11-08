#include "test_framework.hpp"
#include "llm/tensor.hpp"

using namespace llm;

TEST(tensor_shape_strides_numel)
{
    Tensor t = Tensor::empty({2, 3, 4}, DType::F32);
    CHECK(t.ndim() == 3);
    CHECK(t.numel() == 24);
    CHECK(t.nbytes() == 24u * 4u);
    CHECK(t.strides()[0] == 12);
    CHECK(t.strides()[1] == 4);
    CHECK(t.strides()[2] == 1);
    CHECK(t.is_contiguous());
    CHECK(t.dtype() == DType::F32);
}

TEST(tensor_set_get_roundtrip)
{
    Tensor t = Tensor::empty({2, 2}, DType::F32);
    t.at<float>({0, 0}) = 1.0f;
    t.at<float>({0, 1}) = 2.0f;
    t.at<float>({1, 0}) = 3.0f;
    t.at<float>({1, 1}) = 4.0f;
    CHECK_CLOSE(t.at<float>({1, 0}), 3.0f, 1e-6);
    const float *p = t.data_ptr<float>();
    CHECK_CLOSE(p[0], 1.0f, 1e-6);
    CHECK_CLOSE(p[3], 4.0f, 1e-6);
}

TEST(dtype_sizes)
{
    CHECK(dtype_size(DType::F32) == 4);
    CHECK(dtype_size(DType::F16) == 2);
    CHECK(dtype_size(DType::I8) == 1);
}

TEST(reshape_zero_copy_preserves_data)
{
    Tensor t = Tensor::empty({2, 6}, DType::F32);
    for (int i = 0; i < 12; ++i)
        t.data_ptr<float>()[i] = float(i);
    Tensor r = t.reshape({3, 4});
    CHECK(r.storage_id() == t.storage_id()); // SAME storage -> no copy
    CHECK(r.is_contiguous());
    CHECK_CLOSE(r.at<float>({2, 3}), 11.0f, 1e-6); // last element preserved
    r.at<float>({0, 0}) = 99.0f;                   // mutate the view...
    CHECK_CLOSE(t.at<float>({0, 0}), 99.0f, 1e-6); // ...base sees it (same bytes)
}

TEST(transpose_swaps_strides_zero_copy)
{
    Tensor t = Tensor::empty({2, 3}, DType::F32);
    for (int i = 0; i < 6; ++i)
        t.data_ptr<float>()[i] = float(i);
    Tensor tt = t.transpose(0, 1); // shape {3,2}
    CHECK(tt.storage_id() == t.storage_id());
    CHECK(tt.shape()[0] == 3 && tt.shape()[1] == 2);
    CHECK(!tt.is_contiguous());
    for (int i = 0; i < 2; ++i) // A[i][j] == A^T[j][i]
        for (int j = 0; j < 3; ++j)
            CHECK_CLOSE(t.at<float>({i, j}), tt.at<float>({j, i}), 1e-6);
}

TEST(slice_views_subregion)
{
    Tensor t = Tensor::empty({4, 4}, DType::F32);
    for (int i = 0; i < 16; ++i)
        t.data_ptr<float>()[i] = float(i);
    Tensor rows = t.slice(0, 1, 3); // rows 1..2 -> shape {2,4}
    CHECK(rows.storage_id() == t.storage_id());
    CHECK(rows.shape()[0] == 2 && rows.shape()[1] == 4);
    CHECK_CLOSE(rows.at<float>({0, 0}), 4.0f, 1e-6);  // == t[1][0]
    CHECK_CLOSE(rows.at<float>({1, 3}), 11.0f, 1e-6); // == t[2][3]
}

TEST(contiguous_materializes_a_transpose)
{
    Tensor t = Tensor::empty({2, 3}, DType::F32);
    for (int i = 0; i < 6; ++i)
        t.data_ptr<float>()[i] = float(i);
    Tensor c = t.transpose(0, 1).contiguous(); // {3,2}, contiguous, real copy
    CHECK(c.is_contiguous());
    CHECK(c.storage_id() != t.storage_id()); // different storage -> a copy
    const float *p = c.data_ptr<float>();    // memory order now
    CHECK_CLOSE(p[0], 0.0f, 1e-6);
    CHECK_CLOSE(p[1], 3.0f, 1e-6);
    CHECK_CLOSE(p[2], 1.0f, 1e-6);
}

TEST(reshape_requires_contiguous)
{
    Tensor t = Tensor::empty({2, 3}, DType::F32);
    Tensor tt = t.transpose(0, 1);
    Tensor ok = tt.contiguous().reshape({6});
    CHECK(ok.numel() == 6);
    CHECK(ok.is_contiguous());
}

TEST(permute_reorders_axes_without_allocating_storage)
{
    Tensor base = Tensor::empty({2, 3, 4}, DType::F32);
    for (int i = 0; i < 24; ++i)
        base.data_ptr<float>()[i] = float(i);
    const uint64_t before = Storage::alloc_count();

    Tensor p = base.permute({2, 0, 1});
    CHECK(Storage::alloc_count() == before);
    CHECK(p.storage_id() == base.storage_id());
    REQUIRE(p.shape() == Shape({4, 2, 3}));
    CHECK(p.strides() == Strides({1, 12, 4}));
    CHECK(!p.is_contiguous());
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 4; ++k)
                CHECK(p.at<float>({k, i, j}) == base.at<float>({i, j, k}));

    Tensor restored = p.permute({1, 2, 0});
    CHECK(restored.shape() == base.shape());
    CHECK(restored.strides() == base.strides());
    CHECK(restored.is_contiguous());
    CHECK(Storage::alloc_count() == before);
    CHECK(restored.storage_id() == base.storage_id());
    p.at<float>({3, 1, 2}) = -1.0f;
    CHECK(base.at<float>({1, 2, 3}) == -1.0f);
    CHECK(base.shape() == Shape({2, 3, 4}));
    CHECK(base.strides() == Strides({12, 4, 1}));

    Tensor swapped = base.permute({1, 0, 2});
    CHECK(swapped.shape() == Shape({3, 2, 4}));
    CHECK(swapped.strides() == Strides({4, 12, 1}));
    CHECK(swapped.storage_id() == base.storage_id());
    CHECK(Storage::alloc_count() == before);
}

TEST(reshape_and_view_preserve_slice_offset)
{
    Tensor base = Tensor::empty({3, 4}, DType::F32);
    for (int i = 0; i < 12; ++i)
        base.data_ptr<float>()[i] = float(i);
    Tensor rows = base.slice(0, 1, 3);
    REQUIRE(rows.is_contiguous());
    const uint64_t before = Storage::alloc_count();

    Tensor r = rows.reshape({4, 2});
    const Tensor v = r.view({8});
    Tensor c = rows.contiguous();
    CHECK(Storage::alloc_count() == before);
    CHECK(r.storage_id() == base.storage_id());
    CHECK(v.storage_id() == base.storage_id());
    CHECK(c.storage_id() == base.storage_id());
    CHECK(r.offset() == 4);
    CHECK(v.offset() == 4);
    CHECK(c.offset() == 4);
    CHECK(r.data_ptr<float>() == base.data_ptr<float>() + 4);
    CHECK(v.data_ptr<float>() == r.data_ptr<float>());
    CHECK(c.data_ptr<float>() == rows.data_ptr<float>());
    CHECK(r.shape() == Shape({4, 2}));
    CHECK(r.strides() == Strides({2, 1}));
    for (int i = 0; i < 8; ++i)
        CHECK(v.at<float>({i}) == float(i + 4));
    r.at<float>({3, 1}) = -7.0f;
    CHECK(base.at<float>({2, 3}) == -7.0f);
    CHECK(v.at<float>({7}) == -7.0f);
    CHECK(rows.shape() == Shape({2, 4}));
}

TEST(slice_transpose_slice_materializes_correct_values)
{
    Tensor base = Tensor::empty({4, 5}, DType::F32);
    for (int i = 0; i < 20; ++i)
        base.data_ptr<float>()[i] = float(i);
    const uint64_t before = Storage::alloc_count();
    const Tensor v = base.slice(0, 1, 4).transpose(0, 1).slice(0, 1, 4);
    CHECK(Storage::alloc_count() == before);
    CHECK(v.storage_id() == base.storage_id());
    REQUIRE(v.shape() == Shape({3, 3}));
    CHECK(v.strides() == Strides({1, 5}));
    CHECK(v.offset() == 6);
    CHECK(!v.is_contiguous());
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            CHECK(v.at<float>({i, j}) == base.at<float>({j + 1, i + 1}));

    Tensor c = v.contiguous();
    CHECK(Storage::alloc_count() == before + 1);
    CHECK(c.storage_id() != base.storage_id());
    CHECK(c.is_contiguous());
    CHECK(c.offset() == 0);
    CHECK(c.shape() == v.shape());
    CHECK(c.strides() == Strides({3, 1}));
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            CHECK(c.data_ptr<float>()[i * 3 + j] == float((j + 1) * 5 + i + 1));
    c.at<float>({0, 0}) = -1.0f;
    CHECK(v.at<float>({0, 0}) == 6.0f);
    CHECK(base.at<float>({1, 1}) == 6.0f);
    Tensor again = c.contiguous();
    CHECK(Storage::alloc_count() == before + 1);
    CHECK(again.storage_id() == c.storage_id());
}

TEST(singleton_axes_do_not_prevent_contiguous_views)
{
    Tensor base = Tensor::empty({2, 1, 3}, DType::F32);
    for (int i = 0; i < 6; ++i)
        base.data_ptr<float>()[i] = float(i);
    const uint64_t before = Storage::alloc_count();
    Tensor p = base.permute({1, 0, 2});
    REQUIRE(p.shape() == Shape({1, 2, 3}));
    CHECK(p.strides() == Strides({3, 3, 1}));
    REQUIRE(p.is_contiguous());
    Tensor flat = p.reshape({6});
    Tensor c = p.contiguous();
    CHECK(Storage::alloc_count() == before);
    CHECK(flat.storage_id() == base.storage_id());
    CHECK(c.storage_id() == base.storage_id());
    for (int i = 0; i < 6; ++i)
        CHECK(flat.at<float>({i}) == float(i));
}

TEST(boss_zero_copy_discipline)
{
    const uint64_t before = Storage::alloc_count();
    Tensor base = Tensor::empty({1024, 1024}, DType::F32);
    CHECK(Storage::alloc_count() == before + 1);

    Tensor rows = base.slice(0, 0, 512);
    CHECK(Storage::alloc_count() == before + 1);
    CHECK(rows.storage_id() == base.storage_id());
    Tensor transposed = rows.transpose(0, 1);
    CHECK(Storage::alloc_count() == before + 1);
    CHECK(transposed.storage_id() == base.storage_id());
    Tensor v = transposed.slice(0, 0, 256);
    CHECK(Storage::alloc_count() == before + 1);
    CHECK(v.storage_id() == base.storage_id());
    CHECK(v.shape() == Shape({256, 512}));

    Tensor r = base.reshape({1024 * 1024});
    CHECK(Storage::alloc_count() == before + 1);
    CHECK(r.storage_id() == base.storage_id());

    Tensor t = base;
    for (int i = 0; i < 1000; ++i)
    {
        t = t.slice(1, 0, t.shape()[1]);
        CHECK(Storage::alloc_count() == before + 1);
        CHECK(t.storage_id() == base.storage_id());
    }

    Tensor a = Tensor::empty({64, 48}, DType::F32);
    CHECK(Storage::alloc_count() == before + 2);
    for (int i = 0; i < 64 * 48; ++i)
        a.data_ptr<float>()[i] = float(i);
    const uint64_t after_a = Storage::alloc_count();
    Tensor at = a.transpose(0, 1);
    CHECK(Storage::alloc_count() == after_a);
    CHECK(at.storage_id() == a.storage_id());
    REQUIRE(at.shape() == Shape({48, 64}));
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 48; ++j)
            CHECK(a.at<float>({i, j}) == at.at<float>({j, i}));
}
