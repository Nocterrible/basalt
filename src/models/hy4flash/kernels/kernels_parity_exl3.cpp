// src/models/hy4flash/kernels/kernels_parity_exl3.cpp - the dense EXL3 (mul1) projection kernels against a
// double-precision reference: the reference dequantizes the trellis with the CPU inner-matrix decoder and applies the
// normalized 128-point Sylvester Hadamard blocks and fp16 suh/svh in double. The dense prompt path (dequant to Q8
// planes + prefill::q8::gemm) is compared against the reference and against the decode-path product. Prints
// microbench lines of the dense EXL3 kernels.
#include "kernels_parity_common.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace hy4flash_kernels_parity_detail {
namespace {

namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace q8 = basalt::prefill::q8;

// In place over each 128-value block: H x / sqrt(128), H the Sylvester Hadamard matrix.
void had128(std::vector<double>& v) {
    const double scale = 1.0 / std::sqrt((double) cpu::kExl3Had);
    for (size_t b0 = 0; b0 < v.size(); b0 += (size_t) cpu::kExl3Had) {
        double* p = v.data() + b0;
        for (int len = 1; len < cpu::kExl3Had; len <<= 1)
            for (int i = 0; i < cpu::kExl3Had; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = p[j], c = p[j + len];
                    p[j] = a + c;
                    p[j + len] = a - c;
                }
        for (int i = 0; i < cpu::kExl3Had; ++i) p[i] *= scale;
    }
}

std::vector<uint16_t> randn_f16(std::mt19937& gen, size_t n) {   // sign * [0.25, 1.5]
    std::uniform_real_distribution<float> sd(0.25f, 1.5f);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2h((gen() & 1 ? 1.f : -1.f) * sd(gen));
    return v;
}

void fill_trellis(std::mt19937& gen, uint8_t* p, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 4) {
        const uint32_t w = gen();
        std::memcpy(p + i, &w, std::min<size_t>(4, bytes - i));
    }
}

struct DenseBlob {
    std::vector<uint8_t> bytes;   // [trellis output-major | suh fp16 n_in | svh fp16 rows_p]
    std::vector<uint16_t> suh, svh;
    int64_t n_in = 0, rows_p = 0;
    int k2 = 0;
    size_t vec_off = 0;
};
DenseBlob make_dense_blob(int64_t n_in, int64_t rows_p, int k2, uint32_t seed) {
    std::mt19937 gen(seed);
    DenseBlob b;
    b.n_in = n_in;
    b.rows_p = rows_p;
    b.k2 = k2;
    b.vec_off = (size_t) (n_in * rows_p * k2 / 16);
    b.suh = randn_f16(gen, (size_t) n_in);
    b.svh = randn_f16(gen, (size_t) rows_p);
    b.bytes.resize(bk::dense_exl3_blob_bytes(n_in, rows_p, k2));
    fill_trellis(gen, b.bytes.data(), b.vec_off);
    std::memcpy(b.bytes.data() + b.vec_off, b.suh.data(), b.suh.size() * 2);
    std::memcpy(b.bytes.data() + b.vec_off + b.suh.size() * 2, b.svh.data(), b.svh.size() * 2);
    return b;
}

// y[t][r] = H128(inner (H128(suh * x[t])))[r] * svh[r], in double, with inner from the CPU trellis decoder.
std::vector<double> dense_ref(const DenseBlob& b, const std::vector<float>& x, int R) {
    const int64_t n_in = b.n_in, rows_p = b.rows_p;
    std::vector<float> inner((size_t) rows_p * (size_t) n_in);
    cpu::exl3_dequant_inner(cpu::kExl3TypeBase + b.k2, b.bytes.data(), (int) n_in, (int) rows_p, inner.data());
    std::vector<double> y((size_t) R * (size_t) rows_p), vin((size_t) n_in), u((size_t) rows_p);
    for (int t = 0; t < R; ++t) {
        for (int64_t k = 0; k < n_in; ++k) vin[(size_t) k] = (double) x[(size_t) t * (size_t) n_in + (size_t) k] * (double) h2f(b.suh[(size_t) k]);
        had128(vin);
        for (int64_t r = 0; r < rows_p; ++r) {
            const float* row = &inner[(size_t) r * (size_t) n_in];
            double s = 0;
            for (int64_t k = 0; k < n_in; ++k) s += (double) row[(size_t) k] * vin[(size_t) k];
            u[(size_t) r] = s;
        }
        had128(u);
        for (int64_t r = 0; r < rows_p; ++r) y[(size_t) t * (size_t) rows_p + (size_t) r] = u[(size_t) r] * (double) h2f(b.svh[(size_t) r]);
    }
    return y;
}

// Drop the padded rows from a dense reference [R][rows_p] to [R][rows_true].
std::vector<double> compact_rows(const std::vector<double>& ref, int R, int64_t rows_true, int64_t rows_p) {
    std::vector<double> out((size_t) R * (size_t) rows_true);
    for (int t = 0; t < R; ++t)
        std::memcpy(&out[(size_t) t * (size_t) rows_true], &ref[(size_t) t * (size_t) rows_p], (size_t) rows_true * sizeof(double));
    return out;
}

struct ErrStats {
    double agg_rel = 0, nmse_pct = 0, cos = 0, max_abs = 0, max_rel = 0;
};
ErrStats err_stats(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats s;
    double se = 0, sr = 0, g2 = 0, gr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], r = ref[i], d = g - r;
        se += d * d;
        sr += r * r;
        g2 += g * g;
        gr += g * r;
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        if (std::fabs(r) > 1e-2) s.max_rel = std::max(s.max_rel, std::fabs(d) / std::fabs(r));
    }
    s.agg_rel = sr > 0 ? std::sqrt(se / sr) : 0;
    s.nmse_pct = 100.0 * s.agg_rel;
    s.cos = (g2 > 0 && sr > 0) ? gr / std::sqrt(g2 * sr) : 0;
    return s;
}

void report_agg(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    const ErrStats s = err_stats(got, ref);
    const bool ok = s.agg_rel <= tol && std::isfinite(s.agg_rel);
    std::printf("%-46s agg_rel %.3e  NMSE %.3f%%  cos %.5f  max abs %.3e  %s\n", what, s.agg_rel, s.nmse_pct, s.cos,
                s.max_abs, ok ? "ok" : "FAIL");
    failures += !ok;
}

void dense_case(const char* what, int64_t n_in, int64_t rows_true, int k2, int R, uint32_t seed) {
    const int64_t rows_p = bk::dense_exl3_rows_padded(rows_true);
    const DenseBlob b = make_dense_blob(n_in, rows_p, k2, seed);
    uint8_t* dblob = dev(b.bytes);
    const std::vector<float> x = randn((size_t) R * (size_t) n_in);
    float* dx = dev(x);
    float* dy = devf((size_t) R * (size_t) rows_true);
    const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows_true);
    void* dscr = nullptr;
    cudaMalloc(&dscr, sb);
    bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb, nullptr);
    const std::vector<float> got = host(dy, (size_t) R * (size_t) rows_true);
    report_agg(what, got, compact_rows(dense_ref(b, x, R), R, rows_true, rows_p), 1e-3);
    cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr);
}

// The scratch check is sized by the chunk the launcher actually runs (at most min(R, kDenseMul1Rows) rows): a
// caller's own short-call scratch (dense_mul1_scratch_bytes(R, n_in, n_out) for R below kDenseMul1Rows) is accepted,
// one byte less is still refused before any launch, and R above kDenseMul1Rows runs its chunks through the full
// 256-row allocation.
void dense_scratch_case() {
    const int64_t n_in = 1536, rows_true = 1536;
    {   // short call: R=16, k2=4, scratch reported for 16 rows
        const int k2 = 4, R = 16;
        const DenseBlob b = make_dense_blob(n_in, rows_true, k2, 4203);
        uint8_t* dblob = dev(b.bytes);
        const std::vector<float> x = randn((size_t) R * (size_t) n_in);
        float* dx = dev(x);
        float* dy = devf((size_t) R * (size_t) rows_true);
        const size_t sb = bk::dense_mul1_scratch_bytes(R, n_in, rows_true);
        void* dscr = nullptr;
        cudaMalloc(&dscr, sb);
        bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb, nullptr);
        const std::vector<float> got = host(dy, (size_t) R * (size_t) rows_true);
        report_agg("dense_mul1_gemm 1536x1536 k2=4 R=16 own scratch", got, dense_ref(b, x, R), 1e-3);
        // negative control: the same scratch one byte short is refused before any launch
        bool threw = false, named = false;
        try {
            bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb - 1, nullptr);
        } catch (const std::exception& e) {
            threw = true;
            named = std::strstr(e.what(), "scratch_bytes below the layout size") != nullptr;
        }
        const bool neg_ok = threw && named;
        std::printf("%-46s %s\n", "  R=16 scratch minus 1 byte refused", neg_ok ? "refused" : "FAIL");
        failures += !neg_ok;
        cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr);
    }
    {   // R above kDenseMul1Rows: two chunks (256 + 44 rows) through the full allocation
        const int k2 = 4, R = 300;
        const DenseBlob b = make_dense_blob(n_in, rows_true, k2, 4204);
        uint8_t* dblob = dev(b.bytes);
        const std::vector<float> x = randn((size_t) R * (size_t) n_in);
        float* dx = dev(x);
        float* dy = devf((size_t) R * (size_t) rows_true);
        const size_t sb = bk::dense_mul1_scratch_bytes(R, n_in, rows_true);
        void* dscr = nullptr;
        cudaMalloc(&dscr, sb);
        bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb, nullptr);
        const std::vector<float> got = host(dy, (size_t) R * (size_t) rows_true);
        std::vector<float> xsub, sub;
        for (int r : {0, 255, 256, 299}) {
            xsub.insert(xsub.end(), x.begin() + (size_t) r * n_in, x.begin() + (size_t) (r + 1) * n_in);
            sub.insert(sub.end(), got.begin() + (size_t) r * rows_true, got.begin() + (size_t) (r + 1) * rows_true);
        }
        report_agg("dense_mul1_gemm 1536x1536 k2=4 R=300 chunks", sub, dense_ref(b, xsub, 4), 1e-3);
        cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr);
    }
}

// The dense EXL3 projections: the decode/window kernel against the double reference, and the prompt Q8 path
// (dequantized Q8 planes + prefill::q8::gemm) against the reference and the decode-path product.
void dense_prompt_case() {
    const int64_t n_in = 1536, rows = 1536;
    const int k2 = 12, R = 48;
    const DenseBlob b = make_dense_blob(n_in, rows, k2, 4201);
    uint8_t* dblob = dev(b.bytes);
    const std::vector<float> x = randn((size_t) 64 * (size_t) n_in);
    float* dx = dev(x);
    float* dyq = devf((size_t) 64 * (size_t) rows);
    float* dyd = devf((size_t) R * (size_t) rows);
    const size_t q8b = bk::dense_q8_scratch_bytes(rows, n_in);
    void* dq8 = nullptr;
    cudaMalloc(&dq8, q8b);
    bk::dense_mul1_to_q8(dblob, dq8, q8b, (int) n_in, (int) rows, k2, nullptr);
    const int8_t* codes = (const int8_t*) dq8;
    const uint16_t* scales = (const uint16_t*) ((const char*) dq8 + bk::dense_q8_scales_offset(rows, n_in));
    const size_t ab = q8::act_bytes(64, n_in);
    void* dact = nullptr;
    cudaMalloc(&dact, ab);
    q8::quantize(dx, R, n_in, n_in, dact, nullptr);
    q8::gemm(codes, scales, rows, n_in, dact, R, dyq, rows, q8::Epilogue::Store, nullptr);
    const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows);
    void* dscr = nullptr;
    cudaMalloc(&dscr, sb);
    bk::dense_mul1_gemm(dblob, dx, dyd, (int) n_in, (int) rows, R, k2, dscr, sb, nullptr);
    const std::vector<float> gotq = host(dyq, (size_t) R * (size_t) rows);
    const std::vector<float> gotd = host(dyd, (size_t) R * (size_t) rows);
    const std::vector<double> ref = dense_ref(b, x, R);
    report_agg("dense_mul1_to_q8 + q8::gemm 1536x1536 k2=12 R=48", gotq, ref, 2e-2);
    report_agg("  decode path, same R", gotd, ref, 1e-3);
    report_agg("  prompt vs decode", gotq, std::vector<double>(gotd.begin(), gotd.end()), 2e-2);
    // Row invariance: R = 40 and R = 64 on the same first vectors, first 40 rows bitwise
    float* dy40 = devf((size_t) 40 * (size_t) rows);
    q8::quantize(dx, 40, n_in, n_in, dact, nullptr);
    q8::gemm(codes, scales, rows, n_in, dact, 40, dy40, rows, q8::Epilogue::Store, nullptr);
    q8::quantize(dx, 64, n_in, n_in, dact, nullptr);
    q8::gemm(codes, scales, rows, n_in, dact, 64, dyq, rows, q8::Epilogue::Store, nullptr);
    const std::vector<float> r40 = host(dy40, (size_t) 40 * (size_t) rows);
    const std::vector<float> r64 = host(dyq, (size_t) 64 * (size_t) rows);
    const bool same = std::memcmp(r40.data(), r64.data(), r40.size() * 4) == 0;
    std::printf("%-46s %s\n", "  q8 row invariance R=40 vs R=64", same ? "bitwise" : "FAIL");
    failures += !same;
    cudaFree(dblob); cudaFree(dx); cudaFree(dyq); cudaFree(dyd); cudaFree(dq8); cudaFree(dact); cudaFree(dscr); cudaFree(dy40);
}

// Microbench: us a call and the achieved GB/s over the bytes the call reads and writes.
template <class F>
double bench_us(F&& f, int iters) {
    for (int i = 0; i < 3; ++i) f();
    cudaDeviceSynchronize();
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return (double) ms * 1e3 / iters;
}
void bench_line(const char* what, int64_t cols, int64_t rows, double us, double bytes) {
    std::printf("bench: %-22s %lldx%lld: %.1f us (%.1f GB/s)\n", what, (long long) cols, (long long) rows, us,
                bytes / us / 1e3);
}

// Dense EXL3 kernels: dense_mul1_gemm (decode-path product) and dense_mul1_to_q8 (prompt Q8 dequant).
void bench_exl3_dense() {
    const int64_t n_in = 1536, rows = 1536;
    const int k2 = 12, R = 48;
    const DenseBlob b = make_dense_blob(n_in, rows, k2, 4203);
    uint8_t* dblob = dev(b.bytes);
    const std::vector<float> x = randn((size_t) R * (size_t) n_in);
    float* dx = dev(x);
    float* dy = devf((size_t) R * (size_t) rows);
    const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows);
    const size_t q8b = bk::dense_q8_scratch_bytes(rows, n_in);
    void *dscr = nullptr, *dq8 = nullptr;
    cudaMalloc(&dscr, sb);
    cudaMalloc(&dq8, q8b);
    const double blob_b = (double) bk::dense_exl3_blob_bytes(n_in, rows, k2);
    bench_line("dense_mul1_gemm", n_in, rows,
               bench_us([&] { bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows, R, k2, dscr, sb, nullptr); }, 20),
               blob_b + (double) R * (n_in + rows) * 4.0);
    bench_line("dense_mul1_to_q8", n_in, rows,
               bench_us([&] { bk::dense_mul1_to_q8(dblob, dq8, q8b, (int) n_in, (int) rows, k2, nullptr); }, 20),
               blob_b + (double) q8b);
    cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr); cudaFree(dq8);
}

}  // namespace

void test_exl3_dense() {
    // (1) square latent 1536x1536 k2=12: double reference and R=1 vs R=16 row identity
    dense_case("dense_mul1_gemm 1536x1536 k2=12 R=16", 1536, 1536, 12, 16, 4101);
    {
        const int64_t n_in = 1536, rows = 1536;
        const int k2 = 12, R = 16;
        const DenseBlob b = make_dense_blob(n_in, rows, k2, 4101);
        uint8_t* dblob = dev(b.bytes);
        const std::vector<float> x = randn((size_t) R * (size_t) n_in);
        float *dx = dev(x), *dy = devf((size_t) R * (size_t) rows), *dy1 = devf((size_t) rows);
        const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows);
        void* dscr = nullptr;
        cudaMalloc(&dscr, sb);
        bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows, R, k2, dscr, sb, nullptr);
        const std::vector<float> got = host(dy, (size_t) R * (size_t) rows);
        bk::dense_mul1_gemm(dblob, dx, dy1, (int) n_in, (int) rows, 1, k2, dscr, sb, nullptr);
        const std::vector<float> one = host(dy1, (size_t) rows);
        const bool same = std::memcmp(one.data(), got.data(), (size_t) rows * 4) == 0;
        std::printf("%-46s %s\n", "  dense_mul1_gemm R=1 vs R=16 row 0", same ? "bitwise" : "FAIL");
        failures += !same;
        cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dy1); cudaFree(dscr);
    }
    // (2) padded-row class: 3072 inputs, 576 true rows (640 stored, the attn_kv_a_mqa-wide tail), k2=12, R=4
    dense_case("dense_mul1_gemm 3072->576 (640 padded) k2=12 R=4", 3072, 576, 12, 4, 4102);
    // (3) small 256x256 R=4 across the mul1 rates
    for (int k2 : {2, 4, 8, 10, 12, 14, 16}) {
        char name[64];
        std::snprintf(name, sizeof name, "dense_mul1_gemm 256x256 k2=%-2d R=4", k2);
        dense_case(name, 256, 256, k2, 4, (uint32_t) (4110 + k2));
    }
    // (4) prompt Q8 path vs the reference and the decode path, row invariance
    dense_prompt_case();
    dense_scratch_case();
    bench_exl3_dense();
}

}  // namespace hy4flash_kernels_parity_detail
