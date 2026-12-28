#include "sieve.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using u128 = unsigned __int128;

// Host-side mirror of the struct in kernels.cu (same layout: lo, hi).
struct u128_dev {
    uint64_t lo, hi;

    bool operator==(const u128_dev &other) const {
        return lo == other.lo && hi == other.hi;
    }
    bool operator!=(const u128_dev &other) const { return !(*this == other); }
};
__global__ void sieve2_kernel(const uint32_t *__restrict__ survivors,
                              uint32_t n_survivors,
                              const uint32_t *__restrict__ xx,
                              const uint32_t *__restrict__ xx_offsets,
                              const uint32_t *__restrict__ mn_products,
                              const uint32_t *__restrict__ kmod,
                              uint32_t *__restrict__ list2,
                              uint32_t *__restrict__ count);

__global__ void tf_kernel(uint64_t P, int top_bit,
                          uint64_t base_lo, uint64_t base_hi,
                          const uint32_t *__restrict__ list2, uint32_t limit,
                          u128_dev *__restrict__ found, uint32_t *__restrict__ n_found);

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err));                   \
            std::exit(1);                                                       \
        }                                                                      \
    } while (0)

namespace {

[[noreturn]] void fail(const char *msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

// ---------------------------------------------------------------------------
// CPU reference for trial factoring: 2^P mod Q == 1 via double-and-add.
// Independent of the Montgomery code on the GPU.
// ---------------------------------------------------------------------------

u128 addmod(u128 a, u128 b, u128 m) {
    // a, b < m; result < m, so a + b is representable iff a < m - b.
    return (a >= m - b) ? a - (m - b) : a + b;
}

u128 mulmod(u128 a, u128 b, u128 m) {
    u128 res = 0;
    while (b) {
        if (b & 1) res = addmod(res, a, m);
        a = addmod(a, a, m);
        b >>= 1;
    }
    return res;
}

u128 powmod(u128 base, uint64_t exp, u128 m) {
    u128 res = 1 % m;
    while (exp) {
        if (exp & 1) res = mulmod(res, base, m);
        base = mulmod(base, base, m);
        exp >>= 1;
    }
    return res;
}

bool is_factor_cpu(uint64_t P, u128 K) {
    u128 Q = (u128)2 * P * K + 1;
    return powmod(2, P, Q) == 1;
}

bool less_u128_dev(const u128_dev &a, const u128_dev &b) {
    return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
}

// ---------------------------------------------------------------------------
// sieve2 vs host filterChunk
// ---------------------------------------------------------------------------

void test_sieve2(uint64_t P) {
    SieveTables tables = buildSieveTables(P);
    const uint32_t n_surv = (uint32_t)tables.survivors.size();

    uint32_t xx_offsets[26], mn_products[26];
    for (int j = 0; j < 26; ++j) {
        xx_offsets[j] = (uint32_t)SieveTables::xxOffset(j);
        mn_products[j] = kMnGroups[j].product;
    }

    uint32_t *d_survivors, *d_xx, *d_xx_offsets, *d_mn, *d_kmod, *d_list2, *d_count;
    CUDA_CHECK(cudaMalloc(&d_survivors, n_surv * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_xx, tables.xx.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_xx_offsets, sizeof(xx_offsets)));
    CUDA_CHECK(cudaMalloc(&d_mn, sizeof(mn_products)));
    CUDA_CHECK(cudaMalloc(&d_kmod, sizeof(uint32_t) * 26));
    CUDA_CHECK(cudaMalloc(&d_list2, n_surv * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_survivors, tables.survivors.data(),
                          n_surv * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xx, tables.xx.data(),
                          tables.xx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xx_offsets, xx_offsets, sizeof(xx_offsets),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mn, mn_products, sizeof(mn_products),
                          cudaMemcpyHostToDevice));

    const u128 bases[] = {0, 1, kM - 1, kM, (u128)123456789, (u128)1 << 90};

    int blocks = 1024, threads = 256;
    for (u128 baseK : bases) {
        uint32_t kmod[26];
        for (int j = 0; j < 26; ++j)
            kmod[j] = (uint32_t)(baseK % kMnGroups[j].product);

        std::vector<uint32_t> expect = filterChunk(tables, P, baseK);
        std::sort(expect.begin(), expect.end());

        CUDA_CHECK(cudaMemcpy(d_kmod, kmod, sizeof(kmod), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_count, 0, sizeof(uint32_t)));
        sieve2_kernel<<<blocks, threads>>>(d_survivors, n_surv, d_xx, d_xx_offsets,
                                           d_mn, d_kmod, d_list2, d_count);
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t got_n;
        CUDA_CHECK(cudaMemcpy(&got_n, d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::vector<uint32_t> got(got_n);
        CUDA_CHECK(cudaMemcpy(got.data(), d_list2, got_n * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        std::sort(got.begin(), got.end());  // warp_append order is unspecified

        if (got != expect) {
            std::fprintf(stderr, "P=%llu baseK=%llu got=%u expect=%zu\n",
                         (unsigned long long)P, (unsigned long long)(uint64_t)baseK,
                         got_n, expect.size());
            fail("sieve2 mismatch");
        }
        std::printf("  P=%llu baseK=%llu OK  (%u survivors)\n",
                    (unsigned long long)P, (unsigned long long)(uint64_t)baseK, got_n);
    }

    cudaFree(d_survivors); cudaFree(d_xx); cudaFree(d_xx_offsets);
    cudaFree(d_mn); cudaFree(d_kmod); cudaFree(d_list2); cudaFree(d_count);
}

// ---------------------------------------------------------------------------
// tf_kernel vs CPU powmod reference
// ---------------------------------------------------------------------------

void test_tf(uint64_t P, u128 baseK, uint32_t n_offsets) {
    std::vector<uint32_t> list2(n_offsets);
    for (uint32_t i = 0; i < n_offsets; ++i) list2[i] = i;

    std::vector<u128_dev> expect;
    for (uint32_t o : list2) {
        u128 K = baseK + o;
        if (K == 0) continue;
        if (is_factor_cpu(P, K)) {
		u128_dev entry;
		entry.lo = (uint64_t)K;
		entry.hi = (uint64_t)(K >> 64);
		expect.push_back(entry);
	}
    }
    std::sort(expect.begin(), expect.end(), less_u128_dev);

    uint32_t *d_list2; u128_dev *d_found; uint32_t *d_n_found;
    CUDA_CHECK(cudaMalloc(&d_list2, list2.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_found, 1024 * sizeof(u128_dev)));
    CUDA_CHECK(cudaMalloc(&d_n_found, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_list2, list2.data(), list2.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));

    int top_bit = 63 - __builtin_clzll(P);
    CUDA_CHECK(cudaMemset(d_n_found, 0, sizeof(uint32_t)));
    tf_kernel<<<1024, 256>>>(P, top_bit, (uint64_t)baseK, (uint64_t)(baseK >> 64),
                              d_list2, (uint32_t)list2.size(), d_found, d_n_found);
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t got_n;
    CUDA_CHECK(cudaMemcpy(&got_n, d_n_found, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (got_n > 1024) fail("found buffer overflow in test");
    std::vector<u128_dev> got(got_n);
    if (got_n)
        CUDA_CHECK(cudaMemcpy(got.data(), d_found, got_n * sizeof(u128_dev),
                              cudaMemcpyDeviceToHost));
    std::sort(got.begin(), got.end(), less_u128_dev);

    if (got != expect) {
        std::fprintf(stderr, "P=%llu baseK=%llu got=%u expect=%zu\n",
                     (unsigned long long)P, (unsigned long long)(uint64_t)baseK,
                     got_n, expect.size());
        fail("tf_kernel mismatch");
    }
    std::printf("  P=%llu baseK=%llu offsets=%u OK  (%u factor(s))\n",
                (unsigned long long)P, (unsigned long long)(uint64_t)baseK,
                n_offsets, got_n);

    cudaFree(d_list2); cudaFree(d_found); cudaFree(d_n_found);
}

}  // namespace

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s\n", prop.name);

    std::printf("sieve2 tests:\n");
    test_sieve2(1031);
    test_sieve2(4112322971ULL);

    std::printf("tf tests:\n");
    // Known hit: P=23, K=1 -> Q=47 divides 2^23-1.
    test_tf(23, 1, 1000);
    // P=11 has a factor at small K (Q=23, K=1).
    test_tf(11, 1, 1000);
    // No-hit ranges for the realistic exponent; still checked against CPU.
    test_tf(4112322971ULL, 1, 20000);
    test_tf(4112322971ULL, (u128)1 << 90, 20000);
    test_tf(1031, (u128)1 << 90, 20000);

    std::printf("all kernel tests passed\n");
    return 0;
}
