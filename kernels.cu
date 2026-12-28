#include <cuda_runtime.h>
#include <cstdint>

// ---------------------------------------------------------------------------
// Sieve 2
// ---------------------------------------------------------------------------

__device__ __forceinline__ void warp_append(uint32_t *list, uint32_t *counter,
                                            uint32_t val) {
    unsigned active = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs(active) - 1;
    int total = __popc(active);

    uint32_t warp_base = 0;
    if (lane == leader)
        warp_base = atomicAdd(counter, (uint32_t)total);
    warp_base = __shfl_sync(active, warp_base, leader);

    int offset = __popc(active & ((1u << lane) - 1u));
    list[warp_base + offset] = val;
}

// Keep survivors o where baseK + o is not divisible by any prime in the
// 26 M_n groups. xx is flattened; xx_offsets[j] is the word index of group j.
__global__ void sieve2_kernel(const uint32_t *__restrict__ survivors,
                              uint32_t n_survivors,
                              const uint32_t *__restrict__ xx,
                              const uint32_t *__restrict__ xx_offsets,
                              const uint32_t *__restrict__ mn_products,
                              const uint32_t *__restrict__ kmod,
                              uint32_t *__restrict__ list2,
                              uint32_t *__restrict__ count) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < n_survivors; i += stride) {
        uint32_t o = survivors[i];
        bool ok = true;
        #pragma unroll
        for (int j = 0; j < 26; ++j) {
            uint32_t ix = (o + kmod[j]) % mn_products[j];
            if ((xx[xx_offsets[j] + (ix >> 5)] >> (ix & 31)) & 1u) {
                ok = false;
                break;
            }
        }
        if (ok) warp_append(list2, count, o);
    }
}

// ---------------------------------------------------------------------------
// 128-bit Montgomery arithmetic (64-bit limbs)
// ---------------------------------------------------------------------------

struct u128 {
    uint64_t lo, hi;
};

struct u128_dev {
    uint64_t lo, hi;
};

namespace mont128 {

__device__ __forceinline__ bool geq(u128 a, u128 b) {
    return a.hi > b.hi || (a.hi == b.hi && a.lo >= b.lo);
}

__device__ __forceinline__ void sub_inplace(u128 &a, u128 b) {
    asm("sub.cc.u64 %0, %0, %2;\n\t"
        "subc.u64    %1, %1, %3;"
        : "+l"(a.lo), "+l"(a.hi) : "l"(b.lo), "l"(b.hi));
}

__device__ __forceinline__ uint64_t n0prime(uint64_t a) {
    uint64_t x = (3ULL * a) ^ 2ULL;  // 5 correct bits
    x *= 2ULL - a * x;
    x *= 2ULL - a * x;
    x *= 2ULL - a * x;
    x *= 2ULL - a * x;
    return 0ULL - x;
}

__device__ __forceinline__ void mont_double(u128 &a, u128 n) {
    uint64_t top = a.hi >> 63;
    a.hi = (a.hi << 1) | (a.lo >> 63);
    a.lo <<= 1;
    if (top || geq(a, n)) sub_inplace(a, n);
}

struct u256 { uint64_t d0, d1, d2, d3; };

__device__ __forceinline__ u256 square256(u128 a) {
    uint64_t p0_lo = a.lo * a.lo;
    uint64_t p0_hi = __umul64hi(a.lo, a.lo);
    uint64_t m_lo  = a.lo * a.hi;
    uint64_t m_hi  = __umul64hi(a.lo, a.hi);
    uint64_t p2_lo = a.hi * a.hi;
    uint64_t p2_hi = __umul64hi(a.hi, a.hi);

    uint64_t m0 = m_lo << 1;
    uint64_t m1 = (m_hi << 1) | (m_lo >> 63);
    uint64_t m2 = m_hi >> 63;

    u256 x;
    x.d0 = p0_lo;
    asm("add.cc.u64  %0, %3, %4;\n\t"
        "addc.cc.u64 %1, %5, %6;\n\t"
        "addc.u64    %2, %7, %8;"
        : "=l"(x.d1), "=l"(x.d2), "=l"(x.d3)
        : "l"(p0_hi), "l"(m0), "l"(p2_lo), "l"(m1), "l"(p2_hi), "l"(m2));
    return x;
}

__device__ __forceinline__ u128 mont_reduce2(u256 t, u128 n, uint64_t n0p) {
    uint64_t t0 = t.d0, t1 = t.d1, t2 = t.d2, t3 = t.d3, t4 = 0;

    // Step 0: clear t0
    {
        uint64_t m = t0 * n0p;
        uint64_t p0_lo = m * n.lo,       p0_hi = __umul64hi(m, n.lo);
        uint64_t p1_lo = m * n.hi,       p1_hi = __umul64hi(m, n.hi);
        asm("add.cc.u64  %0, %0, %5;\n\t"
            "addc.cc.u64 %1, %1, %6;\n\t"
            "addc.cc.u64 %2, %2, 0;\n\t"
            "addc.cc.u64 %3, %3, 0;\n\t"
            "addc.u64    %4, 0, 0;"
            : "+l"(t0), "+l"(t1), "+l"(t2), "+l"(t3), "=l"(t4)
            : "l"(p0_lo), "l"(p0_hi));
        asm("add.cc.u64  %0, %0, %4;\n\t"
            "addc.cc.u64 %1, %1, %5;\n\t"
            "addc.cc.u64 %2, %2, 0;\n\t"
            "addc.u64    %3, %3, 0;"
            : "+l"(t1), "+l"(t2), "+l"(t3), "+l"(t4)
            : "l"(p1_lo), "l"(p1_hi));
    }
    // Step 1: clear t1
    {
        uint64_t m = t1 * n0p;
        uint64_t p0_lo = m * n.lo,       p0_hi = __umul64hi(m, n.lo);
        uint64_t p1_lo = m * n.hi,       p1_hi = __umul64hi(m, n.hi);
        asm("add.cc.u64  %0, %0, %4;\n\t"
            "addc.cc.u64 %1, %1, %5;\n\t"
            "addc.cc.u64 %2, %2, 0;\n\t"
            "addc.u64    %3, %3, 0;"
            : "+l"(t1), "+l"(t2), "+l"(t3), "+l"(t4)
            : "l"(p0_lo), "l"(p0_hi));
        asm("add.cc.u64  %0, %0, %3;\n\t"
            "addc.cc.u64 %1, %1, %4;\n\t"
            "addc.u64    %2, %2, 0;"
            : "+l"(t2), "+l"(t3), "+l"(t4)
            : "l"(p1_lo), "l"(p1_hi));
    }

    u128 res{t2, t3};
    if (t4 || geq(res, n)) sub_inplace(res, n);
    return res;
}

// 2^128 mod Q, by doublings from 2^(bitlen-1).
__device__ __forceinline__ u128 mont_one(u128 q) {
    int bitlen = (q.hi != 0) ? (128 - __clzll(q.hi)) : (64 - __clzll(q.lo));
    int shift = bitlen - 1;
    u128 r{0, 0};
    if (shift >= 64) r.hi = 1ULL << (shift - 64);
    else             r.lo = 1ULL << shift;
    for (int i = 0, steps = 128 - shift; i < steps; ++i) mont_double(r, q);
    return r;
}

// Q = 2*P*k + 1. Host must guarantee Q < 2^128 (checked via maxK).
__device__ __forceinline__ u128 calc_q(uint64_t P, u128 k) {
    uint64_t lo = k.lo * P;
    uint64_t hi = __umul64hi(k.lo, P) + k.hi * P;
    u128 q;
    q.hi = (hi << 1) | (lo >> 63);
    q.lo = (lo << 1) | 1ULL;
    return q;
}

__device__ __forceinline__ bool is_factor(uint64_t P, int top_bit, u128 k) {
    u128 q = calc_q(P, k);
    u128 one_bar = mont_one(q);
    uint64_t n0p = n0prime(q.lo);

    u128 a = one_bar;
    mont_double(a, q);  // A now represents 2 (MSB of P skipped)

    for (int b = top_bit - 1; b >= 0; --b) {
        a = mont_reduce2(square256(a), q, n0p);
        if ((P >> b) & 1ULL) mont_double(a, q);
    }
    return a.lo == one_bar.lo && a.hi == one_bar.hi;
}

}  // namespace mont128

// ---------------------------------------------------------------------------
// Trial factoring
// ---------------------------------------------------------------------------

__global__ void tf_kernel(uint64_t P, int top_bit,
                          uint64_t base_lo, uint64_t base_hi,
                          const uint32_t *__restrict__ list2, uint32_t limit,
                          u128_dev *__restrict__ found, uint32_t *__restrict__ n_found) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < limit; i += stride) {
        uint64_t o = list2[i];
        u128 k;
        asm("add.cc.u64 %0, %2, %4;\n\t"
            "addc.u64   %1, %3, 0;"
            : "=l"(k.lo), "=l"(k.hi) : "l"(base_lo), "l"(base_hi), "l"(o));
        if ((k.lo | k.hi) == 0) continue;

        if (mont128::is_factor(P, top_bit, k)) {
            uint32_t idx = atomicAdd(n_found, 1u);
	    if (idx < 1024) {
		    found[idx].lo = k.lo;
		    found[idx].hi = k.hi;
	    }
        }
    }
}
