#include "sieve.h"
#include <cstdio>
#include <cstdlib>

using u128 = unsigned __int128;

static void fail(const char* msg) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }

static bool dividesAny(uint64_t P, uint64_t i, const uint32_t* primes, size_t n) {
    u128 Q = (u128)2 * P * i + 1;
    for (size_t k = 0; k < n; ++k) if (Q % primes[k] == 0) return true;
    return false;
}

static void testFirstSieve(uint64_t P, const SieveTables& t) {
    // Walk i in order, checking membership exactly.
    size_t next = 0;
    for (uint32_t i = 0; i < kM; ++i) {
        bool expect = ((2 * (P & 7U) * (uint32_t)i + 1) & 7U) != 3 &&
                      ((2 * (P & 7U) * (uint32_t)i + 1) & 7U) != 5 &&
                      !dividesAny(P, i, kSmallPrimes, 8);
        bool got = next < t.survivors.size() && t.survivors[next] == i;
        if (got) ++next;
        if (expect != got) {
            std::fprintf(stderr, "P=%llu i=%u expect=%d got=%d\n",
                         (unsigned long long)P, i, (int)expect, (int)got);
            fail("first sieve mismatch");
        }
    }
    if (next != t.survivors.size()) fail("survivor count mismatch");
    if (P > 23 && t.survivors.size() != 72990720U)
        std::fprintf(stderr, "note: P=%llu survivors=%zu (expected 72990720)\n",
                     (unsigned long long)P, t.survivors.size());
}

static void testXx(uint64_t P, const SieveTables& t) {
    for (int j = 0; j < 26; ++j) {
        for (uint32_t i = 0; i < kMnGroups[j].product; ++i) {
            bool expect = dividesAny(P, i, kMnGroups[j].primes, kMnGroups[j].nprimes);
            if (expect != t.xxTest(j, i)) {
                std::fprintf(stderr, "P=%llu group=%d i=%u expect=%d got=%d\n",
                             (unsigned long long)P, j, i, (int)expect,
                             (int)t.xxTest(j, i));
                fail("Xx mismatch");
            }
        }
    }
}

static void testFilterChunk(uint64_t P, const SieveTables& t, u128 baseK) {
    std::vector<uint32_t> got = filterChunk(t, P, baseK);

    // Flatten all group primes once.
    uint32_t all[128]; size_t n = 0;
    for (int j = 0; j < 26; ++j)
        for (uint8_t k = 0; k < kMnGroups[j].nprimes; ++k) all[n++] = kMnGroups[j].primes[k];

    std::vector<uint32_t> expect;
    for (uint32_t o : t.survivors) {
        u128 K = baseK + o;
        u128 Q = (u128)2 * P * K + 1;
        bool ok = true;
        for (size_t k = 0; k < n && ok; ++k) if (Q % all[k] == 0) ok = false;
        if (ok) expect.push_back(o);
    }
    if (got != expect) fail("filterChunk mismatch");
}

int main() {
    const uint64_t exponents[] = {5, 7, 11, 17, 1031, 4112322971ULL};
    for (uint64_t P : exponents) {
        SieveTables t = buildSieveTables(P);

        testFirstSieve(P, t);
        testXx(P, t);
        testFilterChunk(P, t, 0);
        testFilterChunk(P, t, 1);
        testFilterChunk(P, t, kM - 1);
        testFilterChunk(P, t, (u128)kM);
        testFilterChunk(P, t, (u128)123456789);
        testFilterChunk(P, t, (u128)1 << 90);
        std::printf("P=%llu OK  survivors=%zu  chunk-survivors=%zu\n",
                    (unsigned long long)P, t.survivors.size(),
                    filterChunk(t, P, 0).size());
    }
    std::printf("all sieve tests passed\n");
    return 0;
}
