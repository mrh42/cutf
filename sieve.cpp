#include "sieve.h"
#include <algorithm>

namespace {

// Inverse of a mod m (m prime here); returns 0 if a % m == 0.
uint32_t modInverse(uint32_t a, uint32_t m) {
    a %= m;
    if (a == 0) return 0;
    int64_t t = 0, newt = 1, r = m, newr = a;
    while (newr != 0) {
        int64_t q = r / newr;
        std::swap(t, newt);  newt -= q * t;
        std::swap(r, newr);  newr -= q * r;
    }
    return (uint32_t)((t % m + m) % m);
}

// First i >= 0 with (1 + 2*P*i) % q == 0; returns q if never (q | P).
uint32_t firstHit(uint64_t P, uint32_t q) {
    uint32_t inv = modInverse(2 * (uint32_t)(P % q), q);
    return inv == 0 ? q : (q - inv) % q;
}

inline void setBit(std::vector<uint32_t>& bits, uint32_t i) {
    bits[i >> 5] |= 1U << (i & 31);
}
inline bool testBit(const std::vector<uint32_t>& bits, uint32_t i) {
    return (bits[i >> 5] >> (i & 31)) & 1U;
}

}  // namespace

SieveTables buildSieveTables(uint64_t P) {
    SieveTables tables;

    // --- First sieve: eliminate offsets divisible by a small prime. ---
    std::vector<uint32_t> eliminated((kM + 31) / 32, 0);
    for (uint32_t q : kSmallPrimes) {
        uint32_t i0 = firstHit(P, q);
        if (i0 == q) continue;  // q divides P: never divides 2*P*i+1
        for (uint32_t i = i0; i < kM; i += q) setBit(eliminated, i);
    }

    // Q mod 8 depends only on i mod 4 (P odd => 2P mod 8 is 2 or 6).
    bool keepMod8[4];
    for (int i = 0; i < 4; ++i) {
        uint32_t r = (uint32_t)(1 + 2 * (P & 7U) * (uint32_t)i) & 7U;
        keepMod8[i] = (r == 1 || r == 7);
    }

    tables.survivors.reserve(73'000'000);
    for (uint32_t i = 0; i < kM; ++i)
        if (!testBit(eliminated, i) && keepMod8[i & 3])
            tables.survivors.push_back(i);

    // --- Xx bitsets for the second sieve. ---
    size_t totalWords = 0;
    for (int j = 0; j < 26; ++j) {
        tables.xxWords[j] = (kMnGroups[j].product + 31) / 32;
        totalWords += tables.xxWords[j];
    }
    tables.xx.assign(totalWords, 0);

    for (int j = 0; j < 26; ++j) {
        uint32_t base = (uint32_t)totalWords;  // recomputed below via xxOffset
        (void)base;
        for (uint8_t k = 0; k < kMnGroups[j].nprimes; ++k) {
            uint32_t q = kMnGroups[j].primes[k];
            uint32_t i0 = firstHit(P, q);
            if (i0 == q) continue;  // q divides P
            for (uint32_t i = i0; i < kMnGroups[j].product; i += q) {
                size_t w = SieveTables::xxOffset(j) + (i >> 5);
                tables.xx[w] |= 1U << (i & 31);
            }
        }
    }
    return tables;
}

std::vector<uint32_t> filterChunk(const SieveTables& tables, uint64_t P,
                                  unsigned __int128 baseK) {
    uint32_t kmod[26];
    for (int j = 0; j < 26; ++j)
        kmod[j] = (uint32_t)(baseK % kMnGroups[j].product);

    P = P;
    std::vector<uint32_t> out;
    out.reserve(tables.survivors.size() / 2);
    for (uint32_t o : tables.survivors) {
        bool ok = true;
        for (int j = 0; j < 26 && ok; ++j) {
            uint32_t ix = (o + kmod[j]) % kMnGroups[j].product;
            if (tables.xxTest(j, ix)) ok = false;
        }
        if (ok) out.push_back(o);
    }
    return out;
}
