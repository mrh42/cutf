#pragma once
#include <cstdint>
#include <vector>
#include <cstddef>

inline constexpr uint32_t kM = 446185740U;  // 4*3*5*7*11*13*17*19*23

struct MnGroup {
    uint32_t product;
    uint32_t primes[5];
    uint8_t  nprimes;
};

inline constexpr MnGroup kMnGroups[26] = {
    {   6188209U, {179, 181, 191}, 3},
    {   7566179U, {193, 197, 199}, 3},
    {  58642669U, { 29,  31,  37,  41,  43}, 5},
    {   8965109U, { 47,  53,  59,  61}, 4},
    {  27433619U, { 67,  71,  73,  79}, 4},
    {  72370439U, { 83,  89,  97, 101}, 4},
    { 135745657U, {103, 107, 109, 113}, 4},
    {   2279269U, {127, 131, 137}, 3},
    {   3532343U, {149, 151, 157}, 3},
    {   4709233U, {163, 167, 173}, 3},
    {  10681031U, {211, 223, 227}, 3},
    {  12752323U, {229, 233, 239}, 3},
    {  15546187U, {241, 251, 257}, 3},
    {   9833833U, {139, 263, 269}, 3},
    {  21093827U, {271, 277, 281}, 3},
    {  25456133U, {283, 293, 307}, 3},
    {  30857731U, {311, 313, 317}, 3},
    {  38706809U, {331, 337, 347}, 3},
    {  44227723U, {349, 353, 359}, 3},
    {  51881689U, {367, 373, 379}, 3},
    {  59147839U, {383, 389, 397}, 3},
    {  68719771U, {401, 409, 419}, 3},
    {  78568283U, {421, 431, 433}, 3},
    {  87320173U, {439, 443, 449}, 3},
    {  97543451U, {457, 461, 463}, 3},
    { 108938491U, {467, 479, 487}, 3},
};

inline constexpr uint32_t kSmallPrimes[] = {3, 5, 7, 11, 13, 17, 19, 23};

struct SieveTables {
    // Offsets o in [0, kM) surviving the mod-8 and primes <= 23 tests.
    std::vector<uint32_t> survivors;

    // Xx[j] is a bitset over [0, kMnGroups[j].product): bit t is set iff
    // 2*P*t + 1 is divisible by at least one prime in group j.
    std::vector<uint32_t> xx;          // flattened, see xxOffset()
    uint32_t xxWords[26];

    static size_t xxOffset(int j) {
        size_t off = 0;
        for (int k = 0; k < j; ++k) off += (kMnGroups[k].product + 31) / 32;
        return off;
    }
    bool xxTest(int j, uint32_t t) const {
        return (xx[xxOffset(j) + (t >> 5)] >> (t & 31)) & 1U;
    }
};

// Build both structures for exponent P. P must be odd.
SieveTables buildSieveTables(uint64_t P);

// Second sieve for one chunk: keep survivors o where K = baseK + o passes
// every group lookup. baseK is an unsigned __int128.
std::vector<uint32_t> filterChunk(const SieveTables& tables, uint64_t P,
                                  unsigned __int128 baseK);
