#include <unistd.h>
#include <limits.h>

#include "sieve.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

using u128 = unsigned __int128;

struct u128_dev {
    uint64_t lo, hi;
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
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

// ---------------------------------------------------------------------------
// CPU reference: 2^P mod Q == 1 (for verifying GPU hits before reporting).
// ---------------------------------------------------------------------------

u128 addmod(u128 a, u128 b, u128 m) {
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

// Deterministic Miller-Rabin for 64-bit n (first 12 prime bases).
bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    for (uint64_t p : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int r = 0;
    while ((d & 1) == 0) { d >>= 1; ++r; }
    for (uint64_t a : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        u128 x = powmod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int i = 1; i < r; ++i) {
            x = mulmod(x, x, n);
            if (x == n - 1) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// u128 <-> decimal string
// ---------------------------------------------------------------------------

std::string u128_to_str(u128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) {
        s += char('0' + int(v % 10));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

u128 str_to_u128(const char *s) {
    u128 res = 0;
    while (*s >= '0' && *s <= '9') res = res * 10 + u128(*s++ - '0');
    return res;
}

u128 k_from_bit(uint64_t P, unsigned bit) {
    if (bit <= 1) return 1;
    return ((u128)1 << (bit - 1)) / (u128)P;
}

double k_to_bit(uint64_t P, u128 K) {
    //if (K <= 1) return 1.0;
    u128 Q = (u128)2 * P * K + 1;
    double x = (double) Q;
    return log2(x);
}

double est_ghz_days(u128 delta_K) {
    return double(delta_K) / 2465155716822.9;
}

double monotonic_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

// ---------------------------------------------------------------------------
// Checkpoint: first line = next chunk base (decimal); rest = found K values.
// Written atomically via temp file + rename.
// ---------------------------------------------------------------------------

bool write_checkpoint(const std::string &path, u128 next_base,
                      const std::vector<u128> &found) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::trunc);
        if (!f) return false;
        f << u128_to_str(next_base) << '\n';
        for (u128 k : found) f << u128_to_str(k) << '\n';
    }
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

bool read_checkpoint(const std::string &path, u128 &next_base,
                     std::vector<u128> &found) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    if (!std::getline(f, line) || line.empty()) return false;
    next_base = str_to_u128(line.c_str());
    while (std::getline(f, line)) {
        if (!line.empty()) found.push_back(str_to_u128(line.c_str()));
    }
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Core run: test [K_lo, K_hi) in M-sized chunks, starting at `base`.
// Returns the first untested chunk base (aligned to kM).
// ---------------------------------------------------------------------------

u128 run_range(uint64_t P, u128 K_lo, u128 K_hi, int devn,
                const std::string &username, const std::string &hostname,
                bool docheckpoint) {
    // Guard: Q = 2*P*K + 1 must fit in 128 bits.
    u128 maxK = ((~(u128)0) - 1) / ((u128)2 * P);
    if (K_hi > maxK) {
        std::fprintf(stderr, "error: K_hi exceeds 128-bit limit for P=%llu\n",
                     (unsigned long long)P);
        std::exit(1);
    }

    CUDA_CHECK(cudaSetDevice(devn));
    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, devn));
    std::printf("# device %d: %s\n", devn, prop.name);

    SieveTables tables = buildSieveTables(P);
    const uint32_t n_surv = (uint32_t)tables.survivors.size();

    uint32_t xx_offsets[26], mn_products[26];
    for (int j = 0; j < 26; ++j) {
        xx_offsets[j] = (uint32_t)SieveTables::xxOffset(j);
        mn_products[j] = kMnGroups[j].product;
    }

    uint32_t *d_survivors, *d_xx, *d_xx_offsets, *d_mn, *d_kmod, *d_list2, *d_count;
    u128_dev *d_found;
    uint32_t *d_n_found;
    CUDA_CHECK(cudaMalloc(&d_survivors, n_surv * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_xx, tables.xx.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_xx_offsets, sizeof(xx_offsets)));
    CUDA_CHECK(cudaMalloc(&d_mn, sizeof(mn_products)));
    CUDA_CHECK(cudaMalloc(&d_kmod, sizeof(uint32_t) * 26));
    CUDA_CHECK(cudaMalloc(&d_list2, n_surv * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_found, 1024 * sizeof(u128_dev)));
    CUDA_CHECK(cudaMalloc(&d_n_found, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_survivors, tables.survivors.data(),
                          n_surv * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xx, tables.xx.data(),
                          tables.xx.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xx_offsets, xx_offsets, sizeof(xx_offsets),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mn, mn_products, sizeof(mn_products),
                          cudaMemcpyHostToDevice));

    cudaEvent_t ev_sieve_start, ev_sieve_stop, ev_tf_start, ev_tf_stop;
    CUDA_CHECK(cudaEventCreate(&ev_sieve_start));
    CUDA_CHECK(cudaEventCreate(&ev_sieve_stop));
    CUDA_CHECK(cudaEventCreate(&ev_tf_start));
    CUDA_CHECK(cudaEventCreate(&ev_tf_stop));

    std::string ckpt_path = std::to_string(P) + ".ckp";
    std::vector<u128> found;
    u128 base = (K_lo / kM) * kM;
    if (docheckpoint && read_checkpoint(ckpt_path, base, found)) {
        if (base < (K_lo / kM) * kM) base = (K_lo / kM) * kM;
        std::printf("# resumed from checkpoint: next base %s\n",
                    u128_to_str(base).c_str());
    }

    int top_bit = 63 - __builtin_clzll(P);
    int blocks = prop.multiProcessorCount * 32;
    int threads = 256;

    u128 last_base = base;
    double report_start = monotonic_sec();
    double run_start = report_start;
    double sieve_ms_total = 0.0;
    double tf_ms_total = 0.0;
    uint64_t timing_chunks = 0;
    double sieve_ms_report = 0.0;
    double tf_ms_report = 0.0;
    uint64_t chunks_report = 0;

    while (base < K_hi) {
        uint32_t kmod[26];
        for (int j = 0; j < 26; ++j)
            kmod[j] = (uint32_t)(base % kMnGroups[j].product);
        CUDA_CHECK(cudaMemcpy(d_kmod, kmod, sizeof(kmod), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemset(d_count, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaEventRecord(ev_sieve_start, 0));
        sieve2_kernel<<<blocks, threads>>>(d_survivors, n_surv, d_xx, d_xx_offsets,
                                           d_mn, d_kmod, d_list2, d_count);
        CUDA_CHECK(cudaEventRecord(ev_sieve_stop, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        float sieve_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&sieve_ms, ev_sieve_start, ev_sieve_stop));
        sieve_ms_total += sieve_ms;
        sieve_ms_report += sieve_ms;

        uint32_t n2;
        CUDA_CHECK(cudaMemcpy(&n2, d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemset(d_n_found, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaEventRecord(ev_tf_start, 0));
        tf_kernel<<<blocks, threads>>>(P, top_bit, (uint64_t)base, (uint64_t)(base >> 64),
                                        d_list2, n2, d_found, d_n_found);
        CUDA_CHECK(cudaEventRecord(ev_tf_stop, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
        float tf_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&tf_ms, ev_tf_start, ev_tf_stop));
        tf_ms_total += tf_ms;
        tf_ms_report += tf_ms;
        ++timing_chunks;
        ++chunks_report;

        uint32_t n_found;
        CUDA_CHECK(cudaMemcpy(&n_found, d_n_found, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        if (n_found > 1024) {
            std::fprintf(stderr, "error: found buffer overflow at base %s\n",
                         u128_to_str(base).c_str());
            std::exit(1);
        }
        if (n_found) {
            std::vector<u128_dev> buf(n_found);
            CUDA_CHECK(cudaMemcpy(buf.data(), d_found, n_found * sizeof(u128_dev),
                                  cudaMemcpyDeviceToHost));
            for (auto &fd : buf) {
                u128 K = ((u128)fd.hi << 64) | fd.lo;
                if (K < K_lo || K >= K_hi) continue;
                if (!is_factor_cpu(P, K)) {
                    std::fprintf(stderr, "error: GPU hit failed CPU verification: K=%s\n",
                                 u128_to_str(K).c_str());
                    std::exit(1);
                }
                found.push_back(K);
                std::printf("# %llu kfactor %s (%.2f bits)\n", (unsigned long long)P,
                            u128_to_str(K).c_str(), k_to_bit(P, K));
                std::fflush(stdout);
            }
        }

        base += kM;
        if (docheckpoint) write_checkpoint(ckpt_path, base, found);

        double now = monotonic_sec();
        if (now - report_start >= 10.0) {
            u128 tested = base - last_base;
            double ghz = 86400.0 * est_ghz_days(tested) / (now - report_start);
            std::printf("# K: %s/%s, %.1f GHz-d/d, elapsed %.0fs\n",
                        u128_to_str(base).c_str(), u128_to_str(K_hi).c_str(),
                        ghz, now - run_start);

            if (chunks_report) {
                double sieve_avg = sieve_ms_report / double(chunks_report);
                double tf_avg = tf_ms_report / double(chunks_report);
                double total_avg = sieve_avg + tf_avg;
                std::printf("# kernel timing: sieve2 %.2f ms/chunk (%.1f%%), "
                            "tf %.2f ms/chunk (%.1f%%), %llu chunks\n",
                            sieve_avg,
                            total_avg ? 100.0 * sieve_avg / total_avg : 0.0,
                            tf_avg,
                            total_avg ? 100.0 * tf_avg / total_avg : 0.0,
                            (unsigned long long)chunks_report);
                sieve_ms_report = 0.0;
                tf_ms_report = 0.0;
                chunks_report = 0;
            }
            report_start = now;
            last_base = base;
        }
    }

    if (timing_chunks) {
        std::printf("# total kernel timing: sieve2 %.2f ms/chunk, tf %.2f ms/chunk, "
                    "%llu chunks (%.2fs total)\n",
                    sieve_ms_total / double(timing_chunks),
                    tf_ms_total / double(timing_chunks),
                    (unsigned long long)timing_chunks,
                    (sieve_ms_total + tf_ms_total) / 1000.0);
    }
    CUDA_CHECK(cudaEventDestroy(ev_sieve_start));
    CUDA_CHECK(cudaEventDestroy(ev_sieve_stop));
    CUDA_CHECK(cudaEventDestroy(ev_tf_start));
    CUDA_CHECK(cudaEventDestroy(ev_tf_stop));

    cudaFree(d_survivors); cudaFree(d_xx); cudaFree(d_xx_offsets);
    cudaFree(d_mn); cudaFree(d_kmod); cudaFree(d_list2); cudaFree(d_count);
    cudaFree(d_found); cudaFree(d_n_found);

    if (docheckpoint) std::remove(ckpt_path.c_str());

    // Emit Prime95-compatible JSON (dedupe + drop multiples of earlier factors).
    std::sort(found.begin(), found.end());
    found.erase(std::unique(found.begin(), found.end()), found.end());
    std::vector<u128> prime_factors;
    for (u128 K : found) {
        u128 f = (u128)2 * P * K + 1;
        bool mult = false;
        for (u128 pf : prime_factors) if (f % pf == 0) { mult = true; break; }
        if (!mult) prime_factors.push_back(f);
    }

    double bitlo = k_to_bit(P, K_lo);
    if (bitlo <= 1.0) bitlo = 1.0;
    double bithi = k_to_bit(P, base);

    time_t now_utc = std::time(nullptr);
    struct tm tm_utc;
    ::gmtime_r(&now_utc, &tm_utc);
    char ts[32];
    std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", &tm_utc);

    std::string json;
    json += "{\"timestamp\":\"";
    json += ts;
    json += "\",\"exponent\":" + std::to_string(P);
    json += ",\"worktype\":\"TF\",\"status\":\"" + std::string(prime_factors.empty() ? "NF" : "F") + "\"";
    json += ",\"bitlo\":" + std::to_string((long long)std::llround(bitlo));
    json += ",\"bithi\":" + std::to_string((long long)std::floor(bithi));
    json += ",\"begink\":" + u128_to_str(K_lo);
    json += ",\"endk\":" + u128_to_str(base);
    json += ",\"rangecomplete\":true";
    if (!prime_factors.empty()) {
        json += ",\"factors\":[";
        for (size_t i = 0; i < prime_factors.size(); ++i) {
            if (i) json += ",";
            json += "\"" + u128_to_str(prime_factors[i]) + "\"";
        }
        json += "]";
    }
    json += ",\"program\":{\"name\":\"cutf2\",\"version\":\"0.1\"}";
    json += ",\"user\":\"" + username + "\",\"computer\":\"" + hostname + "\"}";

    std::printf("%s\n", json.c_str());
    std::ofstream out("results.txt", std::ios::app);
    if (out) out << json << '\n';
    return base;
}

namespace {

struct WorkEntry {
    uint64_t exponent;
    unsigned low, high;
};

// Parse "Factor=exp,low,high" or "Factor=exp,count,low,high".
bool parse_work_line(const std::string &line, WorkEntry &w) {
    if (line.rfind("Factor=", 0) != 0) return false;
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos <= line.size()) {
        size_t comma = line.find(',', pos);
        parts.push_back(line.substr(pos, comma - pos));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (parts.size() == 4) parts.erase(parts.begin() + 1);
    if (parts.size() != 3) return false;
    w.exponent = std::strtoull(parts[0].substr(7).c_str(), nullptr, 10);
    w.low = (unsigned)std::strtoul(parts[1].c_str(), nullptr, 10);
    w.high = (unsigned)std::strtoul(parts[2].c_str(), nullptr, 10);
    return w.exponent != 0 && w.high > w.low;
}

void run_worktodo(const std::string &path, int devn,
                  const std::string &username, const std::string &hostname,
                  bool docheckpoint) {
    while (true) {
        std::ifstream in(path);
        if (!in) {
            std::fprintf(stderr, "cannot open worktodo file %s\n", path.c_str());
            return;
        }
        std::vector<std::string> lines;
        std::string line;
        size_t idx = std::string::npos;
        WorkEntry w{};
        while (std::getline(in, line)) {
            if (idx == std::string::npos && parse_work_line(line, w)) idx = lines.size();
            lines.push_back(line);
        }
        in.close();
        if (idx == std::string::npos) return;

        u128 K_lo = w.low == 0 ? (u128)1 : k_from_bit(w.exponent, w.low);
        u128 K_hi = k_from_bit(w.exponent, w.high);
        run_range(w.exponent, K_lo, K_hi, devn, username, hostname, docheckpoint);

        lines.erase(lines.begin() + (long)idx);
        std::ofstream out(path, std::ios::trunc);
        for (auto &l : lines) out << l << '\n';
    }
}

}  // namespace

int main(int argc, char **argv) {
    uint64_t P = 4112322971ULL;
    unsigned bitlo = 0, bithi = 68;
    const char *k1_str = "1";
    int devn = 0;
    bool docheckpoint = false;
    std::string workfile;
    std::string username = getenv("USER") ? getenv("USER") : "anonymous";
    std::string hostname = "localhost";
    {
	    char buf[256];
	    buf[0] = '\0';
	    if (::gethostname(buf, sizeof(buf) - 1) == 0) {
		    buf[sizeof(buf) - 1] = '\0';
		    hostname = buf;
	    }
    }

    for (int i = 1; i < argc; ++i) {
        auto arg = std::string(argv[i]);
        auto take = [&]() -> const char * { return argv[++i]; };
        if (arg == "-exponent" && i + 1 < argc) P = std::strtoull(take(), nullptr, 10);
        else if (arg == "-bitlo" && i + 1 < argc) bitlo = (unsigned)std::strtoul(take(), nullptr, 10);
        else if (arg == "-bithi" && i + 1 < argc) bithi = (unsigned)std::strtoul(take(), nullptr, 10);
        else if (arg == "-k1" && i + 1 < argc) k1_str = take();
        else if (arg == "-devn" && i + 1 < argc) devn = std::atoi(take());
        else if (arg == "-worktodo" && i + 1 < argc) workfile = take();
        else if (arg == "-username" && i + 1 < argc) username = take();
        else if (arg == "-host" && i + 1 < argc) hostname = take();
        else if (arg == "-checkpoint") docheckpoint = true;
        else if (arg == "-h" || arg == "--help") {
            std::printf("Usage: %s [-exponent P] [-bitlo B] [-bithi B] [-k1 K] "
                        "[-devn N] [-worktodo file] [-checkpoint] "
                        "[-username U] [-host H]\n", argv[0]);
            return 0;
        }
    }

    if (workfile.empty() && !is_prime_u64(P)) {
        std::fprintf(stderr, "error: exponent %llu is not prime\n",
                     (unsigned long long)P);
        return 1;
    }
    if (bithi >= 128) {
        std::fprintf(stderr, "error: bithi must be < 128\n");
        return 1;
    }

    if (!workfile.empty()) {
        run_worktodo(workfile, devn, username, hostname, docheckpoint);
    } else {
        u128 K_lo = bitlo == 0 ? str_to_u128(k1_str) : k_from_bit(P, bitlo);
        if (K_lo == 0) K_lo = 1;
        u128 K_hi = k_from_bit(P, bithi);
        run_range(P, K_lo, K_hi, devn, username, hostname, docheckpoint);
    }
    return 0;
}
