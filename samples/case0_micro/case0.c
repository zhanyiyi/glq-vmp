#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

#if defined(_MSC_VER)
#define NOINLINE __declspec(noinline)
#define EXPORT __declspec(dllexport)
#else
#define NOINLINE __attribute__((noinline))
#define EXPORT __declspec(dllexport)
#endif

typedef struct Case0State {
    uint64_t acc;
    uint32_t count;
    uint32_t flags;
    uint32_t hist[4];
} Case0State;

static inline uint64_t rotl64(uint64_t v, uint32_t r) {
    r &= 63U;
    return r ? ((v << r) | (v >> (64U - r))) : v;
}

EXPORT NOINLINE uint64_t fn_arith_mba(uint64_t a, uint64_t b, uint32_t k) {
    uint64_t mix = (a ^ b) + 2ULL * (a & b);
    uint64_t rot = rotl64(mix ^ 0x9E3779B97F4A7C15ULL, (k & 31U) + 7U);
    uint64_t prod = (rot * 0xBF58476D1CE4E5B9ULL) ^ (b >> ((k & 7U) + 1U));
    uint64_t div = (b | 1ULL) + ((uint64_t)(k & 15U) << 3);
    uint64_t q = prod / div;
    uint64_t rem = prod % div;
    return (q ^ (rem << 13)) + ((~a) & b) - (a | (~b));
}

EXPORT NOINLINE uint32_t fn_branch_loop(uint32_t seed, uint32_t rounds) {
    uint32_t crc = seed ^ 0xFFFFFFFFU;
    uint32_t left = seed ^ 0xA5A55A5AU;
    for (uint32_t i = 0; i < rounds; ++i) {
        if (crc & 1U) {
            crc = (crc >> 1) ^ 0xEDB88320U;
            left += (crc ^ (i * 0x45D9F3BU));
        } else {
            crc = (crc >> 1) ^ ((i + 3U) * 0x1000193U);
            left ^= (crc << 3) | (crc >> 29);
        }
        if ((left & 3U) == 2U) {
            crc ^= left >> 5;
        }
    }
    return crc ^ left ^ 0xFFFFFFFFU;
}

EXPORT NOINLINE uint32_t fn_switch(uint32_t op, uint32_t x, uint32_t y) {
    uint32_t r = 0;
    switch (op) {
        case 0: r = (x + y) ^ 0x13579BDFU; break;
        case 1: r = (x - y) * 0x27D4EB2DU; break;
        case 2: r = ((x << 5) | (x >> 27)) ^ (y + 0x9E3779B9U); break;
        case 3: r = (x & 0x0F0F0F0FU) * (y | 1U) + 0x7F4A7C15U; break;
        case 4: r = (x ^ (y >> 3)) - (y << 7); break;
        case 5: r = (x / ((y & 31U) + 1U)) + (x % ((y & 15U) + 3U)); break;
        case 6: r = (~x + y) ^ ((x & y) << 2); break;
        case 7: r = (x * 33U + y) ^ (x >> 11); break;
        default: r = x ^ y ^ 0xDEADBEEFU; break;
    }
    return r + (op * 0x01010101U);
}

EXPORT NOINLINE uint64_t fn_mem_struct(Case0State *st, const uint32_t *arr, size_t n) {
    if (!st || !arr) return 0;
    uint64_t local_acc = st->acc;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = arr[i];
        uint32_t slot = (uint32_t)(i & 3U);
        st->hist[slot] = (st->hist[slot] * 131U) ^ v;
        local_acc = (local_acc ^ ((uint64_t)v << ((i & 7U) * 4U))) + st->hist[slot];
        st->count += 1U;
        if (v & 0x8000U) {
            st->flags ^= (1U << slot);
        }
    }
    st->acc = local_acc;
    return st->acc ^ ((uint64_t)st->count << 32) ^ st->flags ^ st->hist[0] ^ st->hist[3];
}

EXPORT NOINLINE uint64_t fn_helper(uint64_t a, uint64_t b) {
    uint64_t t = (a ^ 0x517CC1B727220A95ULL) + (b * 0x2545F4914F6CDD1DULL);
    return t ^ (t >> 27) ^ (a & b);
}

EXPORT NOINLINE uint64_t fn_call_chain(uint64_t x, uint64_t y) {
    uint64_t h1 = fn_helper(x, y ^ 0x123456789ABCDEF0ULL);
    uint64_t h2 = fn_helper(h1 + x, (y << 3) | (x >> 61));
    return (h1 ^ h2) + ((h1 & h2) << 1);
}

static uint64_t run_all_once(uint64_t *out_arith, uint32_t *out_loop,
                             uint32_t *out_sw, uint64_t *out_mem, uint64_t *out_call) {
    uint64_t r_arith = fn_arith_mba(0x1122334455667788ULL, 0x0FEDCBA987654321ULL, 19U)
                     ^ fn_arith_mba(0xCAFEBABE00001337ULL, 0x00000000DEADBEEFULL, 5U);
    uint32_t r_loop = fn_branch_loop(0x12345678U, 32U) ^ fn_branch_loop(0xA5A5F00DU, 16U);
    uint32_t r_sw = 0;
    for (uint32_t op = 0; op <= 8U; ++op) {
        r_sw = (r_sw * 31U) ^ fn_switch(op, 0x10203040U + op * 0x1111U, 0x05060708U + op * 0x77U);
    }
    Case0State st = { 0x0123456789ABCDEFULL, 0U, 0x5U, { 11U, 22U, 33U, 44U } };
    static const uint32_t arr[8] = {
        0x1001U, 0x8002U, 0x3003U, 0x9004U, 0x5005U, 0xA006U, 0x7007U, 0xF008U
    };
    uint64_t r_mem = fn_mem_struct(&st, arr, 8U);
    uint64_t r_call = fn_call_chain(r_arith, r_mem);
    if (out_arith) *out_arith = r_arith;
    if (out_loop)  *out_loop  = r_loop;
    if (out_sw)    *out_sw    = r_sw;
    if (out_mem)   *out_mem   = r_mem;
    if (out_call)  *out_call  = r_call;
    return r_arith ^ ((uint64_t)r_loop << 32) ^ r_sw ^ r_mem ^ r_call;
}

int main(int argc, char **argv) {
    uint64_t r_arith = 0, r_mem = 0, r_call = 0;
    uint32_t r_loop = 0, r_sw = 0;
    uint64_t digest = run_all_once(&r_arith, &r_loop, &r_sw, &r_mem, &r_call);
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        unsigned long iters = strtoul(argv[2], NULL, 10);
        if (iters == 0) iters = 1000;
#ifdef _WIN32
        LARGE_INTEGER freq, t0, t1;
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&t0);
#endif
        volatile uint64_t sink = 0;
        for (unsigned long i = 0; i < iters; ++i) {
            sink = (sink * 1315423911ULL) ^ run_all_once(NULL, NULL, NULL, NULL, NULL);
        }
#ifdef _WIN32
        QueryPerformanceCounter(&t1);
        double us = (double)(t1.QuadPart - t0.QuadPart) * 1e6 / (double)freq.QuadPart;
        printf("BENCH iters=%lu total_us=%.2f avg_us=%.4f sink=%016llX\n",
               iters, us, us / (double)iters, (unsigned long long)sink);
#endif
        return 0;
    }
    printf("fn_arith_mba  = 0x%016llX\n", (unsigned long long)r_arith);
    printf("fn_branch_loop= 0x%08X\n", r_loop);
    printf("fn_switch     = 0x%08X\n", r_sw);
    printf("fn_mem_struct = 0x%016llX\n", (unsigned long long)r_mem);
    printf("fn_call_chain = 0x%016llX\n", (unsigned long long)r_call);
    printf("digest        = 0x%016llX\n", (unsigned long long)digest);
    const int ok = (r_arith == 0x8F70F4A8EC2F1E0DULL) &&
                   (r_loop  == 0x8DE0FCDAU) &&
                   (r_sw    == 0x9635A5D1U) &&
                   (r_mem   == 0x01234A1556D72D40ULL) &&
                   (r_call  == 0xDB2D8E763B50574CULL) &&
                   (digest  == 0xD89ECC11179DC1D0ULL);
    printf("STATUS        = %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
