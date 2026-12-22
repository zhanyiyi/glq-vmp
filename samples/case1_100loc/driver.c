#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
__declspec(dllimport) int __stdcall QueryPerformanceFrequency(long long *lpFrequency);
__declspec(dllimport) int __stdcall QueryPerformanceCounter(long long *lpPerformanceCount);
#endif
#include "upstream/sha256.h"

static void to_hex(const BYTE h[32], char out[65]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out[i * 2]     = hex[h[i] >> 4];
        out[i * 2 + 1] = hex[h[i] & 0xF];
    }
    out[64] = '\0';
}

static uint64_t hash_vectors_once(char hex1[65], char hex2[65], char hex3[65]) {
    static const char *v1 = "abc";
    static const char *v2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    BYTE h1[32], h2[32], h3[32];
    SHA256_CTX ctx;

    sha256_init(&ctx);
    sha256_update(&ctx, (const BYTE *)v1, strlen(v1));
    sha256_final(&ctx, h1);

    sha256_init(&ctx);
    sha256_update(&ctx, (const BYTE *)v2, strlen(v2));
    sha256_final(&ctx, h2);

    BYTE block[128];
    for (int i = 0; i < 128; ++i) block[i] = (BYTE)((i * 37 + 13) & 0xFF);
    sha256_init(&ctx);
    sha256_update(&ctx, block, sizeof(block));
    sha256_update(&ctx, h1, 32);
    sha256_update(&ctx, h2, 32);
    sha256_final(&ctx, h3);

    if (hex1) to_hex(h1, hex1);
    if (hex2) to_hex(h2, hex2);
    if (hex3) to_hex(h3, hex3);

    uint64_t acc = 0;
    for (int i = 0; i < 32; ++i) {
        acc = (acc * 131ULL) ^ h1[i] ^ ((uint64_t)h2[i] << 8) ^ ((uint64_t)h3[i] << 16);
    }
    return acc;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        unsigned long iters = strtoul(argv[2], NULL, 10);
        if (iters == 0) iters = 500;
#ifdef _WIN32
        long long freq = 1, t0 = 0, t1 = 0;
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&t0);
#endif
        volatile uint64_t sink = 0;
        for (unsigned long i = 0; i < iters; ++i) {
            sink = (sink * 1315423911ULL) ^ hash_vectors_once(NULL, NULL, NULL);
        }
#ifdef _WIN32
        QueryPerformanceCounter(&t1);
        double us = (double)(t1 - t0) * 1e6 / (double)freq;
        printf("BENCH iters=%lu total_us=%.2f avg_us=%.4f sink=%016llX\n",
               iters, us, us / (double)iters, (unsigned long long)sink);
#endif
        return 0;
    }

    char hex1[65], hex2[65], hex3[65];
    uint64_t acc = hash_vectors_once(hex1, hex2, hex3);
    printf("sha256(\"abc\")   = %s\n", hex1);
    printf("sha256(nist448) = %s\n", hex2);
    printf("sha256(chained) = %s\n", hex3);
    printf("digest          = 0x%016llX\n", (unsigned long long)acc);

    const int ok =
        strcmp(hex1, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0 &&
        strcmp(hex2, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0;
    printf("STATUS          = %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
