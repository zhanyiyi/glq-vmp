#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "upstream/zlib.h"

static uint64_t run_zlib_suite(uLong *out_crc, uLong *out_adler, uLong *out_clen, int *out_ok) {
    unsigned char src[2048];
    for (size_t i = 0; i < sizeof(src); ++i) {
        src[i] = (unsigned char)((i * 17U + (i / 13U) * 7U + (i & 31U)) & 0xFFU);
    }

    uLong c1 = crc32(0L, Z_NULL, 0);
    c1 = crc32(c1, src, (uInt)sizeof(src));

    uLong a1 = adler32(0L, Z_NULL, 0);
    a1 = adler32(a1, src, (uInt)sizeof(src));

    unsigned char comp[4096];
    uLongf clen = sizeof(comp);
    int rc1 = compress2(comp, &clen, src, (uLong)sizeof(src), 6);

    unsigned char decomp[2048];
    uLongf dlen = sizeof(decomp);
    int rc2 = uncompress(decomp, &dlen, comp, clen);

    int eq = (rc1 == Z_OK) && (rc2 == Z_OK) && (dlen == sizeof(src)) &&
             (memcmp(src, decomp, sizeof(src)) == 0);

    /* Also exercise raw deflate/inflate streaming API directly */
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    unsigned char scomp[4096], sdecomp[2048];
    int rc3 = deflateInit(&zs, 5);
    zs.next_in = src;
    zs.avail_in = (uInt)sizeof(src);
    zs.next_out = scomp;
    zs.avail_out = (uInt)sizeof(scomp);
    int rc4 = deflate(&zs, Z_FINISH);
    uLong sclen = zs.total_out;
    deflateEnd(&zs);

    z_stream zi;
    memset(&zi, 0, sizeof(zi));
    int rc5 = inflateInit(&zi);
    zi.next_in = scomp;
    zi.avail_in = (uInt)sclen;
    zi.next_out = sdecomp;
    zi.avail_out = (uInt)sizeof(sdecomp);
    int rc6 = inflate(&zi, Z_FINISH);
    uLong sdlen = zi.total_out;
    inflateEnd(&zi);

    int seq = (rc3 == Z_OK) && (rc4 == Z_STREAM_END) &&
              (rc5 == Z_OK) && (rc6 == Z_STREAM_END) &&
              (sdlen == sizeof(src)) && (memcmp(src, sdecomp, sizeof(src)) == 0);

    uLong c2 = crc32(0L, comp, (uInt)clen);
    if (out_crc) *out_crc = c1;
    if (out_adler) *out_adler = a1;
    if (out_clen) *out_clen = clen;
    if (out_ok) *out_ok = (eq && seq) ? 1 : 0;

    return ((uint64_t)c1 << 32) ^ (uint64_t)a1 ^ ((uint64_t)c2 << 16) ^ (uint64_t)clen ^ (uint64_t)sclen;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        unsigned long iters = strtoul(argv[2], NULL, 10);
        if (iters == 0) iters = 100;
#ifdef _WIN32
        LARGE_INTEGER freq, t0, t1;
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&t0);
#endif
        volatile uint64_t sink = 0;
        for (unsigned long i = 0; i < iters; ++i) {
            sink = (sink * 1315423911ULL) ^ run_zlib_suite(NULL, NULL, NULL, NULL);
        }
#ifdef _WIN32
        QueryPerformanceCounter(&t1);
        double us = (double)(t1.QuadPart - t0.QuadPart) * 1e6 / (double)freq.QuadPart;
        printf("BENCH iters=%lu total_us=%.2f avg_us=%.4f sink=%016llX\n",
               iters, us, us / (double)iters, (unsigned long long)sink);
#endif
        return 0;
    }

    uLong crc = 0, adler = 0, clen = 0;
    int ok = 0;
    uint64_t digest = run_zlib_suite(&crc, &adler, &clen, &ok);
    printf("zlib_version = %s\n", zlibVersion());
    printf("crc32        = 0x%08lX\n", crc);
    printf("adler32      = 0x%08lX\n", adler);
    printf("comp_len     = %lu\n", clen);
    printf("digest       = 0x%016llX\n", (unsigned long long)digest);
    printf("STATUS       = %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
