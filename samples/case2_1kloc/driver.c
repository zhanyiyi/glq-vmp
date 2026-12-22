#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "upstream/src/mjson.h"

static uint64_t fnv1a64(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t run_mjson_suite(char out_str[64], char out_b64[64],
                                char out_merged[256], char out_pretty[256],
                                double *out_num, int *out_bool, int *out_glob) {
    static const char doc[] =
        "{\"user\":{\"name\":\"alice\",\"id\":42,\"score\":98.5,\"active\":true},"
        "\"tags\":[\"vmp\",\"glq\",\"ir\"],"
        "\"payload\":\"SGVsbG8gVk1Q\"}";
    static const char patch[] =
        "{\"user\":{\"id\":99,\"role\":\"researcher\"},\"active\":false}";
    int dlen = (int)strlen(doc);

    char name[64] = {0};
    mjson_get_string(doc, dlen, "$.user.name", name, sizeof(name));

    double score = 0.0;
    mjson_get_number(doc, dlen, "$.user.score", &score);

    int active = -1;
    mjson_get_bool(doc, dlen, "$.user.active", &active);

    char b64[64] = {0};
    int b64len = mjson_get_base64(doc, dlen, "$.payload", b64, sizeof(b64) - 1);
    if (b64len >= 0 && b64len < (int)sizeof(b64)) b64[b64len] = '\0';

    int koff = 0, klen = 0, voff = 0, vlen = 0, vtype = 0, off = 0, key_count = 0;
    while ((off = mjson_next(doc, dlen, off, &koff, &klen, &voff, &vlen, &vtype)) != 0) {
        key_count++;
    }

    char merged[256] = {0};
    struct mjson_fixedbuf fb1 = { merged, (int)sizeof(merged) - 1, 0 };
    mjson_merge(doc, dlen, patch, (int)strlen(patch), mjson_print_fixed_buf, &fb1);
    merged[fb1.len] = '\0';

    char pretty[256] = {0};
    struct mjson_fixedbuf fb2 = { pretty, (int)sizeof(pretty) - 1, 0 };
    mjson_pretty("{\"a\":1,\"b\":[2,3]}", 17, "  ", mjson_print_fixed_buf, &fb2);
    pretty[fb2.len] = '\0';

    int g1 = mjson_globmatch("vmp*research*", 13, "vmp_glq_research_312", 20);
    int g2 = mjson_globmatch("foo*bar", 7, "foo_baz", 7);
    int glob = (g1 << 1) | g2;

    if (out_str) strcpy(out_str, name);
    if (out_b64) strcpy(out_b64, b64);
    if (out_merged) strcpy(out_merged, merged);
    if (out_pretty) strcpy(out_pretty, pretty);
    if (out_num) *out_num = score;
    if (out_bool) *out_bool = active;
    if (out_glob) *out_glob = glob;

    uint64_t h = fnv1a64(name, strlen(name));
    h ^= fnv1a64(b64, strlen(b64)) * 31ULL;
    h ^= fnv1a64(merged, strlen(merged)) * 131ULL;
    h ^= fnv1a64(pretty, strlen(pretty)) * 257ULL;
    h ^= ((uint64_t)(int)(score * 10.0) << 16) ^ ((uint64_t)active << 8) ^ (uint64_t)key_count ^ ((uint64_t)glob << 4);
    return h;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        unsigned long iters = strtoul(argv[2], NULL, 10);
        if (iters == 0) iters = 500;
#ifdef _WIN32
        LARGE_INTEGER freq, t0, t1;
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&t0);
#endif
        volatile uint64_t sink = 0;
        for (unsigned long i = 0; i < iters; ++i) {
            sink = (sink * 1315423911ULL) ^ run_mjson_suite(NULL, NULL, NULL, NULL, NULL, NULL, NULL);
        }
#ifdef _WIN32
        QueryPerformanceCounter(&t1);
        double us = (double)(t1.QuadPart - t0.QuadPart) * 1e6 / (double)freq.QuadPart;
        printf("BENCH iters=%lu total_us=%.2f avg_us=%.4f sink=%016llX\n",
               iters, us, us / (double)iters, (unsigned long long)sink);
#endif
        return 0;
    }

    char name[64], b64[64], merged[256], pretty[256];
    double score = 0.0;
    int active = 0, glob = 0;
    uint64_t digest = run_mjson_suite(name, b64, merged, pretty, &score, &active, &glob);
    printf("name    = %s\n", name);
    printf("score   = %.1f\n", score);
    printf("active  = %d\n", active);
    printf("b64     = %s\n", b64);
    printf("glob    = %d\n", glob);
    printf("merged  = %s\n", merged);
    printf("digest  = 0x%016llX\n", (unsigned long long)digest);

    int ok = strcmp(name, "alice") == 0 &&
             score == 98.5 &&
             active == 1 &&
             strcmp(b64, "Hello VMP") == 0 &&
             glob == 2 &&
             strstr(merged, "\"id\":99") != NULL &&
             strstr(merged, "\"role\":\"researcher\"") != NULL;
    printf("STATUS  = %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
