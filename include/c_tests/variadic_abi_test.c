/* Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct point_tag {
    int32_t value;
    uint32_t pad;
};

extern double libtiff_rs_varargs_probe_2(uint32_t int_count, uint32_t f64_count, ...);
extern int64_t libtiff_rs_varargs_probe_mixed(uint32_t int_count, uint32_t ptr_count, ...);
extern int libtiff_rs_vsnprintf_probe(char *buf, size_t cap, const char *fmt, ...);

static int test_varargs_spill_boundaries(void) {
    /* 0 varargs */
    if (fabs(libtiff_rs_varargs_probe_2(0, 0)) > 1e-12) {
        return 1;
    }

    /* 20 mixed ints (1..20 -> sum 210) + 12 doubles (0.5..11.5 -> sum 72) */
    double big_sum = libtiff_rs_varargs_probe_2(
        20, 12,
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5
    );
    if (fabs(big_sum - 282.0) > 1e-9) {
        fprintf(stderr, "Unexpected 32-vararg sum: %.6f\n", big_sum);
        return 1;
    }

    /* Promoted uint16_t + zero-fp call (exercises AL == 0 fast path) */
    uint16_t short_a = 1234;
    uint16_t short_b = 5678;
    double int_only = libtiff_rs_varargs_probe_2(2, 0, short_a, short_b);
    if (fabs(int_only - 6912.0) > 1e-9) {
        fprintf(stderr, "Unexpected int-only sum: %.6f\n", int_only);
        return 1;
    }

    /* Promoted float -> double crossing XMM register & stack threshold */
    float f1 = 1.25f;
    float f2 = 2.75f;
    if (fabs(libtiff_rs_varargs_probe_2(0, 2, f1, f2) - 4.0) > 1e-9) {
        return 1;
    }

    /* Pointer & struct-pointer arguments across register + overflow boundary */
    struct point_tag pt1 = {100, 0};
    struct point_tag pt2 = {-25, 0};
    int32_t scalar = 7;
    int64_t mixed = libtiff_rs_varargs_probe_mixed(
        5, 4,
        1, 2, 3, 4, 5,
        &pt1.value, (const int32_t *)NULL, &pt2.value, &scalar
    );
    if (mixed != 97) {
        fprintf(stderr, "Unexpected mixed ptr sum: %lld\n", (long long)mixed);
        return 1;
    }
    return 0;
}

static int test_c_printf_formatting(void) {
    char buf[256];
    int n = libtiff_rs_vsnprintf_probe(
        buf, sizeof(buf),
        "tag=%u hex=%#x str=%s null=%s fp=%.2f big=%lld ch=%c pct=%%",
        256u, 0x2au, "tiff", (const char *)NULL, 3.25f, -9000000000000LL, 'Z'
    );
    const char *expected = "tag=256 hex=0x2a str=tiff null=(null) fp=3.25 big=-9000000000000 ch=Z pct=%";
    if (n != (int)strlen(expected) || strcmp(buf, expected) != 0) {
        fprintf(stderr, "Mismatch printf: got `%s` (n=%d)\n", buf, n);
        return 1;
    }

    /* C99 %.Ns on non-NUL-terminated 4-byte buffer & raw non-ASCII bytes */
    const char unterminated[4] = {'T', 'I', 'F', 'F'};
    char raw_buf[64];
    int n_raw = libtiff_rs_vsnprintf_probe(
        raw_buf, sizeof(raw_buf),
        "caf\xc3\xa9=%.4s,%.*f,%#g,%g,%#.0o",
        unterminated, -3, 7.25, 123456.0, 999999.5, 0u
    );
    const char *exp_raw = "caf\xc3\xa9=TIFF,7.250000,123456.,1e+06,0";
    if (n_raw != (int)strlen(exp_raw) || memcmp(raw_buf, exp_raw, (size_t)n_raw + 1) != 0) {
        fprintf(stderr, "C99 edge mismatch: got `%s` (n=%d)\n", raw_buf, n_raw);
        return 1;
    }

    /* Truncation boundaries: cap = 5, cap = 1, huge padded width */
    char small5[5];
    int n5 = libtiff_rs_vsnprintf_probe(small5, sizeof(small5), "abcdefghi");
    if (n5 != 9 || strcmp(small5, "abcd") != 0) {
        return 1;
    }
    char small1[1];
    int n1 = libtiff_rs_vsnprintf_probe(small1, sizeof(small1), "xyz");
    if (n1 != 3 || small1[0] != '\0') {
        return 1;
    }
    char pad16[16];
    int n_big = libtiff_rs_vsnprintf_probe(pad16, sizeof(pad16), "%*d", 50000000, 1);
    if (n_big != 50000000 || strcmp(pad16, "               ") != 0) {
        return 1;
    }

    /* Verify %n writeback rejection returns -1 safely */
    int wrote = 999;
    int err = libtiff_rs_vsnprintf_probe(buf, sizeof(buf), "%n", &wrote);
    if (err != -1 || wrote != 999) {
        return 1;
    }

    /* NULL / 0 cap & NULL fmt */
    if (libtiff_rs_vsnprintf_probe(NULL, 0, "tag=%d", 42) != 6) {
        return 1;
    }
    if (libtiff_rs_vsnprintf_probe(buf, sizeof(buf), NULL) != -1) {
        return 1;
    }
    return 0;
}

int main(void) {
    if (test_varargs_spill_boundaries() != 0) {
        return 1;
    }
    if (test_c_printf_formatting() != 0) {
        return 1;
    }
    printf("C11 variadic ABI & printf tests passed.\n");
    return 0;
}
