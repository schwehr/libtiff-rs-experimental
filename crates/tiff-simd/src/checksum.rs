// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Adler-32 (RFC 1950), slicing-by-8 / `pclmulqdq` IEEE CRC-32, and ECMA-182 CRC-64 checksum kernels.

use crate::SimdLevel;

const CRC32_TABLES: [[u32; 256]; 8] = {
    let mut tables = [[0u32; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = tables[0][(prev & 0xFF) as usize] ^ (prev >> 8);
            j += 1;
        }
        t += 1;
    }
    tables
};

const CRC64_TABLES: [[u64; 256]; 8] = {
    let mut tables = [[0u64; 256]; 8];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u64;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xC96C_5795_D787_0F42;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        tables[0][i] = crc;
        i += 1;
    }
    let mut t = 1usize;
    while t < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = tables[0][(prev & 0xFF) as usize] ^ (prev >> 8);
            j += 1;
        }
        t += 1;
    }
    tables
};

fn crc32_ieee_scalar(init: u32, data: &[u8]) -> u32 {
    let mut crc = !init;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = CRC32_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC32_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC32_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC32_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = CRC32_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Fold IEEE CRC-32 64 bytes at a time using `sse4.1` + `pclmulqdq`.
///
/// # Safety
/// The caller must ensure `data.len() >= 64` and that the CPU supports `sse4.1` and `pclmulqdq`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,pclmulqdq")]
unsafe fn pclmul_crc32_ieee(init: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{
        __m128i, _mm_clmulepi64_si128, _mm_cvtsi32_si128, _mm_loadu_si128, _mm_set_epi64x,
        _mm_storeu_si128, _mm_xor_si128,
    };

    let k512 = _mm_set_epi64x(0x0000_0001_C6E4_1596i64, 0x0000_0001_5444_2BD4i64);
    let base = data.as_ptr().cast::<__m128i>();
    // SAFETY: Caller guarantees `data.len() >= 64`, so loads at byte offsets 0..64 are in bounds.
    let (mut x0, mut x1, mut x2, mut x3) = unsafe {
        (
            _mm_loadu_si128(base),
            _mm_loadu_si128(base.add(1)),
            _mm_loadu_si128(base.add(2)),
            _mm_loadu_si128(base.add(3)),
        )
    };
    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128((!init) as i32));

    let mut pos = 64usize;
    while pos + 64 <= data.len() {
        let p = base.wrapping_add(pos / 16);
        // SAFETY: Loop guard `pos + 64 <= data.len()` ensures 64 bytes at `data[pos..pos+64]` are in bounds.
        let (n0, n1, n2, n3) = unsafe {
            (
                _mm_loadu_si128(p),
                _mm_loadu_si128(p.add(1)),
                _mm_loadu_si128(p.add(2)),
                _mm_loadu_si128(p.add(3)),
            )
        };
        x0 = _mm_xor_si128(
            n0,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x0, k512),
                _mm_clmulepi64_si128::<0x11>(x0, k512),
            ),
        );
        x1 = _mm_xor_si128(
            n1,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x1, k512),
                _mm_clmulepi64_si128::<0x11>(x1, k512),
            ),
        );
        x2 = _mm_xor_si128(
            n2,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x2, k512),
                _mm_clmulepi64_si128::<0x11>(x2, k512),
            ),
        );
        x3 = _mm_xor_si128(
            n3,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x3, k512),
                _mm_clmulepi64_si128::<0x11>(x3, k512),
            ),
        );
        pos += 64;
    }

    let mut buf64 = [0u8; 64];
    let out = buf64.as_mut_ptr().cast::<__m128i>();
    // SAFETY: `buf64` is a 64-byte stack array, so storing 4 sequential `__m128i` lanes is in bounds.
    unsafe {
        _mm_storeu_si128(out, x0);
        _mm_storeu_si128(out.add(1), x1);
        _mm_storeu_si128(out.add(2), x2);
        _mm_storeu_si128(out.add(3), x3);
    }
    let mid = crc32_ieee_scalar(u32::MAX, &buf64);
    crc32_ieee_scalar(mid, &data[pos..])
}

/// Compute standard IEEE CRC-32 starting from `init` (`0` for fresh stream).
#[must_use]
#[inline]
pub fn crc32_ieee(init: u32, data: &[u8]) -> u32 {
    crc32_ieee_with_level(init, data, SimdLevel::detect())
}

/// Compute standard IEEE CRC-32 using an explicit [`SimdLevel`].
#[must_use]
pub fn crc32_ieee_with_level(init: u32, data: &[u8], level: SimdLevel) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && data.len() >= 64
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("pclmulqdq")
    {
        // SAFETY: `sse4.1` and `pclmulqdq` are verified above and `data.len() >= 64`.
        return unsafe { pclmul_crc32_ieee(init, data) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    crc32_ieee_scalar(init, data)
}

fn crc64_ecma182_scalar(init: u64, data: &[u8]) -> u64 {
    let mut crc = !init;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64 ^ (crc & 0xFFFF_FFFF);
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]) as u64 ^ (crc >> 32);
        crc = CRC64_TABLES[7][(lo & 0xFF) as usize]
            ^ CRC64_TABLES[6][((lo >> 8) & 0xFF) as usize]
            ^ CRC64_TABLES[5][((lo >> 16) & 0xFF) as usize]
            ^ CRC64_TABLES[4][((lo >> 24) & 0xFF) as usize]
            ^ CRC64_TABLES[3][(hi & 0xFF) as usize]
            ^ CRC64_TABLES[2][((hi >> 8) & 0xFF) as usize]
            ^ CRC64_TABLES[1][((hi >> 16) & 0xFF) as usize]
            ^ CRC64_TABLES[0][((hi >> 24) & 0xFF) as usize];
    }
    for &b in chunks.remainder() {
        crc = CRC64_TABLES[0][((crc ^ u64::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Fold ECMA-182 CRC-64 64 bytes at a time using `sse4.1` + `pclmulqdq`.
///
/// # Safety
/// The caller must ensure `data.len() >= 64` and that the CPU supports `sse4.1` and `pclmulqdq`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,pclmulqdq")]
unsafe fn pclmul_crc64_ecma182(init: u64, data: &[u8]) -> u64 {
    use core::arch::x86_64::{
        __m128i, _mm_clmulepi64_si128, _mm_cvtsi64_si128, _mm_loadu_si128, _mm_set_epi64x,
        _mm_storeu_si128, _mm_xor_si128,
    };

    let k512 = _mm_set_epi64x(
        0x081F_6054_A784_2DF4u64 as i64,
        0x6AE3_EFBB_9DD4_41F3u64 as i64,
    );
    let k128 = _mm_set_epi64x(
        0xDABE_95AF_C787_5F40u64 as i64,
        0xE05D_D497_CA39_3AE4u64 as i64,
    );
    let base = data.as_ptr().cast::<__m128i>();
    // SAFETY: Caller guarantees `data.len() >= 64`, so loads at byte offsets 0..64 are in bounds.
    let (mut x0, mut x1, mut x2, mut x3) = unsafe {
        (
            _mm_loadu_si128(base),
            _mm_loadu_si128(base.add(1)),
            _mm_loadu_si128(base.add(2)),
            _mm_loadu_si128(base.add(3)),
        )
    };
    x0 = _mm_xor_si128(x0, _mm_cvtsi64_si128((!init) as i64));

    let mut pos = 64usize;
    while pos + 64 <= data.len() {
        let p = base.wrapping_add(pos / 16);
        // SAFETY: Loop guard `pos + 64 <= data.len()` ensures 64 bytes at `data[pos..pos+64]` are in bounds.
        let (n0, n1, n2, n3) = unsafe {
            (
                _mm_loadu_si128(p),
                _mm_loadu_si128(p.add(1)),
                _mm_loadu_si128(p.add(2)),
                _mm_loadu_si128(p.add(3)),
            )
        };
        x0 = _mm_xor_si128(
            n0,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x0, k512),
                _mm_clmulepi64_si128::<0x11>(x0, k512),
            ),
        );
        x1 = _mm_xor_si128(
            n1,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x1, k512),
                _mm_clmulepi64_si128::<0x11>(x1, k512),
            ),
        );
        x2 = _mm_xor_si128(
            n2,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x2, k512),
                _mm_clmulepi64_si128::<0x11>(x2, k512),
            ),
        );
        x3 = _mm_xor_si128(
            n3,
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x3, k512),
                _mm_clmulepi64_si128::<0x11>(x3, k512),
            ),
        );
        pos += 64;
    }

    x1 = _mm_xor_si128(
        x1,
        _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(x0, k128),
            _mm_clmulepi64_si128::<0x11>(x0, k128),
        ),
    );
    x2 = _mm_xor_si128(
        x2,
        _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(x1, k128),
            _mm_clmulepi64_si128::<0x11>(x1, k128),
        ),
    );
    x3 = _mm_xor_si128(
        x3,
        _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(x2, k128),
            _mm_clmulepi64_si128::<0x11>(x2, k128),
        ),
    );

    let mut buf16 = [0u8; 16];
    // SAFETY: `buf16` is a 16-byte stack array, so storing `x3` is in bounds.
    unsafe {
        _mm_storeu_si128(buf16.as_mut_ptr().cast::<__m128i>(), x3);
    }
    let mid = crc64_ecma182_scalar(u64::MAX, &buf16);
    crc64_ecma182_scalar(mid, &data[pos..])
}

/// Compute ECMA-182 CRC-64 starting from `init` (`0` for fresh stream).
#[must_use]
#[inline]
pub fn crc64_ecma182(init: u64, data: &[u8]) -> u64 {
    crc64_ecma182_with_level(init, data, SimdLevel::detect())
}

/// Compute ECMA-182 CRC-64 using an explicit [`SimdLevel`].
#[must_use]
pub fn crc64_ecma182_with_level(init: u64, data: &[u8], level: SimdLevel) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
        && data.len() >= 64
        && std::is_x86_feature_detected!("sse4.1")
        && std::is_x86_feature_detected!("pclmulqdq")
    {
        // SAFETY: `sse4.1` and `pclmulqdq` are verified above and `data.len() >= 64`.
        return unsafe { pclmul_crc64_ecma182(init, data) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = level;
    crc64_ecma182_scalar(init, data)
}

/// Compute RFC 1950 Adler-32 starting from `init` (`1` for fresh stream).
#[must_use]
#[inline]
pub fn adler32(init: u32, data: &[u8]) -> u32 {
    adler32_with_level(init, data, SimdLevel::detect())
}

/// Compute RFC 1950 Adler-32 using an explicit [`SimdLevel`].
#[must_use]
pub fn adler32_with_level(init: u32, data: &[u8], level: SimdLevel) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut s1 = init & 0xFFFF;
    let mut s2 = (init >> 16) & 0xFFFF;

    #[cfg(target_arch = "x86_64")]
    {
        if level == SimdLevel::Avx2 && data.len() >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` CPU feature is verified above and `data` is a valid shared byte slice.
            return unsafe { avx2_adler32(s1, s2, data) };
        }
        if matches!(level, SimdLevel::Sse41 | SimdLevel::Avx2)
            && data.len() >= 16
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: `sse4.1` and `ssse3` CPU features are verified above and `data` is a valid shared byte slice.
            return unsafe { sse41_adler32(s1, s2, data) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    if level == SimdLevel::Neon
        && data.len() >= 16
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: `neon` CPU feature is verified above and `data` is a valid shared byte slice.
        return unsafe { neon_adler32(s1, s2, data) };
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = level;

    // NMAX = 5552 is largest chunk before `u32` overflow in `s2`.
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}

/// Compute Adler-32 over `data` using `x86_64` AVX2 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `avx2` target feature.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_adler32(mut s1: u32, mut s2: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_sad_epu8, _mm256_set1_epi16, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_slli_epi32, _mm256_storeu_si256,
    };

    const MOD_ADLER: u32 = 65521;
    let ones16 = _mm256_set1_epi16(1);
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
        9, 8, 7, 6, 5, 4, 3, 2, 1,
    );
    let zero = _mm256_setzero_si256();

    // 5504 = 43 * 128 <= NMAX (5552): keeps intermediate u32 sums strictly below u32::MAX.
    for block in data.chunks(5504) {
        let mut chunks128 = block.chunks_exact(128);
        let mut s2_0 = _mm256_setzero_si256();
        let mut s2_1 = _mm256_setzero_si256();
        let mut s2_s1 = _mm256_setzero_si256();
        let mut sum0 = _mm256_setzero_si256();
        let mut sum1 = _mm256_setzero_si256();
        let mut sum2 = _mm256_setzero_si256();
        let mut s1_pre = _mm256_setzero_si256();
        let mut block_bytes = 0u32;

        for c in &mut chunks128 {
            let ptr = c.as_ptr();
            // SAFETY: `chunks_exact(128)` guarantees `c.len() == 128`; four unaligned 32-byte loads at 0, 32, 64, 96 are in bounds.
            let (v0, v1, v2, v3) = unsafe {
                (
                    _mm256_loadu_si256(ptr.cast::<__m256i>()),
                    _mm256_loadu_si256(ptr.add(32).cast::<__m256i>()),
                    _mm256_loadu_si256(ptr.add(64).cast::<__m256i>()),
                    _mm256_loadu_si256(ptr.add(96).cast::<__m256i>()),
                )
            };

            let p0 = _mm256_sad_epu8(v0, zero);
            let p1 = _mm256_sad_epu8(v1, zero);
            let p2 = _mm256_sad_epu8(v2, zero);
            let p3 = _mm256_sad_epu8(v3, zero);

            // Defer all bit shifts outside the hot loop: four 32-byte chunks contribute
            // `128 * s1_pre + 32 * (3 * p0 + 2 * p1 + p2)`.
            s2_s1 = _mm256_add_epi32(s2_s1, s1_pre);
            sum0 = _mm256_add_epi32(sum0, p0);
            sum1 = _mm256_add_epi32(sum1, p1);
            sum2 = _mm256_add_epi32(sum2, p2);
            let p01 = _mm256_add_epi32(p0, p1);
            let p23 = _mm256_add_epi32(p2, p3);
            s1_pre = _mm256_add_epi32(s1_pre, _mm256_add_epi32(p01, p23));

            // Max element of `maddubs(v, weights)` is `255 * (32 + 31) = 16065`; summing pairs (`<= 32130`) fits signed `i16`.
            let m0 = _mm256_maddubs_epi16(v0, weights);
            let m1 = _mm256_maddubs_epi16(v1, weights);
            let m2 = _mm256_maddubs_epi16(v2, weights);
            let m3 = _mm256_maddubs_epi16(v3, weights);
            s2_0 = _mm256_add_epi32(s2_0, _mm256_madd_epi16(_mm256_add_epi16(m0, m1), ones16));
            s2_1 = _mm256_add_epi32(s2_1, _mm256_madd_epi16(_mm256_add_epi16(m2, m3), ones16));
            block_bytes += 128;
        }

        let s_extra = _mm256_add_epi32(
            _mm256_slli_epi32::<7>(s2_s1),
            _mm256_slli_epi32::<5>(_mm256_add_epi32(
                _mm256_add_epi32(_mm256_slli_epi32::<1>(sum0), sum0),
                _mm256_add_epi32(_mm256_slli_epi32::<1>(sum1), sum2),
            )),
        );
        let mut s2_vec = _mm256_add_epi32(_mm256_add_epi32(s2_0, s2_1), s_extra);

        let mut chunks32 = chunks128.remainder().chunks_exact(32);
        for c in &mut chunks32 {
            // SAFETY: `chunks_exact(32)` guarantees `c.len() == 32`; unaligned 32-byte load is in bounds.
            let v = unsafe { _mm256_loadu_si256(c.as_ptr().cast::<__m256i>()) };
            s2_vec = _mm256_add_epi32(s2_vec, _mm256_slli_epi32::<5>(s1_pre));
            let madd16 = _mm256_maddubs_epi16(v, weights);
            s2_vec = _mm256_add_epi32(s2_vec, _mm256_madd_epi16(madd16, ones16));
            s1_pre = _mm256_add_epi32(s1_pre, _mm256_sad_epu8(v, zero));
            block_bytes += 32;
        }

        let mut s1_arr = [0u32; 8];
        let mut s2_arr = [0u32; 8];
        // SAFETY: `s1_arr` and `s2_arr` are disjoint `[u32; 8]` (32-byte) stack buffers; unaligned 32-byte stores are in bounds.
        unsafe {
            _mm256_storeu_si256(s1_arr.as_mut_ptr().cast::<__m256i>(), s1_pre);
            _mm256_storeu_si256(s2_arr.as_mut_ptr().cast::<__m256i>(), s2_vec);
        }
        let sum_s1: u32 = s1_arr.iter().sum();
        let sum_s2: u32 = s2_arr.iter().sum();

        s2 = s2
            .wrapping_add(s1.wrapping_mul(block_bytes))
            .wrapping_add(sum_s2);
        s1 = s1.wrapping_add(sum_s1);

        for &b in chunks32.remainder() {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }

    (s2 << 16) | s1
}

/// Compute Adler-32 over `data` using `x86_64` SSE4.1/SSSE3 intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `sse4.1` and `ssse3` target features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1,ssse3")]
unsafe fn sse41_adler32(mut s1: u32, mut s2: u32, data: &[u8]) -> u32 {
    use core::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_loadu_si128, _mm_madd_epi16, _mm_maddubs_epi16, _mm_sad_epu8,
        _mm_set1_epi16, _mm_setr_epi8, _mm_setzero_si128, _mm_slli_epi32, _mm_storeu_si128,
    };

    const MOD_ADLER: u32 = 65521;
    let ones16 = _mm_set1_epi16(1);
    let weights = _mm_setr_epi8(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    let zero = _mm_setzero_si128();

    for block in data.chunks(5536) {
        let mut chunks = block.chunks_exact(16);
        let mut s2_vec = _mm_setzero_si128();
        let mut s1_pre = _mm_setzero_si128();
        let mut block_bytes = 0u32;

        for c in &mut chunks {
            // SAFETY: `chunks_exact(16)` guarantees `c.len() == 16`; unaligned 16-byte load is in bounds.
            let v = unsafe { _mm_loadu_si128(c.as_ptr().cast::<__m128i>()) };
            s2_vec = _mm_add_epi32(s2_vec, _mm_slli_epi32(s1_pre, 4));
            let madd16 = _mm_maddubs_epi16(v, weights);
            s2_vec = _mm_add_epi32(s2_vec, _mm_madd_epi16(madd16, ones16));
            s1_pre = _mm_add_epi32(s1_pre, _mm_sad_epu8(v, zero));
            block_bytes += 16;
        }

        let mut s1_arr = [0u32; 4];
        let mut s2_arr = [0u32; 4];
        // SAFETY: `s1_arr` and `s2_arr` are disjoint `[u32; 4]` (16-byte) stack buffers; unaligned 16-byte stores are in bounds.
        unsafe {
            _mm_storeu_si128(s1_arr.as_mut_ptr().cast::<__m128i>(), s1_pre);
            _mm_storeu_si128(s2_arr.as_mut_ptr().cast::<__m128i>(), s2_vec);
        }
        s2 = s2
            .wrapping_add(s1.wrapping_mul(block_bytes))
            .wrapping_add(s2_arr.iter().sum());
        s1 = s1.wrapping_add(s1_arr.iter().sum());

        for &b in chunks.remainder() {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }

    (s2 << 16) | s1
}

/// Compute Adler-32 over `data` using AArch64 NEON intrinsics.
///
/// # Safety
/// The caller must ensure the CPU supports the `neon` target feature.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_adler32(mut s1: u32, mut s2: u32, data: &[u8]) -> u32 {
    use core::arch::aarch64::{
        vaddlvq_u16, vaddq_u32, vaddvq_u32, vdupq_n_u32, vget_high_u8, vget_low_u8, vld1q_u8,
        vmlal_u8, vpaddlq_u8, vpaddlq_u16, vshlq_n_u32,
    };

    const MOD_ADLER: u32 = 65521;
    const W_LO: [u8; 8] = [16, 15, 14, 13, 12, 11, 10, 9];
    const W_HI: [u8; 8] = [8, 7, 6, 5, 4, 3, 2, 1];
    // SAFETY: `W_LO` is an 8-byte constant array; `vld1_u8` reads 8 bytes in bounds.
    let w_lo = unsafe { core::arch::aarch64::vld1_u8(W_LO.as_ptr()) };
    // SAFETY: `W_HI` is an 8-byte constant array; `vld1_u8` reads 8 bytes in bounds.
    let w_hi = unsafe { core::arch::aarch64::vld1_u8(W_HI.as_ptr()) };

    for block in data.chunks(5536) {
        let mut chunks = block.chunks_exact(16);
        let mut s1_pre = vdupq_n_u32(0);
        let mut s2_acc = 0u32;
        let mut block_bytes = 0u32;

        for c in &mut chunks {
            // SAFETY: `chunks_exact(16)` guarantees `c.len() == 16`; `vld1q_u8` reads 16 unaligned bytes in bounds.
            let v = unsafe { vld1q_u8(c.as_ptr()) };
            s2_acc = s2_acc.wrapping_add(vaddvq_u32(vshlq_n_u32::<4>(s1_pre)));
            let p16 = vpaddlq_u8(v);
            s1_pre = vaddq_u32(s1_pre, vpaddlq_u16(p16));
            let w0 = vmlal_u8(
                vmlal_u8(core::arch::aarch64::vdupq_n_u16(0), vget_low_u8(v), w_lo),
                vget_high_u8(v),
                w_hi,
            );
            s2_acc = s2_acc.wrapping_add(u32::from(vaddlvq_u16(w0)));
            block_bytes += 16;
        }
        let sum_s1 = vaddvq_u32(s1_pre);
        s2 = s2
            .wrapping_add(s1.wrapping_mul(block_bytes))
            .wrapping_add(s2_acc);
        s1 = s1.wrapping_add(sum_s1);
        for &b in chunks.remainder() {
            s1 += u32::from(b);
            s2 += s1;
        }
        s1 %= MOD_ADLER;
        s2 %= MOD_ADLER;
    }
    (s2 << 16) | s1
}
