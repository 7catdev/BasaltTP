// src/kernels/cpu/exl3_avx512.cpp - the EXL3 mul1 rows on AVX-512 (F + BW + VL + DQ + VNNI + VBMI).
// See exl3_cpu.hpp for the format and exl3_avx2.cpp / exl3_avx2_rows.inc for the exact integer arithmetic:
// - weights16: bytesum(state * mul1) is in [0, 1020], so _mm512_dpbusd_epi32(0, x, ones8) never saturates and is
//   bit-exact with vpmaddubsw + vpmaddwd.
// - _mm512_dpwssd_epi32: across 8 tiles each int32 lane accumulates 16 products (32 after fold512) of weights in
//   [0, 1020] against int16 activations in [-32767, 32767], so max |acc| <= 1,069,514,880 < INT32_MAX / 2;
//   vpdpwssd never saturates and is bit-exact with vpmaddwd + vpaddd.
// - For 2K in {2, 3, 4, 5} (1.0 .. 2.5 bpw), each tile is 32..80 bytes and fits in 1 ZMM (vpermb, 2K<=4) or
//   1 ZMM + 16 B (vpermt2b, 2K==5), eliminating group-0 wrap stitching and reloading each tile once per block
//   instead of 8x across groups.  Next-block T0 prefetch keeps DDR5 streaming ahead of the ALU decode loop.
// - For higher bitrates (2K >= 6), uses vpshufb with group-0 split out, hoisted bctl/bshr constants, and VNNI.
// Compiled for AVX-512 only and reached behind cpu_avx512_ok() (which guarantees F, BW, VL, VNNI, VBMI, BMI2).
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>
#include <immintrin.h>

namespace basalt::kernels::cpu::exl3_detail {
namespace {

#include "exl3_avx512_tables.hpp"

inline __m512i weights16(__m512i st, __m512i mul1, __m512i ones8) {
    const __m512i x = _mm512_mullo_epi32(st, mul1);
#if defined(__AVX512VNNI__)
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), x, ones8);
#else
    const __m512i s16 = _mm512_maddubs_epi16(x, ones8);
    return _mm512_madd_epi16(s16, _mm512_set1_epi16(1));
#endif
}

inline __m512i exl3_dpwssd512(__m512i acc, __m512i w, __m512i q) {
#if defined(__AVX512VNNI__)
    return _mm512_dpwssd_epi32(acc, w, q);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(w, q));
#endif
}

inline __m256i fold512(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

inline void reduce8(const __m256i (&acc)[8], __m256i& lo, __m256i& hi) {
    // Pair groups (0..3) in low 256-bit lane and (4..7) in high 256-bit lane: exact same adds as AVX2 in half the ops.
    const __m512i x0 = _mm512_inserti64x4(_mm512_castsi256_si512(acc[0]), acc[4], 1);
    const __m512i x1 = _mm512_inserti64x4(_mm512_castsi256_si512(acc[1]), acc[5], 1);
    const __m512i x2 = _mm512_inserti64x4(_mm512_castsi256_si512(acc[2]), acc[6], 1);
    const __m512i x3 = _mm512_inserti64x4(_mm512_castsi256_si512(acc[3]), acc[7], 1);
    const __m512i b01 = _mm512_add_epi32(_mm512_unpacklo_epi32(x0, x1), _mm512_unpackhi_epi32(x0, x1));
    const __m512i b23 = _mm512_add_epi32(_mm512_unpacklo_epi32(x2, x3), _mm512_unpackhi_epi32(x2, x3));
    const __m512i q = _mm512_add_epi32(_mm512_unpacklo_epi64(b01, b23), _mm512_unpackhi_epi64(b01, b23));
    const __m256i q0 = _mm512_castsi512_si256(q);
    const __m256i q1 = _mm512_extracti64x4_epi64(q, 1);
    lo = _mm256_permute2x128_si256(q0, q1, 0x20);
    hi = _mm256_permute2x128_si256(q0, q1, 0x31);
}

inline void fwht128_512(__m512 (&r)[8]) {
    for (int i = 0; i < 8; ++i) {
        __m512 v = r[i], b;
        b = _mm512_permute_ps(v, 0xB1);
        v = _mm512_mask_blend_ps(0xAAAAu, _mm512_add_ps(v, b), _mm512_sub_ps(b, v));
        b = _mm512_permute_ps(v, 0x4E);
        v = _mm512_mask_blend_ps(0xCCCCu, _mm512_add_ps(v, b), _mm512_sub_ps(b, v));
        b = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_mask_blend_ps(0xF0F0u, _mm512_add_ps(v, b), _mm512_sub_ps(b, v));
        b = _mm512_shuffle_f32x4(v, v, 0x4E);
        r[i] = _mm512_mask_blend_ps(0xFF00u, _mm512_add_ps(v, b), _mm512_sub_ps(b, v));
    }
    for (int len = 1; len < 8; len <<= 1)
        for (int i = 0; i < 8; i += len << 1)
            for (int j = i; j < i + len; ++j) {
                const __m512 a = r[j], c = r[j + len];
                r[j] = _mm512_add_ps(a, c);
                r[j + len] = _mm512_sub_ps(a, c);
            }
    const __m512 scale = _mm512_set1_ps(1.0f / std::sqrt((float) kExl3Had));
    for (int i = 0; i < 8; ++i) r[i] = _mm512_mul_ps(r[i], scale);
}

inline __m512 f16x16(const uint8_t* p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) p)); }

inline void prefetch_t0(const uint8_t* pf, size_t bytes) {
    // Non-temporal prefetch avoids evicting qpb/vt tables in L1/L2 on streaming cold-DRAM experts
    // (Zen 5 paired A/B: NTA beat T0 and no-SW-prefetch -> struct 195->198 t/s, conv 77->79, CPU pool 49.8 vs 48.1 GB/s).
    for (size_t o = 0; o < bytes; o += 64) _mm_prefetch((const char*) (pf + o), _MM_HINT_NTA);
}

#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
// Direct full-tile byte permutation tables for 2K in {2, 3, 4, 5} (tile size 32, 48, 64, 80 bytes).
// Wrapping negative stream bytes (tail-biting last word of the tile) directly into [bytes-4 .. bytes-1]
// removes group-0 window stitching completely.  Unused byte 3 of each dword is always masked off by & 0xffff.
struct VpermbTables512 {
    alignas(64) uint8_t bctl[8][2][64];
    alignas(64) uint32_t bshr[8][2][16];
};

inline VpermbTables512 make_vpermb_tables512(int k2) {
    VpermbTables512 vt{};
    const int bytes = 16 * k2;
    const auto step_end = [&](int s) { return (s + 1) * k2 / 2; };
    for (int g = 0; g < 8; ++g) {
        for (int c = 0; c < 2; ++c) {
            const int chunk = 2 * g + c;
            for (int h = 0; h < 2; ++h) {
                const int u = 2 * chunk + h;
                for (int m = 0; m < 8; ++m) {
                    const int e = step_end(8 * u + m), s0 = e - 16;
                    const int sb = s0 >= 0 ? s0 / 8 : -((-s0 + 7) / 8), off = s0 - 8 * sb;
                    for (int j = 0; j < 4; ++j) {
                        if (j < 3 && !(j == 0 && off == 0)) {
                            const int sj = sb + 2 - j;
                            const int fl = sj >= 0 ? sj / 4 : -((-sj + 3) / 4);
                            int tb_idx = 4 * fl + 3 - (sj - 4 * fl);
                            if (sj < 0) tb_idx += bytes;
                            vt.bctl[g][c][32 * h + 4 * m + j] = (uint8_t) tb_idx;
                        } else {
                            vt.bctl[g][c][32 * h + 4 * m + j] = 0;
                        }
                    }
                    vt.bshr[g][c][8 * h + m] = (uint32_t) (8 - off);
                }
            }
        }
    }
    return vt;
}

inline const VpermbTables512& vpermb_tables512(int k2) {
    static const VpermbTables512 t2 = make_vpermb_tables512(2);
    static const VpermbTables512 t3 = make_vpermb_tables512(3);
    static const VpermbTables512 t4 = make_vpermb_tables512(4);
    static const VpermbTables512 t5 = make_vpermb_tables512(5);
    switch (k2) {
        case 2: return t2;
        case 3: return t3;
        case 4: return t4;
        default: return t5;
    }
}

template<int K2>
inline __m512i load_tile_zmm(const uint8_t* tp) {
    if constexpr (K2 == 2) {
        return _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) tp));
    } else if constexpr (K2 == 3) {
        const __m256i lo = _mm256_loadu_si256((const __m256i*) tp);
        const __m128i hi = _mm_loadu_si128((const __m128i*) (tp + 32));
        return _mm512_inserti64x4(_mm512_castsi256_si512(lo), _mm256_castsi128_si256(hi), 1);
    } else {
        return _mm512_loadu_si512((const __m512i*) tp);
    }
}

template<int K2, int NT>
void rows_vb_nt_512(const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const VpermbTables512& vt = vpermb_tables512(K2);
    const int kt_n = n_in / 16;
    const int n_blk = kt_n / 8;
    constexpr size_t tile = (size_t) 16 * K2;
    constexpr size_t blk_bytes = 8 * tile;
    const size_t band_bytes = (size_t) kt_n * tile;
    const __m512i mul1 = _mm512_set1_epi32((int) kExl3Mul1);
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i mask16 = _mm512_set1_epi32(0xffff);
    const __m256 kinv = _mm256_set1_ps(kExl3KInv);
    const int band0 = r0 / 16, band1 = r1 / 16;
    for (int band = band0; band < band1; ++band) {
        const uint8_t* wb = w + (size_t) band * band_bytes;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = wb + (size_t) b * blk_bytes;
            const uint8_t* pf = (b + 1 < n_blk) ? (bp + blk_bytes) : ((band + 1 < band1) ? (wb + band_bytes) : nullptr);
            if (pf) prefetch_t0(pf, blk_bytes);
            const int16_t* qpb[NT];
            for (int t = 0; t < NT; ++t) qpb[t] = a[t]->qp[8 * b];
            __m512i tv[8], th[8];
            for (int i = 0; i < 8; ++i) {
                tv[i] = load_tile_zmm<K2>(bp + (size_t) i * tile);
                if constexpr (K2 == 5) th[i] = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*) (bp + (size_t) i * tile + 64)));
            }
            auto ext = [&](int i, __m512i ctl, __m512i shr) -> __m512i {
                const __m512i p = (K2 <= 4) ? _mm512_permutexvar_epi8(ctl, tv[i])
                                            : _mm512_permutex2var_epi8(tv[i], ctl, th[i]);
                return _mm512_and_si512(_mm512_srlv_epi32(p, shr), mask16);
            };
            __m256i blk[NT][8];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int g = 0; g < 8; ++g) {
                const __m512i c0 = _mm512_load_si512((const __m512i*) vt.bctl[g][0]);
                const __m512i s0 = _mm512_load_si512((const __m512i*) vt.bshr[g][0]);
                const __m512i c1 = _mm512_load_si512((const __m512i*) vt.bctl[g][1]);
                const __m512i s1 = _mm512_load_si512((const __m512i*) vt.bshr[g][1]);
                if constexpr (NT == 1) {
                    __m512i acc0 = _mm512_setzero_si512(), acc1 = _mm512_setzero_si512();
                    for (int i = 0; i < 8; i += 2) {
                        const __m512i w0 = _mm512_packs_epi32(weights16(ext(i, c0, s0), mul1, ones8),
                                                              weights16(ext(i, c1, s1), mul1, ones8));
                        const __m512i w1 = _mm512_packs_epi32(weights16(ext(i + 1, c0, s0), mul1, ones8),
                                                              weights16(ext(i + 1, c1, s1), mul1, ones8));
                        acc0 = _mm512_dpwssd_epi32(acc0, w0, _mm512_load_si512((const __m512i*) (qpb[0] + 32 * i)));
                        acc1 = _mm512_dpwssd_epi32(acc1, w1, _mm512_load_si512((const __m512i*) (qpb[0] + 32 * (i + 1))));
                    }
                    blk[0][g] = fold512(_mm512_add_epi32(acc0, acc1));
                } else {
                    __m512i acc[NT];
                    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
                    for (int i = 0; i < 8; ++i) {
                        const __m512i w01 = _mm512_packs_epi32(weights16(ext(i, c0, s0), mul1, ones8),
                                                               weights16(ext(i, c1, s1), mul1, ones8));
                        for (int t = 0; t < NT; ++t)
                            acc[t] = _mm512_dpwssd_epi32(acc[t], w01, _mm512_load_si512((const __m512i*) (qpb[t] + 32 * i)));
                    }
                    for (int t = 0; t < NT; ++t) blk[t][g] = fold512(acc[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                __m256i sr0, sr1;
                reduce8(blk[t], sr0, sr1);
                const __m256 d = _mm256_set1_ps(a[t]->d[b]);
                const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a[t]->qs[b] * 510u));
                facc[t][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(sr0, c510)), d, facc[t][0]);
                facc[t][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(sr1, c510)), d, facc[t][1]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 off = _mm256_set1_ps(a[t]->off);
            _mm256_storeu_ps(out[t] + 16 * band, _mm256_fmadd_ps(facc[t][0], kinv, off));
            _mm256_storeu_ps(out[t] + 16 * band + 8, _mm256_fmadd_ps(facc[t][1], kinv, off));
        }
    }
}

template<int K2>
void rows_vb_512(const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_vb_nt_512<K2, 1>(w, n_in, a, out, r0, r1); break;
        case 2: rows_vb_nt_512<K2, 2>(w, n_in, a, out, r0, r1); break;
        case 3: rows_vb_nt_512<K2, 3>(w, n_in, a, out, r0, r1); break;
        case 4: rows_vb_nt_512<K2, 4>(w, n_in, a, out, r0, r1); break;
        case 5: rows_vb_nt_512<K2, 5>(w, n_in, a, out, r0, r1); break;
        case 6: rows_vb_nt_512<K2, 6>(w, n_in, a, out, r0, r1); break;
        case 7: rows_vb_nt_512<K2, 7>(w, n_in, a, out, r0, r1); break;
        default: rows_vb_nt_512<K2, 8>(w, n_in, a, out, r0, r1); break;
    }
}
#endif  // __AVX512VNNI__ && __AVX512VBMI__

// General path for 2K >= 6 (or builds without VBMI/VNNI): group-0 split out, hoisted bctl/bshr, VNNI, prefetch.
template<int SH, bool FirstGroup>
inline void states32_512_hoisted(const uint8_t* tp, size_t tile, const Chunk512& lo, const Chunk512& hi,
                                 __m512i c0, __m512i s0, __m512i c1, __m512i s1, __m512i mask16,
                                 __m512i& st0, __m512i& st1) {
    __m512i v0, v1;
    if constexpr (FirstGroup) {
        const __m128i last = _mm_loadu_si128((const __m128i*) (tp + tile - 16));
        const __m128i first128 = _mm_alignr_epi8(_mm_loadu_si128((const __m128i*) tp), last, 12);
        const __m512i first512 = _mm512_broadcast_i32x4(first128);
        if constexpr (SH == 4) {
            v0 = v1 = first512;
        } else if constexpr (SH == 2) {
            v0 = first512;
            v1 = hi.boff[0] < 0 ? first512 : bcast16_512(tp + hi.boff[0]);
        } else {
            v0 = window_pair(tp, first128, true, lo);
            v1 = window_pair(tp, first128, true, hi);
        }
    } else {
        (void) tile;
        if constexpr (SH == 4) {
            v0 = v1 = bcast16_512(tp + lo.boff[0]);
        } else if constexpr (SH == 2) {
            v0 = bcast16_512(tp + lo.boff[0]);
            v1 = bcast16_512(tp + hi.boff[0]);
        } else {
            v0 = window_pair(tp, _mm_setzero_si128(), false, lo);
            v1 = window_pair(tp, _mm_setzero_si128(), false, hi);
        }
    }
    st0 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_shuffle_epi8(v0, c0), s0), mask16);
    st1 = _mm512_and_si512(_mm512_srlv_epi32(_mm512_shuffle_epi8(v1, c1), s1), mask16);
}

template<int NT, int SH>
void rows_nt_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, float* const* out, int r0, int r1) {
    const Tables512& tb = tables512(k2);
    const int kt_n = n_in / 16;
    const int n_blk = kt_n / 8;
    const size_t tile = (size_t) 16 * k2;
    const size_t blk_bytes = 8 * tile;
    const size_t band_bytes = (size_t) kt_n * tile;
    const __m512i mul1 = _mm512_set1_epi32((int) kExl3Mul1);
    const __m512i ones8 = _mm512_set1_epi8(1);
    const __m512i mask16 = _mm512_set1_epi32(0xffff);
    const __m256 kinv = _mm256_set1_ps(kExl3KInv);
    const int band0 = r0 / 16, band1 = r1 / 16;
    for (int band = band0; band < band1; ++band) {
        const uint8_t* wb = w + (size_t) band * band_bytes;
        __m256 facc[NT][2];
        for (int t = 0; t < NT; ++t) facc[t][0] = facc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = wb + (size_t) b * blk_bytes;
            const uint8_t* pf = (b + 1 < n_blk) ? (bp + blk_bytes) : ((band + 1 < band1) ? (wb + band_bytes) : nullptr);
            if (pf) prefetch_t0(pf, blk_bytes);
            const int16_t* qpb[NT];
            for (int t = 0; t < NT; ++t) qpb[t] = a[t]->qp[8 * b];
            __m256i blk[NT][8];
            {
                const Chunk512& lo = tb.c[0];
                const Chunk512& hi = tb.c[1];
                const __m512i c0 = _mm512_load_si512((const __m512i*) lo.bctl);
                const __m512i s0 = _mm512_load_si512((const __m512i*) lo.bshr);
                const __m512i c1 = _mm512_load_si512((const __m512i*) hi.bctl);
                const __m512i s1 = _mm512_load_si512((const __m512i*) hi.bshr);
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile) {
                    __m512i st0, st1;
                    states32_512_hoisted<SH, true>(tp, tile, lo, hi, c0, s0, c1, s1, mask16, st0, st1);
                    const __m512i w01 = _mm512_packs_epi32(weights16(st0, mul1, ones8), weights16(st1, mul1, ones8));
                    for (int t = 0; t < NT; ++t)
                        acc[t] = exl3_dpwssd512(acc[t], w01, _mm512_load_si512((const __m512i*) (qpb[t] + 32 * i)));
                }
                for (int t = 0; t < NT; ++t) blk[t][0] = fold512(acc[t]);
            }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
            for (int g = 1; g < 8; ++g) {
                const Chunk512& lo = tb.c[2 * g];
                const Chunk512& hi = tb.c[2 * g + 1];
                const __m512i c0 = _mm512_load_si512((const __m512i*) lo.bctl);
                const __m512i s0 = _mm512_load_si512((const __m512i*) lo.bshr);
                const __m512i c1 = _mm512_load_si512((const __m512i*) hi.bctl);
                const __m512i s1 = _mm512_load_si512((const __m512i*) hi.bshr);
                __m512i acc[NT];
                for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
                const uint8_t* tp = bp;
                for (int i = 0; i < 8; ++i, tp += tile) {
                    __m512i st0, st1;
                    states32_512_hoisted<SH, false>(tp, tile, lo, hi, c0, s0, c1, s1, mask16, st0, st1);
                    const __m512i w01 = _mm512_packs_epi32(weights16(st0, mul1, ones8), weights16(st1, mul1, ones8));
                    for (int t = 0; t < NT; ++t)
                        acc[t] = exl3_dpwssd512(acc[t], w01, _mm512_load_si512((const __m512i*) (qpb[t] + 32 * i)));
                }
                for (int t = 0; t < NT; ++t) blk[t][g] = fold512(acc[t]);
            }
            for (int t = 0; t < NT; ++t) {
                __m256i sr0, sr1;
                reduce8(blk[t], sr0, sr1);
                const __m256 d = _mm256_set1_ps(a[t]->d[b]);
                const __m256i c510 = _mm256_set1_epi32((int) ((uint32_t) a[t]->qs[b] * 510u));
                facc[t][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(sr0, c510)), d, facc[t][0]);
                facc[t][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(sr1, c510)), d, facc[t][1]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256 off = _mm256_set1_ps(a[t]->off);
            _mm256_storeu_ps(out[t] + 16 * band, _mm256_fmadd_ps(facc[t][0], kinv, off));
            _mm256_storeu_ps(out[t] + 16 * band + 8, _mm256_fmadd_ps(facc[t][1], kinv, off));
        }
    }
}

template<int SH>
void rows_sh_512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
    switch (nt) {
        case 1: rows_nt_512<1, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 2: rows_nt_512<2, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 3: rows_nt_512<3, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 4: rows_nt_512<4, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 5: rows_nt_512<5, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 6: rows_nt_512<6, SH>(k2, w, n_in, a, out, r0, r1); break;
        case 7: rows_nt_512<7, SH>(k2, w, n_in, a, out, r0, r1); break;
        default: rows_nt_512<8, SH>(k2, w, n_in, a, out, r0, r1); break;
    }
}

}  // namespace

void prep_avx512_blocks(const float* x, const uint8_t* suh_f16, int b0, int b1, Exl3Act& a) {
    alignas(64) static const uint16_t kSlotIdx[32] = {
        kExl3Slot[0],  kExl3Slot[1],  kExl3Slot[2],  kExl3Slot[3],  kExl3Slot[4],  kExl3Slot[5],  kExl3Slot[6],  kExl3Slot[7],
        kExl3Slot[8],  kExl3Slot[9],  kExl3Slot[10], kExl3Slot[11], kExl3Slot[12], kExl3Slot[13], kExl3Slot[14], kExl3Slot[15],
        kExl3Slot[16], kExl3Slot[17], kExl3Slot[18], kExl3Slot[19], kExl3Slot[20], kExl3Slot[21], kExl3Slot[22], kExl3Slot[23],
        kExl3Slot[24], kExl3Slot[25], kExl3Slot[26], kExl3Slot[27], kExl3Slot[28], kExl3Slot[29], kExl3Slot[30], kExl3Slot[31],
    };
    const __m512i slot_ix = _mm512_load_si512((const __m512i*) kSlotIdx);
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    for (int b = b0; b < b1; ++b) {
        __m512 r[8];
        for (int i = 0; i < 8; ++i)
            r[i] = _mm512_mul_ps(_mm512_loadu_ps(x + b * kExl3Had + 16 * i), f16x16(suh_f16 + 2 * (b * kExl3Had + 16 * i)));
        fwht128_512(r);
        __m512 m = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(r[0]), abs_mask));
        for (int i = 1; i < 8; ++i)
            m = _mm512_max_ps(m, _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(r[i]), abs_mask)));
        const float amax = _mm512_reduce_max_ps(m);
        const bool live = amax >= kExl3MinAmax;
        const __m512 inv = _mm512_set1_ps(live ? 32767.0f / amax : 0.0f);
        a.d[b] = live ? amax / 32767.0f : 0.0f;
        __m512i qs = _mm512_setzero_si512();
        for (int kt = 0; kt < 8; ++kt) {
            const __m512i q32 = _mm512_cvtps_epi32(_mm512_mul_ps(r[kt], inv));
            qs = _mm512_add_epi32(qs, q32);
            const __m256i q16 = _mm512_cvtepi32_epi16(q32);
            _mm512_store_si512((__m512i*) a.qp[8 * b + kt],
                               _mm512_permutexvar_epi16(slot_ix, _mm512_castsi256_si512(q16)));
            _mm256_storeu_si256((__m256i*) (a.qi + 16 * (8 * b + kt)), q16);
        }
        a.qs[b] = _mm512_reduce_add_epi32(qs);
    }
}

void prep_avx512(const float* x, const uint8_t* suh_f16, int n, Exl3Act& a) {
    prep_avx512_blocks(x, suh_f16, 0, n / kExl3Had, a);
    exl3_prep_finish_off(n, a);
}

void finish_avx512(float* v, const uint8_t* svh_f16, int r0, int r1) {
    for (int b = r0; b < r1; b += kExl3Had) {
        __m512 r[8];
        for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + b + 16 * i);
        fwht128_512(r);
        for (int i = 0; i < 8; ++i)
            _mm512_storeu_ps(v + b + 16 * i, _mm512_mul_ps(r[i], f16x16(svh_f16 + 2 * (b + 16 * i))));
    }
}

void rows_avx512(int k2, const uint8_t* w, int n_in, const Exl3Act* const* a, int nt, float* const* out, int r0, int r1) {
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__)
    if (k2 == 2) { rows_vb_512<2>(w, n_in, a, nt, out, r0, r1); return; }
    if (k2 == 3) { rows_vb_512<3>(w, n_in, a, nt, out, r0, r1); return; }
    if (k2 == 4) { rows_vb_512<4>(w, n_in, a, nt, out, r0, r1); return; }
    if (k2 == 5) { rows_vb_512<5>(w, n_in, a, nt, out, r0, r1); return; }
#endif
    const int sh = tables512(k2).share;
    if (sh == 4) rows_sh_512<4>(k2, w, n_in, a, nt, out, r0, r1);
    else if (sh == 2) rows_sh_512<2>(k2, w, n_in, a, nt, out, r0, r1);
    else rows_sh_512<1>(k2, w, n_in, a, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu::exl3_detail
