#include "dseg/effects_simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__AVX512F__) || !defined(__AVX512VL__) || !defined(__AVX512VNNI__)
#error effects_simd_avx512_vnni.cpp requires AVX2 + FMA + AVX512F + AVX512VL + AVX512VNNI
#endif

namespace dseg::detail {
    const EffectsOps& get_avx512_ops() noexcept;

    namespace {
        constexpr float kInvSix = 1.0F / 6.0F;

        inline __m512 apply_act_avx512(__m512 v, FusedActivation act) noexcept {
            if (act == FusedActivation::Relu)
                return _mm512_max_ps(v, _mm512_setzero_ps());
            if (act == FusedActivation::HardSwish) {
                const __m512 hs =
                    _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(v, _mm512_set1_ps(kInvSix), _mm512_set1_ps(0.5F)),
                                                _mm512_setzero_ps()),
                                  _mm512_set1_ps(1.0F));
                return _mm512_mul_ps(v, hs);
            }
            return v;
        }

        // L1-tiled 8x32 INT8 GEMM over a packed spatial tile [n_blk32, cin4, 2, 16, 4].
        // Outer loop over output channels (8 at a time) keeps both weights (<= 5.3 KB) and
        // packed activations (<= 22 KB) L1D-resident while streaming only 8 output rows.
        void gemm_tile_32_avx512_vnni(const uint8_t* x_tile,
                                      const int8_t* weights_packed,
                                      const float* weight_scales,
                                      const int32_t* weight_col_sums,
                                      const float* bias,
                                      float* output,
                                      size_t cin4,
                                      size_t cin_pad,
                                      int cout,
                                      size_t s_count,
                                      size_t s0,
                                      size_t n_blk32,
                                      float x_min,
                                      float x_scale,
                                      FusedActivation act) {
            const int oc_blk_end = cout & ~7;
            const size_t blk32_stride = cin4 * 128u;

            for (int oc = 0; oc < oc_blk_end; oc += 8) {
                const int8_t* w_blk = weights_packed + static_cast<size_t>(oc) * cin_pad;
                __m512 vscale[8];
                __m512 vbias[8];
                float* out_ptrs[8];
                for (int j = 0; j < 8; ++j) {
                    const float ws = weight_scales[oc + j];
                    vscale[j] = _mm512_set1_ps(x_scale * ws);
                    vbias[j] = _mm512_set1_ps((bias ? bias[oc + j] : 0.0F) +
                                              x_min * ws * static_cast<float>(weight_col_sums[oc + j]));
                    out_ptrs[j] = output + static_cast<size_t>(oc + j) * s_count + s0;
                }

                for (size_t b = 0; b < n_blk32; ++b) {
                    const uint8_t* x_blk = x_tile + b * blk32_stride;
                    __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512();
                    __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512();
                    __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512();
                    __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512();
                    __m512i a40 = _mm512_setzero_si512(), a41 = _mm512_setzero_si512();
                    __m512i a50 = _mm512_setzero_si512(), a51 = _mm512_setzero_si512();
                    __m512i a60 = _mm512_setzero_si512(), a61 = _mm512_setzero_si512();
                    __m512i a70 = _mm512_setzero_si512(), a71 = _mm512_setzero_si512();
                    const int8_t* w_ptr = w_blk;
                    for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                        const __m512i vx0 = _mm512_loadu_si512(x_blk + ic4 * 128u + 0u);
                        const __m512i vx1 = _mm512_loadu_si512(x_blk + ic4 * 128u + 64u);
                        int32_t w;
                        std::memcpy(&w, w_ptr + 0, 4);
                        __m512i vw = _mm512_set1_epi32(w);
                        a00 = _mm512_dpbusd_epi32(a00, vx0, vw);
                        a01 = _mm512_dpbusd_epi32(a01, vx1, vw);
                        std::memcpy(&w, w_ptr + 4, 4);
                        vw = _mm512_set1_epi32(w);
                        a10 = _mm512_dpbusd_epi32(a10, vx0, vw);
                        a11 = _mm512_dpbusd_epi32(a11, vx1, vw);
                        std::memcpy(&w, w_ptr + 8, 4);
                        vw = _mm512_set1_epi32(w);
                        a20 = _mm512_dpbusd_epi32(a20, vx0, vw);
                        a21 = _mm512_dpbusd_epi32(a21, vx1, vw);
                        std::memcpy(&w, w_ptr + 12, 4);
                        vw = _mm512_set1_epi32(w);
                        a30 = _mm512_dpbusd_epi32(a30, vx0, vw);
                        a31 = _mm512_dpbusd_epi32(a31, vx1, vw);
                        std::memcpy(&w, w_ptr + 16, 4);
                        vw = _mm512_set1_epi32(w);
                        a40 = _mm512_dpbusd_epi32(a40, vx0, vw);
                        a41 = _mm512_dpbusd_epi32(a41, vx1, vw);
                        std::memcpy(&w, w_ptr + 20, 4);
                        vw = _mm512_set1_epi32(w);
                        a50 = _mm512_dpbusd_epi32(a50, vx0, vw);
                        a51 = _mm512_dpbusd_epi32(a51, vx1, vw);
                        std::memcpy(&w, w_ptr + 24, 4);
                        vw = _mm512_set1_epi32(w);
                        a60 = _mm512_dpbusd_epi32(a60, vx0, vw);
                        a61 = _mm512_dpbusd_epi32(a61, vx1, vw);
                        std::memcpy(&w, w_ptr + 28, 4);
                        vw = _mm512_set1_epi32(w);
                        a70 = _mm512_dpbusd_epi32(a70, vx0, vw);
                        a71 = _mm512_dpbusd_epi32(a71, vx1, vw);
                        w_ptr += 32;
                    }
                    const size_t off = b * 32u;
                    auto store_pair = [&](int j, __m512i lo, __m512i hi) noexcept {
                        _mm512_storeu_ps(out_ptrs[j] + off + 0u,
                                         apply_act_avx512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(lo), vscale[j], vbias[j]), act));
                        _mm512_storeu_ps(out_ptrs[j] + off + 16u,
                                         apply_act_avx512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(hi), vscale[j], vbias[j]), act));
                    };
                    store_pair(0, a00, a01);
                    store_pair(1, a10, a11);
                    store_pair(2, a20, a21);
                    store_pair(3, a30, a31);
                    store_pair(4, a40, a41);
                    store_pair(5, a50, a51);
                    store_pair(6, a60, a61);
                    store_pair(7, a70, a71);
                }
            }

            for (int oc = oc_blk_end; oc < cout; ++oc) {
                const int8_t* w_row = weights_packed + static_cast<size_t>(oc) * cin_pad;
                const float ws = weight_scales[oc];
                const __m512 vscale = _mm512_set1_ps(x_scale * ws);
                const __m512 vbias =
                    _mm512_set1_ps((bias ? bias[oc] : 0.0F) + x_min * ws * static_cast<float>(weight_col_sums[oc]));
                float* out_ptr = output + static_cast<size_t>(oc) * s_count + s0;

                for (size_t b = 0; b < n_blk32; ++b) {
                    const uint8_t* x_blk = x_tile + b * blk32_stride;
                    const int8_t* w_ptr = w_row;
                    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                    __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
                    size_t ic4 = 0;
                    for (; ic4 + 2u <= cin4; ic4 += 2u) {
                        int32_t w0, w1;
                        std::memcpy(&w0, w_ptr + 0, 4);
                        std::memcpy(&w1, w_ptr + 4, 4);
                        const __m512i vw0 = _mm512_set1_epi32(w0);
                        const __m512i vw1 = _mm512_set1_epi32(w1);
                        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(x_blk + (ic4 + 0u) * 128u + 0u), vw0);
                        a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(x_blk + (ic4 + 0u) * 128u + 64u), vw0);
                        b0 = _mm512_dpbusd_epi32(b0, _mm512_loadu_si512(x_blk + (ic4 + 1u) * 128u + 0u), vw1);
                        b1 = _mm512_dpbusd_epi32(b1, _mm512_loadu_si512(x_blk + (ic4 + 1u) * 128u + 64u), vw1);
                        w_ptr += 8;
                    }
                    a0 = _mm512_add_epi32(a0, b0);
                    a1 = _mm512_add_epi32(a1, b1);
                    for (; ic4 < cin4; ++ic4) {
                        int32_t w0;
                        std::memcpy(&w0, w_ptr, 4);
                        const __m512i vw = _mm512_set1_epi32(w0);
                        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(x_blk + ic4 * 128u + 0u), vw);
                        a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(x_blk + ic4 * 128u + 64u), vw);
                        w_ptr += 4;
                    }
                    const size_t off = b * 32u;
                    _mm512_storeu_ps(out_ptr + off + 0u,
                                     apply_act_avx512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), vscale, vbias), act));
                    _mm512_storeu_ps(out_ptr + off + 16u,
                                     apply_act_avx512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), vscale, vbias), act));
                }
            }
        }

        void gemm_tail_16_avx512_vnni(const uint8_t* x_blk,
                                      const int8_t* weights_packed,
                                      const float* weight_scales,
                                      const int32_t* weight_col_sums,
                                      const float* bias,
                                      float* output,
                                      size_t cin4,
                                      size_t cin_pad,
                                      int cout,
                                      size_t s_count,
                                      size_t s_abs,
                                      __mmask16 store_mask,
                                      float x_min,
                                      float x_scale,
                                      FusedActivation act) {
            const int oc_blk_end = cout & ~7;
            auto store_16 = [&](int oc, __m512i a0) noexcept {
                const float ws = weight_scales[oc];
                const __m512 vscale = _mm512_set1_ps(x_scale * ws);
                const __m512 vbias =
                    _mm512_set1_ps((bias ? bias[oc] : 0.0F) + x_min * ws * static_cast<float>(weight_col_sums[oc]));
                const __m512 val = apply_act_avx512(_mm512_fmadd_ps(_mm512_cvtepi32_ps(a0), vscale, vbias), act);
                float* dst = output + static_cast<size_t>(oc) * s_count + s_abs;
                if (store_mask == 0xFFFFu)
                    _mm512_storeu_ps(dst, val);
                else
                    _mm512_mask_storeu_ps(dst, store_mask, val);
            };

            for (int oc = 0; oc < oc_blk_end; oc += 8) {
                __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
                __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
                __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
                const int8_t* w_ptr = weights_packed + static_cast<size_t>(oc) * cin_pad;
                for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                    const __m512i vx = _mm512_loadu_si512(x_blk + ic4 * 64u);
                    int32_t w;
                    std::memcpy(&w, w_ptr + 0, 4);
                    a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_set1_epi32(w));
                    std::memcpy(&w, w_ptr + 4, 4);
                    a1 = _mm512_dpbusd_epi32(a1, vx, _mm512_set1_epi32(w));
                    std::memcpy(&w, w_ptr + 8, 4);
                    a2 = _mm512_dpbusd_epi32(a2, vx, _mm512_set1_epi32(w));
                    std::memcpy(&w, w_ptr + 12, 4);
                    a3 = _mm512_dpbusd_epi32(a3, vx, _mm512_set1_epi32(w));
                    std::memcpy(&w, w_ptr + 16, 4);
                    a4 = _mm512_dpbusd_epi32(a4, vx, _mm512_set1_epi32(w));
                    std::memcpy(&w, w_ptr + 20, 4);
                    a5 = _mm512_dpbusd_epi32(a5, vx, _mm512_set1_epi32(w));
                    std::memcpy(&w, w_ptr + 24, 4);
                    a6 = _mm512_dpbusd_epi32(a6, vx, _mm512_set1_epi32(w));
                    std::memcpy(&w, w_ptr + 28, 4);
                    a7 = _mm512_dpbusd_epi32(a7, vx, _mm512_set1_epi32(w));
                    w_ptr += 32;
                }
                store_16(oc + 0, a0);
                store_16(oc + 1, a1);
                store_16(oc + 2, a2);
                store_16(oc + 3, a3);
                store_16(oc + 4, a4);
                store_16(oc + 5, a5);
                store_16(oc + 6, a6);
                store_16(oc + 7, a7);
            }
            for (int oc = oc_blk_end; oc < cout; ++oc) {
                const int8_t* w_ptr = weights_packed + static_cast<size_t>(oc) * cin_pad;
                __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
                __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
                size_t ic4 = 0;
                for (; ic4 + 4u <= cin4; ic4 += 4u) {
                    int32_t w[4];
                    std::memcpy(w, w_ptr, 16);
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(x_blk + (ic4 + 0u) * 64u), _mm512_set1_epi32(w[0]));
                    a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(x_blk + (ic4 + 1u) * 64u), _mm512_set1_epi32(w[1]));
                    a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(x_blk + (ic4 + 2u) * 64u), _mm512_set1_epi32(w[2]));
                    a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(x_blk + (ic4 + 3u) * 64u), _mm512_set1_epi32(w[3]));
                    w_ptr += 16;
                }
                a0 = _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
                for (; ic4 < cin4; ++ic4) {
                    int32_t w0;
                    std::memcpy(&w0, w_ptr, 4);
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(x_blk + ic4 * 64u), _mm512_set1_epi32(w0));
                    w_ptr += 4;
                }
                store_16(oc, a0);
            }
        }

        // L1-tiled INT8 pointwise convolution using AVX-512-VNNI (EVEX vpdpbusd).
        void conv1x1_q8_nchw_avx512_vnni(const float* input,
                                         const int8_t* weights_packed,
                                         const float* weight_scales,
                                         const int32_t* weight_col_sums,
                                         const float* bias,
                                         uint8_t* q_scratch,
                                         float* output,
                                         int cin,
                                         int cout,
                                         int spatial,
                                         FusedActivation act) {
            if (cin <= 0 || cout <= 0 || spatial <= 0)
                return;
            const size_t s_count = static_cast<size_t>(spatial);
            const size_t total_in = static_cast<size_t>(cin) * s_count;

            // 4-accumulator AVX-512F min/max scan over input tensor.
            float x_min = input[0];
            float x_max = input[0];
            size_t idx = 0;
            if (total_in >= 64) {
                __m512 mn0 = _mm512_loadu_ps(input + 0);
                __m512 mx0 = mn0;
                __m512 mn1 = _mm512_loadu_ps(input + 16);
                __m512 mx1 = mn1;
                __m512 mn2 = _mm512_loadu_ps(input + 32);
                __m512 mx2 = mn2;
                __m512 mn3 = _mm512_loadu_ps(input + 48);
                __m512 mx3 = mn3;
                idx = 64;
                for (; idx + 64 <= total_in; idx += 64) {
                    const __m512 v0 = _mm512_loadu_ps(input + idx + 0);
                    const __m512 v1 = _mm512_loadu_ps(input + idx + 16);
                    const __m512 v2 = _mm512_loadu_ps(input + idx + 32);
                    const __m512 v3 = _mm512_loadu_ps(input + idx + 48);
                    mn0 = _mm512_min_ps(mn0, v0);
                    mx0 = _mm512_max_ps(mx0, v0);
                    mn1 = _mm512_min_ps(mn1, v1);
                    mx1 = _mm512_max_ps(mx1, v1);
                    mn2 = _mm512_min_ps(mn2, v2);
                    mx2 = _mm512_max_ps(mx2, v2);
                    mn3 = _mm512_min_ps(mn3, v3);
                    mx3 = _mm512_max_ps(mx3, v3);
                }
                mn0 = _mm512_min_ps(_mm512_min_ps(mn0, mn1), _mm512_min_ps(mn2, mn3));
                mx0 = _mm512_max_ps(_mm512_max_ps(mx0, mx1), _mm512_max_ps(mx2, mx3));
                for (; idx + 16 <= total_in; idx += 16) {
                    const __m512 v = _mm512_loadu_ps(input + idx);
                    mn0 = _mm512_min_ps(mn0, v);
                    mx0 = _mm512_max_ps(mx0, v);
                }
                x_min = _mm512_reduce_min_ps(mn0);
                x_max = _mm512_reduce_max_ps(mx0);
            } else if (total_in >= 16) {
                __m512 mn0 = _mm512_loadu_ps(input);
                __m512 mx0 = mn0;
                idx = 16;
                for (; idx + 16 <= total_in; idx += 16) {
                    const __m512 v = _mm512_loadu_ps(input + idx);
                    mn0 = _mm512_min_ps(mn0, v);
                    mx0 = _mm512_max_ps(mx0, v);
                }
                x_min = _mm512_reduce_min_ps(mn0);
                x_max = _mm512_reduce_max_ps(mx0);
            }
            for (; idx < total_in; ++idx) {
                const float v = input[idx];
                if (v < x_min)
                    x_min = v;
                if (v > x_max)
                    x_max = v;
            }

            const float range = x_max - x_min;
            float x_scale = 0.0F;
            float inv_x_scale = 0.0F;
            if (std::isfinite(range) && range > 1.0e-30F) {
                x_scale = range * (1.0F / 255.0F);
                inv_x_scale = 255.0F / range;
            }

            const __m512 v_xmin = _mm512_set1_ps(x_min);
            const __m512 v_inv_scale = _mm512_set1_ps(inv_x_scale);
            const __m512 v_zero = _mm512_setzero_ps();
            const __m512 v_255 = _mm512_set1_ps(255.0F);

            const size_t cin_sz = static_cast<size_t>(cin);
            const size_t cin_pad = (cin_sz + 3u) & ~size_t{3u};
            const size_t cin4 = cin_pad / 4u;
            const size_t cin_full4 = cin_sz / 4u;
            const size_t s_tile = conv1x1_q8_tile_spatial(cin, spatial);

            auto quant16 = [&](const float* p) noexcept -> __m512i {
                const __m512 v = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(p), v_xmin), v_inv_scale);
                return _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(v, v_zero), v_255));
            };

            auto pack16_4ch_full = [&](size_t ic_base, size_t s_abs) noexcept -> __m512i {
                const __m512i q0 = quant16(input + (ic_base + 0u) * s_count + s_abs);
                const __m512i q1 = quant16(input + (ic_base + 1u) * s_count + s_abs);
                const __m512i q2 = quant16(input + (ic_base + 2u) * s_count + s_abs);
                const __m512i q3 = quant16(input + (ic_base + 3u) * s_count + s_abs);
                return _mm512_or_si512(_mm512_or_si512(q0, _mm512_slli_epi32(q1, 8)),
                                       _mm512_or_si512(_mm512_slli_epi32(q2, 16), _mm512_slli_epi32(q3, 24)));
            };

            auto pack16_4ch_tail = [&](size_t ic_base, size_t s_abs) noexcept -> __m512i {
                const __m512i q0 =
                    ic_base + 0u < cin_sz ? quant16(input + (ic_base + 0u) * s_count + s_abs) : _mm512_setzero_si512();
                const __m512i q1 =
                    ic_base + 1u < cin_sz ? quant16(input + (ic_base + 1u) * s_count + s_abs) : _mm512_setzero_si512();
                const __m512i q2 =
                    ic_base + 2u < cin_sz ? quant16(input + (ic_base + 2u) * s_count + s_abs) : _mm512_setzero_si512();
                const __m512i q3 =
                    ic_base + 3u < cin_sz ? quant16(input + (ic_base + 3u) * s_count + s_abs) : _mm512_setzero_si512();
                return _mm512_or_si512(_mm512_or_si512(q0, _mm512_slli_epi32(q1, 8)),
                                       _mm512_or_si512(_mm512_slli_epi32(q2, 16), _mm512_slli_epi32(q3, 24)));
            };

            // Process spatial dimension in L1-resident tiles of s_tile (multiple of 32).
            size_t s = 0;
            for (; s + 32u <= s_count;) {
                const size_t n_blk32 = std::min(s_tile / 32u, (s_count - s) / 32u);
                const size_t blk32_stride = cin4 * 128u;
                for (size_t b = 0; b < n_blk32; ++b) {
                    uint8_t* x_blk = q_scratch + b * blk32_stride;
                    const size_t s_abs = s + b * 32u;
                    for (size_t ic4 = 0; ic4 < cin_full4; ++ic4) {
                        const size_t ic_base = ic4 * 4u;
                        _mm512_storeu_si512(x_blk + ic4 * 128u + 0u, pack16_4ch_full(ic_base, s_abs + 0u));
                        _mm512_storeu_si512(x_blk + ic4 * 128u + 64u, pack16_4ch_full(ic_base, s_abs + 16u));
                    }
                    if (cin_full4 < cin4) {
                        const size_t ic_base = cin_full4 * 4u;
                        _mm512_storeu_si512(x_blk + cin_full4 * 128u + 0u, pack16_4ch_tail(ic_base, s_abs + 0u));
                        _mm512_storeu_si512(x_blk + cin_full4 * 128u + 64u, pack16_4ch_tail(ic_base, s_abs + 16u));
                    }
                }
                gemm_tile_32_avx512_vnni(q_scratch,
                                         weights_packed,
                                         weight_scales,
                                         weight_col_sums,
                                         bias,
                                         output,
                                         cin4,
                                         cin_pad,
                                         cout,
                                         s_count,
                                         s,
                                         n_blk32,
                                         x_min,
                                         x_scale,
                                         act);
                s += n_blk32 * 32u;
            }

            if (s + 16u <= s_count) {
                uint8_t* x_blk = q_scratch;
                for (size_t ic4 = 0; ic4 < cin_full4; ++ic4)
                    _mm512_storeu_si512(x_blk + ic4 * 64u, pack16_4ch_full(ic4 * 4u, s));
                if (cin_full4 < cin4)
                    _mm512_storeu_si512(x_blk + cin_full4 * 64u, pack16_4ch_tail(cin_full4 * 4u, s));
                gemm_tail_16_avx512_vnni(x_blk,
                                         weights_packed,
                                         weight_scales,
                                         weight_col_sums,
                                         bias,
                                         output,
                                         cin4,
                                         cin_pad,
                                         cout,
                                         s_count,
                                         s,
                                         0xFFFFu,
                                         x_min,
                                         x_scale,
                                         act);
                s += 16u;
            }

            if (s < s_count) {
                const size_t s_rem = s_count - s;
                uint8_t* x_blk = q_scratch;
                for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                    const size_t ic_base = ic4 * 4u;
                    uint8_t* dst = x_blk + ic4 * 64u;
                    std::memset(dst, 0, 64u);
                    for (size_t p = 0; p < s_rem; ++p) {
                        for (size_t k = 0; k < 4u; ++k) {
                            const size_t ic = ic_base + k;
                            if (ic < cin_sz) {
                                const float v = input[ic * s_count + s + p];
                                const float q = std::clamp((v - x_min) * inv_x_scale, 0.0F, 255.0F);
                                dst[p * 4u + k] = static_cast<uint8_t>(std::lrintf(q));
                            }
                        }
                    }
                }
                const __mmask16 mask = static_cast<__mmask16>((1u << s_rem) - 1u);
                gemm_tail_16_avx512_vnni(x_blk,
                                         weights_packed,
                                         weight_scales,
                                         weight_col_sums,
                                         bias,
                                         output,
                                         cin4,
                                         cin_pad,
                                         cout,
                                         s_count,
                                         s,
                                         mask,
                                         x_min,
                                         x_scale,
                                         act);
            }
        }

        EffectsOps make_avx512_vnni_ops() noexcept {
            EffectsOps ops = get_avx512_ops();
            ops.conv1x1_q8_nchw = &conv1x1_q8_nchw_avx512_vnni;
            return ops;
        }
    } // namespace

    const EffectsOps& get_avx512_vnni_ops() noexcept {
        static const EffectsOps kAvx512VnniOps = make_avx512_vnni_ops();
        return kAvx512VnniOps;
    }

} // namespace dseg::detail
