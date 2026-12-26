#include "dseg/effects_simd.hpp"
#include "effects_simd_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>

#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__AVX512F__) || !defined(__AVX512VL__)
#error effects_simd_avx512.cpp requires AVX2 + FMA + AVX512F + AVX512VL
#endif

namespace dseg::detail {
    namespace {
        constexpr size_t kRgbChannels = 3;
        constexpr size_t kRgbaChannels = 4;
        constexpr float kNormScale = 2.0F / 255.0F;
        constexpr float kLumaR = 0.299F / 255.0F;
        constexpr float kLumaG = 0.587F / 255.0F;
        constexpr float kLumaB = 0.114F / 255.0F;
        constexpr float kInvSix = 1.0F / 6.0F;

#if defined(__GNUC__) || defined(__clang__)
#define DSEG_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define DSEG_NOINLINE __declspec(noinline)
#else
#define DSEG_NOINLINE
#endif

        inline float lerp_f(float a, float b, float w) noexcept { return a + (b - a) * w; }

        inline uint8_t float_to_u8(float v) noexcept {
            return static_cast<uint8_t>(std::clamp(v, 0.0F, 255.0F) + 0.5F);
        }

        inline float apply_activation_scalar(float v, FusedActivation act) noexcept {
            switch (act) {
                case FusedActivation::None:
                    return v;
                case FusedActivation::Relu:
                    return v > 0.0F ? v : 0.0F;
                case FusedActivation::HardSwish: {
                    const float hs = std::clamp(v * kInvSix + 0.5F, 0.0F, 1.0F);
                    return v * hs;
                }
            }
            return v;
        }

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

        inline __m256 apply_act_avx2(__m256 v, FusedActivation act) noexcept {
            if (act == FusedActivation::Relu)
                return _mm256_max_ps(v, _mm256_setzero_ps());
            if (act == FusedActivation::HardSwish) {
                const __m256 hs =
                    _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(v, _mm256_set1_ps(kInvSix), _mm256_set1_ps(0.5F)),
                                                _mm256_setzero_ps()),
                                  _mm256_set1_ps(1.0F));
                return _mm256_mul_ps(v, hs);
            }
            return v;
        }

        bool all_finite_avx512(const float* data, size_t count) {
            const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
            __mmask16 bad = 0;
            size_t i = 0;
            for (; i + 16 <= count; i += 16) {
                const __m512i bits = _mm512_castps_si512(_mm512_loadu_ps(data + i));
                const __m512i exp = _mm512_and_si512(bits, exp_mask);
                bad = static_cast<__mmask16>(bad | _mm512_cmpeq_epi32_mask(exp, exp_mask));
            }
            if (bad != 0)
                return false;
            for (; i < count; ++i) {
                if (!std::isfinite(data[i]))
                    return false;
            }
            return true;
        }

        struct Avx512IsaTag {};

        void horizontal_blur_rgb_avx512(const float* input, float* output, int width, int height, int radius) {
            if (width <= 2 * radius + 2) {
                horizontal_blur_impl<Avx512IsaTag, kRgbChannels>(input, output, width, height, radius);
                return;
            }
            const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
            const __m128 vnorm = _mm_set1_ps(normalization);
            const size_t row_stride = static_cast<size_t>(width) * kRgbChannels;
            const int mid_end = width - radius - 2;
            const size_t last = static_cast<size_t>(width - 1) * kRgbChannels;

            int y = 0;
            for (; y + 2 <= height; y += 2) {
                const float* in0 = input + static_cast<size_t>(y) * row_stride;
                const float* in1 = in0 + row_stride;
                float* out0 = output + static_cast<size_t>(y) * row_stride;
                float* out1 = out0 + row_stride;

                __m128 sum0 = _mm_setzero_ps();
                __m128 sum1 = _mm_setzero_ps();
                for (int x = -radius; x <= radius; ++x) {
                    const size_t idx = static_cast<size_t>(std::clamp(x, 0, width - 1)) * kRgbChannels;
                    sum0 = _mm_add_ps(sum0, _mm_loadu_ps(in0 + idx));
                    sum1 = _mm_add_ps(sum1, _mm_loadu_ps(in1 + idx));
                }

                const __m128 first0 = _mm_loadu_ps(in0);
                const __m128 first1 = _mm_loadu_ps(in1);
                int x = 0;
                for (; x < radius; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    _mm_storeu_ps(out1 + idx, _mm_mul_ps(sum1, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), first0));
                    sum1 = _mm_add_ps(sum1, _mm_sub_ps(_mm_loadu_ps(in1 + enter), first1));
                }
                for (; x < mid_end; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    _mm_storeu_ps(out1 + idx, _mm_mul_ps(sum1, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), _mm_loadu_ps(in0 + leave)));
                    sum1 = _mm_add_ps(sum1, _mm_sub_ps(_mm_loadu_ps(in1 + enter), _mm_loadu_ps(in1 + leave)));
                }

                alignas(16) float s0[4], s1[4];
                _mm_store_ps(s0, sum0);
                _mm_store_ps(s1, sum1);
                for (; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbChannels;
                    const size_t enter =
                        (x + radius + 1 < width) ? static_cast<size_t>(x + radius + 1) * kRgbChannels : last;
                    for (size_t c = 0; c < kRgbChannels; ++c) {
                        out0[idx + c] = s0[c] * normalization;
                        out1[idx + c] = s1[c] * normalization;
                        s0[c] += in0[enter + c] - in0[leave + c];
                        s1[c] += in1[enter + c] - in1[leave + c];
                    }
                }
            }
            for (; y < height; ++y) {
                const float* in0 = input + static_cast<size_t>(y) * row_stride;
                float* out0 = output + static_cast<size_t>(y) * row_stride;
                __m128 sum0 = _mm_setzero_ps();
                for (int x = -radius; x <= radius; ++x) {
                    const size_t idx = static_cast<size_t>(std::clamp(x, 0, width - 1)) * kRgbChannels;
                    sum0 = _mm_add_ps(sum0, _mm_loadu_ps(in0 + idx));
                }
                const __m128 first0 = _mm_loadu_ps(in0);
                int x = 0;
                for (; x < radius; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), first0));
                }
                for (; x < mid_end; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), _mm_loadu_ps(in0 + leave)));
                }
                alignas(16) float s0[4];
                _mm_store_ps(s0, sum0);
                for (; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbChannels;
                    const size_t enter =
                        (x + radius + 1 < width) ? static_cast<size_t>(x + radius + 1) * kRgbChannels : last;
                    for (size_t c = 0; c < kRgbChannels; ++c) {
                        out0[idx + c] = s0[c] * normalization;
                        s0[c] += in0[enter + c] - in0[leave + c];
                    }
                }
            }
        }

        void horizontal_blur_rgba_avx512(const float* input, float* output, int width, int height, int radius) {
            if (width <= 2 * radius + 1) {
                horizontal_blur_impl<Avx512IsaTag, kRgbaChannels>(input, output, width, height, radius);
                return;
            }
            const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
            const __m128 vnorm = _mm_set1_ps(normalization);
            const size_t row_stride = static_cast<size_t>(width) * kRgbaChannels;
            const int mid_end = width - radius - 1;
            const size_t last = static_cast<size_t>(width - 1) * kRgbaChannels;

            int y = 0;
            for (; y + 2 <= height; y += 2) {
                const float* in0 = input + static_cast<size_t>(y) * row_stride;
                const float* in1 = in0 + row_stride;
                float* out0 = output + static_cast<size_t>(y) * row_stride;
                float* out1 = out0 + row_stride;

                __m128 sum0 = _mm_setzero_ps();
                __m128 sum1 = _mm_setzero_ps();
                for (int x = -radius; x <= radius; ++x) {
                    const size_t idx = static_cast<size_t>(std::clamp(x, 0, width - 1)) * kRgbaChannels;
                    sum0 = _mm_add_ps(sum0, _mm_loadu_ps(in0 + idx));
                    sum1 = _mm_add_ps(sum1, _mm_loadu_ps(in1 + idx));
                }

                const __m128 first0 = _mm_loadu_ps(in0);
                const __m128 first1 = _mm_loadu_ps(in1);
                int x = 0;
                for (; x < radius; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbaChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbaChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    _mm_storeu_ps(out1 + idx, _mm_mul_ps(sum1, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), first0));
                    sum1 = _mm_add_ps(sum1, _mm_sub_ps(_mm_loadu_ps(in1 + enter), first1));
                }
                for (; x < mid_end; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbaChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbaChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbaChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    _mm_storeu_ps(out1 + idx, _mm_mul_ps(sum1, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), _mm_loadu_ps(in0 + leave)));
                    sum1 = _mm_add_ps(sum1, _mm_sub_ps(_mm_loadu_ps(in1 + enter), _mm_loadu_ps(in1 + leave)));
                }
                const __m128 last0 = _mm_loadu_ps(in0 + last);
                const __m128 last1 = _mm_loadu_ps(in1 + last);
                for (; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbaChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbaChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    _mm_storeu_ps(out1 + idx, _mm_mul_ps(sum1, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(last0, _mm_loadu_ps(in0 + leave)));
                    sum1 = _mm_add_ps(sum1, _mm_sub_ps(last1, _mm_loadu_ps(in1 + leave)));
                }
            }
            for (; y < height; ++y) {
                const float* in0 = input + static_cast<size_t>(y) * row_stride;
                float* out0 = output + static_cast<size_t>(y) * row_stride;
                __m128 sum0 = _mm_setzero_ps();
                for (int x = -radius; x <= radius; ++x) {
                    const size_t idx = static_cast<size_t>(std::clamp(x, 0, width - 1)) * kRgbaChannels;
                    sum0 = _mm_add_ps(sum0, _mm_loadu_ps(in0 + idx));
                }
                const __m128 first0 = _mm_loadu_ps(in0);
                int x = 0;
                for (; x < radius; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbaChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbaChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), first0));
                }
                for (; x < mid_end; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbaChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbaChannels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * kRgbaChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(_mm_loadu_ps(in0 + enter), _mm_loadu_ps(in0 + leave)));
                }
                const __m128 last0 = _mm_loadu_ps(in0 + last);
                for (; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(x) * kRgbaChannels;
                    const size_t leave = static_cast<size_t>(x - radius) * kRgbaChannels;
                    _mm_storeu_ps(out0 + idx, _mm_mul_ps(sum0, vnorm));
                    sum0 = _mm_add_ps(sum0, _mm_sub_ps(last0, _mm_loadu_ps(in0 + leave)));
                }
            }
        }

        void vertical_blur_avx512_n(const float* input,
                                    float* output,
                                    float* col_sum,
                                    int width,
                                    int height,
                                    int radius,
                                    size_t channels) {
            const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
            const __m512 vnorm = _mm512_set1_ps(normalization);
            const size_t row_floats = static_cast<size_t>(width) * channels;
            std::fill_n(col_sum, row_floats, 0.0F);
            for (int y = -radius; y <= radius; ++y) {
                const float* src = input + static_cast<size_t>(std::clamp(y, 0, height - 1)) * row_floats;
                size_t i = 0;
                for (; i + 16 <= row_floats; i += 16) {
                    const __m512 s = _mm512_loadu_ps(col_sum + i);
                    const __m512 v = _mm512_loadu_ps(src + i);
                    _mm512_storeu_ps(col_sum + i, _mm512_add_ps(s, v));
                }
                for (; i < row_floats; ++i) col_sum[i] += src[i];
            }
            for (int y = 0; y < height; ++y) {
                float* dst = output + static_cast<size_t>(y) * row_floats;
                const float* leave = input + static_cast<size_t>(std::max(0, y - radius)) * row_floats;
                const float* enter = input + static_cast<size_t>(std::min(height - 1, y + radius + 1)) * row_floats;
                size_t i = 0;
                for (; i + 16 <= row_floats; i += 16) {
                    const __m512 s = _mm512_loadu_ps(col_sum + i);
                    _mm512_storeu_ps(dst + i, _mm512_mul_ps(s, vnorm));
                    const __m512 e = _mm512_loadu_ps(enter + i);
                    const __m512 l = _mm512_loadu_ps(leave + i);
                    _mm512_storeu_ps(col_sum + i, _mm512_add_ps(s, _mm512_sub_ps(e, l)));
                }
                for (; i < row_floats; ++i) {
                    dst[i] = col_sum[i] * normalization;
                    col_sum[i] += enter[i] - leave[i];
                }
            }
        }

        void
        vertical_blur_rgb_avx512(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_avx512_n(input, output, col_sum, width, height, radius, kRgbChannels);
        }

        void vertical_blur_rgba_avx512(const float* input,
                                       float* output,
                                       float* col_sum,
                                       int width,
                                       int height,
                                       int radius) {
            vertical_blur_avx512_n(input, output, col_sum, width, height, radius, kRgbaChannels);
        }

        void box_filter_1ch_avx512(const float* input,
                                   float* scratch,
                                   float* output,
                                   float* col_sum,
                                   int width,
                                   int height,
                                   int radius) {
            if (radius <= 4 && width >= 2 * radius + 8) {
                const float norm = 1.0F / static_cast<float>(2 * radius + 1);
                const __m512 vnorm512 = _mm512_set1_ps(norm);
                const __m256 vnorm256 = _mm256_set1_ps(norm);
                for (int y = 0; y < height; ++y) {
                    const float* in_row = input + static_cast<size_t>(y) * static_cast<size_t>(width);
                    float* out_row = scratch + static_cast<size_t>(y) * static_cast<size_t>(width);
                    int x = 0;
                    for (; x < radius; ++x) {
                        float s = 0.0F;
                        for (int d = -radius; d <= radius; ++d) s += in_row[std::clamp(x + d, 0, width - 1)];
                        out_row[x] = s * norm;
                    }
                    const int vec_end = width - radius;
                    for (; x + 16 <= vec_end; x += 16) {
                        __m512 acc = _mm512_loadu_ps(in_row + x - radius);
                        for (int d = -radius + 1; d <= radius; ++d)
                            acc = _mm512_add_ps(acc, _mm512_loadu_ps(in_row + x + d));
                        _mm512_storeu_ps(out_row + x, _mm512_mul_ps(acc, vnorm512));
                    }
                    for (; x + 8 <= vec_end; x += 8) {
                        __m256 acc = _mm256_loadu_ps(in_row + x - radius);
                        for (int d = -radius + 1; d <= radius; ++d)
                            acc = _mm256_add_ps(acc, _mm256_loadu_ps(in_row + x + d));
                        _mm256_storeu_ps(out_row + x, _mm256_mul_ps(acc, vnorm256));
                    }
                    for (; x < width; ++x) {
                        float s = 0.0F;
                        for (int d = -radius; d <= radius; ++d) s += in_row[std::clamp(x + d, 0, width - 1)];
                        out_row[x] = s * norm;
                    }
                }
            } else {
                horizontal_blur_impl<Avx512IsaTag, 1>(input, scratch, width, height, radius);
            }
            vertical_blur_avx512_n(scratch, output, col_sum, width, height, radius, 1);
        }

        void downsample_rgba_to_rgb_avx512(const uint8_t* rgba,
                                           int stride,
                                           const int* x0,
                                           const int* x1,
                                           const float* wx,
                                           int dst_w,
                                           const int* y0,
                                           const int* y1,
                                           const float* wy,
                                           int dst_h,
                                           float* dst_rgb) {
            const __m512i vmask8 = _mm512_set1_epi32(0xFF);
            const size_t row_stride = static_cast<size_t>(stride);
            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                const __m512 vwy = _mm512_set1_ps(fwy);
                float* out = dst_rgb + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * kRgbChannels;
                int x = 0;
                for (; x + 16 <= dst_w; x += 16) {
                    alignas(64) uint32_t p00[16], p01[16], p10[16], p11[16];
                    for (int k = 0; k < 16; ++k) {
                        const size_t i0 = static_cast<size_t>(x0[x + k]) * 4;
                        const size_t i1 = static_cast<size_t>(x1[x + k]) * 4;
                        std::memcpy(&p00[k], r0 + i0, 4);
                        std::memcpy(&p01[k], r0 + i1, 4);
                        std::memcpy(&p10[k], r1 + i0, 4);
                        std::memcpy(&p11[k], r1 + i1, 4);
                    }
                    const __m512i v00 = _mm512_load_si512(p00);
                    const __m512i v01 = _mm512_load_si512(p01);
                    const __m512i v10 = _mm512_load_si512(p10);
                    const __m512i v11 = _mm512_load_si512(p11);
                    const __m512 vwx = _mm512_loadu_ps(wx + x);

                    auto interp_ch = [&](int shift) -> __m512 {
                        const __m512 c00 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v00, shift), vmask8));
                        const __m512 c01 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v01, shift), vmask8));
                        const __m512 c10 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v10, shift), vmask8));
                        const __m512 c11 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v11, shift), vmask8));
                        const __m512 top = _mm512_fmadd_ps(_mm512_sub_ps(c01, c00), vwx, c00);
                        const __m512 bot = _mm512_fmadd_ps(_mm512_sub_ps(c11, c10), vwx, c10);
                        return _mm512_fmadd_ps(_mm512_sub_ps(bot, top), vwy, top);
                    };

                    alignas(64) float rr[16], gg[16], bb[16];
                    _mm512_store_ps(rr, interp_ch(0));
                    _mm512_store_ps(gg, interp_ch(8));
                    _mm512_store_ps(bb, interp_ch(16));
                    float* dst = out + static_cast<size_t>(x) * kRgbChannels;
                    for (int k = 0; k < 16; ++k) {
                        dst[k * 3 + 0] = rr[k];
                        dst[k * 3 + 1] = gg[k];
                        dst[k * 3 + 2] = bb[k];
                    }
                }
                for (; x < dst_w; ++x) {
                    const size_t i0 = static_cast<size_t>(x0[x]) * 4;
                    const size_t i1 = static_cast<size_t>(x1[x]) * 4;
                    const float fwx = wx[x];
                    for (size_t c = 0; c < kRgbChannels; ++c) {
                        const float top = lerp_f(r0[i0 + c], r0[i1 + c], fwx);
                        const float bot = lerp_f(r1[i0 + c], r1[i1 + c], fwx);
                        out[static_cast<size_t>(x) * kRgbChannels + c] = lerp_f(top, bot, fwy);
                    }
                }
            }
        }

        void downsample_rgba_to_luma_avx512(const uint8_t* rgba,
                                            int stride,
                                            const int* x0,
                                            const int* x1,
                                            const float* wx,
                                            int dst_w,
                                            const int* y0,
                                            const int* y1,
                                            const float* wy,
                                            int dst_h,
                                            float* dst_luma) {
            const __m512i vmask8 = _mm512_set1_epi32(0xFF);
            const __m512 vlr = _mm512_set1_ps(kLumaR);
            const __m512 vlg = _mm512_set1_ps(kLumaG);
            const __m512 vlb = _mm512_set1_ps(kLumaB);
            const size_t row_stride = static_cast<size_t>(stride);
            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                const __m512 vwy = _mm512_set1_ps(fwy);
                float* out = dst_luma + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                int x = 0;
                for (; x + 16 <= dst_w; x += 16) {
                    alignas(64) uint32_t p00[16], p01[16], p10[16], p11[16];
                    for (int k = 0; k < 16; ++k) {
                        const size_t i0 = static_cast<size_t>(x0[x + k]) * 4;
                        const size_t i1 = static_cast<size_t>(x1[x + k]) * 4;
                        std::memcpy(&p00[k], r0 + i0, 4);
                        std::memcpy(&p01[k], r0 + i1, 4);
                        std::memcpy(&p10[k], r1 + i0, 4);
                        std::memcpy(&p11[k], r1 + i1, 4);
                    }
                    const __m512i v00 = _mm512_load_si512(p00);
                    const __m512i v01 = _mm512_load_si512(p01);
                    const __m512i v10 = _mm512_load_si512(p10);
                    const __m512i v11 = _mm512_load_si512(p11);
                    const __m512 vwx = _mm512_loadu_ps(wx + x);

                    auto interp_ch = [&](int shift) -> __m512 {
                        const __m512 c00 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v00, shift), vmask8));
                        const __m512 c01 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v01, shift), vmask8));
                        const __m512 c10 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v10, shift), vmask8));
                        const __m512 c11 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v11, shift), vmask8));
                        const __m512 top = _mm512_fmadd_ps(_mm512_sub_ps(c01, c00), vwx, c00);
                        const __m512 bot = _mm512_fmadd_ps(_mm512_sub_ps(c11, c10), vwx, c10);
                        return _mm512_fmadd_ps(_mm512_sub_ps(bot, top), vwy, top);
                    };

                    const __m512 luma =
                        _mm512_fmadd_ps(interp_ch(16),
                                        vlb,
                                        _mm512_fmadd_ps(interp_ch(8), vlg, _mm512_mul_ps(interp_ch(0), vlr)));
                    _mm512_storeu_ps(out + x, luma);
                }
                for (; x < dst_w; ++x) {
                    const size_t i0 = static_cast<size_t>(x0[x]) * 4;
                    const size_t i1 = static_cast<size_t>(x1[x]) * 4;
                    const float fwx = wx[x];
                    const float r =
                        lerp_f(lerp_f(r0[i0 + 0], r0[i1 + 0], fwx), lerp_f(r1[i0 + 0], r1[i1 + 0], fwx), fwy);
                    const float g =
                        lerp_f(lerp_f(r0[i0 + 1], r0[i1 + 1], fwx), lerp_f(r1[i0 + 1], r1[i1 + 1], fwx), fwy);
                    const float b =
                        lerp_f(lerp_f(r0[i0 + 2], r0[i1 + 2], fwx), lerp_f(r1[i0 + 2], r1[i1 + 2], fwx), fwy);
                    out[x] = r * kLumaR + g * kLumaG + b * kLumaB;
                }
            }
        }

        void vinterp_mask_avx512(const float* row0, const float* row1, float wy, int count, float* dst) {
            const __m512 vwy = _mm512_set1_ps(wy);
            int i = 0;
            for (; i + 16 <= count; i += 16) {
                const __m512 a = _mm512_loadu_ps(row0 + i);
                const __m512 b = _mm512_loadu_ps(row1 + i);
                _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_sub_ps(b, a), vwy, a));
            }
            for (; i < count; ++i) dst[i] = lerp_f(row0[i], row1[i], wy);
        }

        inline bool is_identity_axis(int width, int bg_w, const int* bg_x0, const float* bg_wx) noexcept {
            if (bg_w != width)
                return false;
            const __m256 vzero = _mm256_setzero_ps();
            __m256i vidx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            const __m256i vstep = _mm256_set1_epi32(8);
            int x = 0;
            for (; x + 8 <= width; x += 8) {
                const __m256i eq_x = _mm256_cmpeq_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_x0 + x)),
                                                        vidx);
                const __m256 eq_w = _mm256_cmp_ps(_mm256_loadu_ps(bg_wx + x), vzero, _CMP_EQ_OQ);
                if (_mm256_movemask_ps(_mm256_and_ps(_mm256_castsi256_ps(eq_x), eq_w)) != 0xFF)
                    return false;
                vidx = _mm256_add_epi32(vidx, vstep);
            }
            for (; x < width; ++x) {
                if (bg_x0[x] != x || bg_wx[x] != 0.0F)
                    return false;
            }
            return true;
        }

        inline void gather_mask_pair_avx2(const float* mask_vrow,
                                          const int* mask_x0,
                                          const int* mask_x1,
                                          int x,
                                          __m256& m0,
                                          __m256& m1) noexcept {
            m0 = _mm256_set_ps(mask_vrow[mask_x0[x + 7]], mask_vrow[mask_x0[x + 6]],
                               mask_vrow[mask_x0[x + 5]], mask_vrow[mask_x0[x + 4]],
                               mask_vrow[mask_x0[x + 3]], mask_vrow[mask_x0[x + 2]],
                               mask_vrow[mask_x0[x + 1]], mask_vrow[mask_x0[x + 0]]);
            m1 = _mm256_set_ps(mask_vrow[mask_x1[x + 7]], mask_vrow[mask_x1[x + 6]],
                               mask_vrow[mask_x1[x + 5]], mask_vrow[mask_x1[x + 4]],
                               mask_vrow[mask_x1[x + 3]], mask_vrow[mask_x1[x + 2]],
                               mask_vrow[mask_x1[x + 1]], mask_vrow[mask_x1[x + 0]]);
        }

        inline void gather_bg_u8_pair_avx2(const uint32_t* bg_u8,
                                           const int* bg_x0,
                                           const int* bg_x1,
                                           int x,
                                           __m256i& p0,
                                           __m256i& p1) noexcept {
            p0 = _mm256_set_epi32(static_cast<int>(bg_u8[bg_x0[x + 7]]), static_cast<int>(bg_u8[bg_x0[x + 6]]),
                                  static_cast<int>(bg_u8[bg_x0[x + 5]]), static_cast<int>(bg_u8[bg_x0[x + 4]]),
                                  static_cast<int>(bg_u8[bg_x0[x + 3]]), static_cast<int>(bg_u8[bg_x0[x + 2]]),
                                  static_cast<int>(bg_u8[bg_x0[x + 1]]), static_cast<int>(bg_u8[bg_x0[x + 0]]));
            p1 = _mm256_set_epi32(static_cast<int>(bg_u8[bg_x1[x + 7]]), static_cast<int>(bg_u8[bg_x1[x + 6]]),
                                  static_cast<int>(bg_u8[bg_x1[x + 5]]), static_cast<int>(bg_u8[bg_x1[x + 4]]),
                                  static_cast<int>(bg_u8[bg_x1[x + 3]]), static_cast<int>(bg_u8[bg_x1[x + 2]]),
                                  static_cast<int>(bg_u8[bg_x1[x + 1]]), static_cast<int>(bg_u8[bg_x1[x + 0]]));
        }

        // Direct uint8/uint16 Q8 RGBA compositing for 1:1 Replace (avoids intermediate float bg_r/g/b buffers).
        DSEG_NOINLINE void composite_replace_identity_avx2(const uint8_t* fg_row,
                                                           const uint8_t* bg_row,
                                                           uint8_t* out_row,
                                                           int width,
                                                           const float* mask_vrow,
                                                           int mask_w,
                                                           const int* mask_x0,
                                                           const int* mask_x1,
                                                           const float* mask_wx) {
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vone = _mm256_set1_ps(1.0F);
            const __m256 v256 = _mm256_set1_ps(256.0F);
            const __m256 vhalf = _mm256_set1_ps(0.5F);
            const __m256i vzero_i = _mm256_setzero_si256();
            const __m256i v256_16 = _mm256_set1_epi16(256);
            const __m256i v128_16 = _mm256_set1_epi16(128);
            const __m256i vnot7 = _mm256_set1_epi32(~7);
            const __m256i valpha255 = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
            const __m256i shuf_lo = _mm256_setr_epi8(
                0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3);
            const __m256i shuf_hi = _mm256_setr_epi8(
                4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);

            const int mask_max_base = mask_w - 8;
            int x = 0;
            for (; x + 8 <= width; x += 8) {
                __m256 m0, m1;
                if (mask_max_base >= 0) [[likely]] {
                    const int m_base = std::min(mask_x0[x], mask_max_base);
                    const __m256i vbase = _mm256_set1_epi32(m_base);
                    const __m256i off0 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(mask_x0 + x)), vbase);
                    const __m256i off1 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(mask_x1 + x)), vbase);
                    if (_mm256_testz_si256(_mm256_or_si256(off0, off1), vnot7)) [[likely]] {
                        const __m256 mwin = _mm256_loadu_ps(mask_vrow + m_base);
                        m0 = _mm256_permutevar8x32_ps(mwin, off0);
                        m1 = _mm256_permutevar8x32_ps(mwin, off1);
                    } else {
                        gather_mask_pair_avx2(mask_vrow, mask_x0, mask_x1, x, m0, m1);
                    }
                } else {
                    gather_mask_pair_avx2(mask_vrow, mask_x0, mask_x1, x, m0, m1);
                }
                const __m256 mwx = _mm256_loadu_ps(mask_wx + x);
                __m256 alpha = _mm256_fmadd_ps(_mm256_sub_ps(m1, m0), mwx, m0);
                alpha = _mm256_min_ps(_mm256_max_ps(alpha, vzero), vone);

                const int eq0 = _mm256_movemask_ps(_mm256_cmp_ps(alpha, vzero, _CMP_EQ_OQ));
                if (eq0 == 0xFF) {
                    const __m256i bg_px = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i_u*>(bg_row + static_cast<size_t>(x) * 4));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(bg_px, valpha255));
                    continue;
                }
                const int eq1 = _mm256_movemask_ps(_mm256_cmp_ps(alpha, vone, _CMP_EQ_OQ));
                if (eq1 == 0xFF) {
                    const __m256i fg_px = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(fg_px, valpha255));
                    continue;
                }

                const __m256i a_i32 = _mm256_cvttps_epi32(_mm256_fmadd_ps(alpha, v256, vhalf));
                const __m256i a_16 = _mm256_packs_epi32(a_i32, a_i32);
                const __m256i a_lo = _mm256_shuffle_epi8(a_16, shuf_lo);
                const __m256i a_hi = _mm256_shuffle_epi8(a_16, shuf_hi);
                const __m256i inv_lo = _mm256_sub_epi16(v256_16, a_lo);
                const __m256i inv_hi = _mm256_sub_epi16(v256_16, a_hi);

                const __m256i fg_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                const __m256i bg_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_row + static_cast<size_t>(x) * 4));

                const __m256i fg_lo = _mm256_unpacklo_epi8(fg_px, vzero_i);
                const __m256i fg_hi = _mm256_unpackhi_epi8(fg_px, vzero_i);
                const __m256i bg_lo = _mm256_unpacklo_epi8(bg_px, vzero_i);
                const __m256i bg_hi = _mm256_unpackhi_epi8(bg_px, vzero_i);

                const __m256i sum_lo = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(fg_lo, a_lo), _mm256_mullo_epi16(bg_lo, inv_lo)), v128_16);
                const __m256i sum_hi = _mm256_add_epi16(
                    _mm256_add_epi16(_mm256_mullo_epi16(fg_hi, a_hi), _mm256_mullo_epi16(bg_hi, inv_hi)), v128_16);

                const __m256i packed = _mm256_or_si256(
                    _mm256_packus_epi16(_mm256_srli_epi16(sum_lo, 8), _mm256_srli_epi16(sum_hi, 8)), valpha255);
                _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4), packed);
            }
            for (; x < width; ++x) {
                const float alpha =
                    std::clamp(lerp_f(mask_vrow[mask_x0[x]], mask_vrow[mask_x1[x]], mask_wx[x]), 0.0F, 1.0F);
                const uint32_t a = static_cast<uint32_t>(alpha * 256.0F + 0.5F);
                const uint32_t inv = 256u - a;
                const size_t px = static_cast<size_t>(x) * 4;
                out_row[px + 0] = static_cast<uint8_t>((fg_row[px + 0] * a + bg_row[px + 0] * inv + 128u) >> 8);
                out_row[px + 1] = static_cast<uint8_t>((fg_row[px + 1] * a + bg_row[px + 1] * inv + 128u) >> 8);
                out_row[px + 2] = static_cast<uint8_t>((fg_row[px + 2] * a + bg_row[px + 2] * inv + 128u) >> 8);
                out_row[px + 3] = 255;
            }
        }

        void composite_blend_avx512(const uint8_t* fg_row,
                                    uint8_t* out_row,
                                    int width,
                                    const float* mask_vrow,
                                    const int* mask_x0,
                                    const int* mask_x1,
                                    const float* mask_wx,
                                    const float* bg_r,
                                    const float* bg_g,
                                    const float* bg_b,
                                    const int* bg_x0,
                                    const int* bg_x1,
                                    const float* bg_wx,
                                    bool bg_identity) {
            const __m256 vzero2 = _mm256_setzero_ps();
            const __m256 vone2 = _mm256_set1_ps(1.0F);
            const __m256 v255_2 = _mm256_set1_ps(255.0F);
            const __m256 vhalf2 = _mm256_set1_ps(0.5F);
            const __m256i vmask8_2 = _mm256_set1_epi32(0xFF);
            const __m256i valpha255_2 = _mm256_set1_epi32(static_cast<int>(0xFF000000u));

            int x = 0;
            for (; x + 8 <= width; x += 8) {
                const __m256 m0 = _mm256_set_ps(mask_vrow[mask_x0[x + 7]], mask_vrow[mask_x0[x + 6]],
                                                mask_vrow[mask_x0[x + 5]], mask_vrow[mask_x0[x + 4]],
                                                mask_vrow[mask_x0[x + 3]], mask_vrow[mask_x0[x + 2]],
                                                mask_vrow[mask_x0[x + 1]], mask_vrow[mask_x0[x + 0]]);
                const __m256 m1 = _mm256_set_ps(mask_vrow[mask_x1[x + 7]], mask_vrow[mask_x1[x + 6]],
                                                mask_vrow[mask_x1[x + 5]], mask_vrow[mask_x1[x + 4]],
                                                mask_vrow[mask_x1[x + 3]], mask_vrow[mask_x1[x + 2]],
                                                mask_vrow[mask_x1[x + 1]], mask_vrow[mask_x1[x + 0]]);
                const __m256 mwx = _mm256_loadu_ps(mask_wx + x);
                __m256 alpha = _mm256_fmadd_ps(_mm256_sub_ps(m1, m0), mwx, m0);
                alpha = _mm256_min_ps(_mm256_max_ps(alpha, vzero2), vone2);

                // Fast-skip pure foreground blocks (skips all background interpolation and blending).
                if (_mm256_movemask_ps(_mm256_cmp_ps(alpha, vone2, _CMP_EQ_OQ)) == 0xFF) {
                    const __m256i fg_px =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(fg_px, valpha255_2));
                    continue;
                }

                __m256 br, bg, bb;
                if (bg_identity) {
                    br = _mm256_loadu_ps(bg_r + x);
                    bg = _mm256_loadu_ps(bg_g + x);
                    bb = _mm256_loadu_ps(bg_b + x);
                } else {
                    const int bx0_0 = bg_x0[x + 0], bx0_1 = bg_x0[x + 1], bx0_2 = bg_x0[x + 2], bx0_3 = bg_x0[x + 3];
                    const int bx0_4 = bg_x0[x + 4], bx0_5 = bg_x0[x + 5], bx0_6 = bg_x0[x + 6], bx0_7 = bg_x0[x + 7];
                    const int bx1_0 = bg_x1[x + 0], bx1_1 = bg_x1[x + 1], bx1_2 = bg_x1[x + 2], bx1_3 = bg_x1[x + 3];
                    const int bx1_4 = bg_x1[x + 4], bx1_5 = bg_x1[x + 5], bx1_6 = bg_x1[x + 6], bx1_7 = bg_x1[x + 7];
                    const __m256 bwx = _mm256_loadu_ps(bg_wx + x);
                    const __m256 br0 = _mm256_set_ps(bg_r[bx0_7], bg_r[bx0_6], bg_r[bx0_5], bg_r[bx0_4],
                                                     bg_r[bx0_3], bg_r[bx0_2], bg_r[bx0_1], bg_r[bx0_0]);
                    const __m256 br1 = _mm256_set_ps(bg_r[bx1_7], bg_r[bx1_6], bg_r[bx1_5], bg_r[bx1_4],
                                                     bg_r[bx1_3], bg_r[bx1_2], bg_r[bx1_1], bg_r[bx1_0]);
                    br = _mm256_fmadd_ps(_mm256_sub_ps(br1, br0), bwx, br0);
                    const __m256 bg0 = _mm256_set_ps(bg_g[bx0_7], bg_g[bx0_6], bg_g[bx0_5], bg_g[bx0_4],
                                                     bg_g[bx0_3], bg_g[bx0_2], bg_g[bx0_1], bg_g[bx0_0]);
                    const __m256 bg1 = _mm256_set_ps(bg_g[bx1_7], bg_g[bx1_6], bg_g[bx1_5], bg_g[bx1_4],
                                                     bg_g[bx1_3], bg_g[bx1_2], bg_g[bx1_1], bg_g[bx1_0]);
                    bg = _mm256_fmadd_ps(_mm256_sub_ps(bg1, bg0), bwx, bg0);
                    const __m256 bb0 = _mm256_set_ps(bg_b[bx0_7], bg_b[bx0_6], bg_b[bx0_5], bg_b[bx0_4],
                                                     bg_b[bx0_3], bg_b[bx0_2], bg_b[bx0_1], bg_b[bx0_0]);
                    const __m256 bb1 = _mm256_set_ps(bg_b[bx1_7], bg_b[bx1_6], bg_b[bx1_5], bg_b[bx1_4],
                                                     bg_b[bx1_3], bg_b[bx1_2], bg_b[bx1_1], bg_b[bx1_0]);
                    bb = _mm256_fmadd_ps(_mm256_sub_ps(bb1, bb0), bwx, bb0);
                }

                if (_mm256_movemask_ps(_mm256_cmp_ps(alpha, vzero2, _CMP_EQ_OQ)) == 0xFF) {
                    const __m256i ir =
                        _mm256_cvttps_epi32(_mm256_add_ps(_mm256_min_ps(_mm256_max_ps(br, vzero2), v255_2), vhalf2));
                    const __m256i ig =
                        _mm256_cvttps_epi32(_mm256_add_ps(_mm256_min_ps(_mm256_max_ps(bg, vzero2), v255_2), vhalf2));
                    const __m256i ib =
                        _mm256_cvttps_epi32(_mm256_add_ps(_mm256_min_ps(_mm256_max_ps(bb, vzero2), v255_2), vhalf2));
                    const __m256i packed = _mm256_or_si256(_mm256_or_si256(ir, _mm256_slli_epi32(ig, 8)),
                                                           _mm256_or_si256(_mm256_slli_epi32(ib, 16), valpha255_2));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4), packed);
                    continue;
                }

                const __m256i fg_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                const __m256 fg_r = _mm256_cvtepi32_ps(_mm256_and_si256(fg_px, vmask8_2));
                const __m256 fg_g = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(fg_px, 8), vmask8_2));
                const __m256 fg_b = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(fg_px, 16), vmask8_2));
                __m256 out_r = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(alpha, _mm256_sub_ps(fg_r, br), br), vzero2),
                                             v255_2);
                __m256 out_g = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(alpha, _mm256_sub_ps(fg_g, bg), bg), vzero2),
                                             v255_2);
                __m256 out_b = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(alpha, _mm256_sub_ps(fg_b, bb), bb), vzero2),
                                             v255_2);
                const __m256i ir = _mm256_cvttps_epi32(_mm256_add_ps(out_r, vhalf2));
                const __m256i ig = _mm256_cvttps_epi32(_mm256_add_ps(out_g, vhalf2));
                const __m256i ib = _mm256_cvttps_epi32(_mm256_add_ps(out_b, vhalf2));
                const __m256i packed = _mm256_or_si256(_mm256_or_si256(ir, _mm256_slli_epi32(ig, 8)),
                                                       _mm256_or_si256(_mm256_slli_epi32(ib, 16), valpha255_2));
                _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4), packed);
            }
            for (; x < width; ++x) {
                const float alpha =
                    std::clamp(lerp_f(mask_vrow[mask_x0[x]], mask_vrow[mask_x1[x]], mask_wx[x]), 0.0F, 1.0F);
                const int bx0 = bg_x0[x];
                const int bx1 = bg_x1[x];
                const float bwx = bg_wx[x];
                const float br = lerp_f(bg_r[bx0], bg_r[bx1], bwx);
                const float bg = lerp_f(bg_g[bx0], bg_g[bx1], bwx);
                const float bb = lerp_f(bg_b[bx0], bg_b[bx1], bwx);
                const size_t px = static_cast<size_t>(x) * 4;
                out_row[px + 0] = float_to_u8(br + alpha * (static_cast<float>(fg_row[px + 0]) - br));
                out_row[px + 1] = float_to_u8(bg + alpha * (static_cast<float>(fg_row[px + 1]) - bg));
                out_row[px + 2] = float_to_u8(bb + alpha * (static_cast<float>(fg_row[px + 2]) - bb));
                out_row[px + 3] = 255;
            }
        }

        // Q6 int16 vpmulhrsw compositing with vpermps/vpermd window gathers for upsampled Blur background.
        DSEG_NOINLINE void composite_blur_q6_avx2(const uint8_t* fg_row,
                                                  uint8_t* out_row,
                                                  int width,
                                                  const float* mask_vrow,
                                                  int mask_w,
                                                  const int* mask_x0,
                                                  const int* mask_x1,
                                                  const float* mask_wx,
                                                  const uint32_t* bg_u8,
                                                  int bg_w,
                                                  const int* bg_x0,
                                                  const int* bg_x1,
                                                  const float* bg_wx) {
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vone = _mm256_set1_ps(1.0F);
            const __m256 v32767 = _mm256_set1_ps(32767.0F);
            const __m256 vhalf = _mm256_set1_ps(0.5F);
            const __m256i vzero_i = _mm256_setzero_si256();
            const __m256i v32_16 = _mm256_set1_epi16(32);
            const __m256i vnot7 = _mm256_set1_epi32(~7);
            const __m256i valpha255 = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
            const __m256i shuf_lo = _mm256_setr_epi8(
                0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3);
            const __m256i shuf_hi = _mm256_setr_epi8(
                4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);

            const int mask_max_base = mask_w - 8;
            const int bg_max_base = bg_w - 8;
            int x = 0;
            for (; x + 8 <= width; x += 8) {
                __m256 m0, m1;
                if (mask_max_base >= 0) [[likely]] {
                    const int m_base = std::min(mask_x0[x], mask_max_base);
                    const __m256i vbase = _mm256_set1_epi32(m_base);
                    const __m256i off0 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(mask_x0 + x)), vbase);
                    const __m256i off1 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(mask_x1 + x)), vbase);
                    if (_mm256_testz_si256(_mm256_or_si256(off0, off1), vnot7)) [[likely]] {
                        const __m256 mwin = _mm256_loadu_ps(mask_vrow + m_base);
                        m0 = _mm256_permutevar8x32_ps(mwin, off0);
                        m1 = _mm256_permutevar8x32_ps(mwin, off1);
                    } else {
                        gather_mask_pair_avx2(mask_vrow, mask_x0, mask_x1, x, m0, m1);
                    }
                } else {
                    gather_mask_pair_avx2(mask_vrow, mask_x0, mask_x1, x, m0, m1);
                }
                const __m256 mwx = _mm256_loadu_ps(mask_wx + x);
                __m256 alpha = _mm256_fmadd_ps(_mm256_sub_ps(m1, m0), mwx, m0);
                alpha = _mm256_min_ps(_mm256_max_ps(alpha, vzero), vone);

                if (_mm256_movemask_ps(_mm256_cmp_ps(alpha, vone, _CMP_EQ_OQ)) == 0xFF) {
                    const __m256i fg_px =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(fg_px, valpha255));
                    continue;
                }

                __m256i p0_px, p1_px;
                if (bg_max_base >= 0) [[likely]] {
                    const int b_base = std::min(bg_x0[x], bg_max_base);
                    const __m256i vbase = _mm256_set1_epi32(b_base);
                    const __m256i boff0 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_x0 + x)), vbase);
                    const __m256i boff1 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_x1 + x)), vbase);
                    if (_mm256_testz_si256(_mm256_or_si256(boff0, boff1), vnot7)) [[likely]] {
                        const __m256i bwin =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_u8 + b_base));
                        p0_px = _mm256_permutevar8x32_epi32(bwin, boff0);
                        p1_px = _mm256_permutevar8x32_epi32(bwin, boff1);
                    } else {
                        gather_bg_u8_pair_avx2(bg_u8, bg_x0, bg_x1, x, p0_px, p1_px);
                    }
                } else {
                    gather_bg_u8_pair_avx2(bg_u8, bg_x0, bg_x1, x, p0_px, p1_px);
                }

                const __m256i p0_lo = _mm256_slli_epi16(_mm256_unpacklo_epi8(p0_px, vzero_i), 6);
                const __m256i p0_hi = _mm256_slli_epi16(_mm256_unpackhi_epi8(p0_px, vzero_i), 6);
                const __m256i p1_lo = _mm256_slli_epi16(_mm256_unpacklo_epi8(p1_px, vzero_i), 6);
                const __m256i p1_hi = _mm256_slli_epi16(_mm256_unpackhi_epi8(p1_px, vzero_i), 6);

                const __m256 bwx = _mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(bg_wx + x), vzero), vone);
                const __m256i w_i32 = _mm256_cvttps_epi32(_mm256_fmadd_ps(bwx, v32767, vhalf));
                const __m256i w_16 = _mm256_packs_epi32(w_i32, w_i32);
                const __m256i w_lo = _mm256_shuffle_epi8(w_16, shuf_lo);
                const __m256i w_hi = _mm256_shuffle_epi8(w_16, shuf_hi);

                const __m256i bg_lo = _mm256_add_epi16(p0_lo, _mm256_mulhrs_epi16(_mm256_sub_epi16(p1_lo, p0_lo), w_lo));
                const __m256i bg_hi = _mm256_add_epi16(p0_hi, _mm256_mulhrs_epi16(_mm256_sub_epi16(p1_hi, p0_hi), w_hi));

                if (_mm256_movemask_ps(_mm256_cmp_ps(alpha, vzero, _CMP_EQ_OQ)) == 0xFF) {
                    const __m256i lo_u8 = _mm256_srli_epi16(_mm256_add_epi16(bg_lo, v32_16), 6);
                    const __m256i hi_u8 = _mm256_srli_epi16(_mm256_add_epi16(bg_hi, v32_16), 6);
                    const __m256i packed = _mm256_or_si256(_mm256_packus_epi16(lo_u8, hi_u8), valpha255);
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4), packed);
                    continue;
                }

                const __m256i fg_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                const __m256i fg_lo = _mm256_slli_epi16(_mm256_unpacklo_epi8(fg_px, vzero_i), 6);
                const __m256i fg_hi = _mm256_slli_epi16(_mm256_unpackhi_epi8(fg_px, vzero_i), 6);

                const __m256i a_i32 = _mm256_cvttps_epi32(_mm256_fmadd_ps(alpha, v32767, vhalf));
                const __m256i a_16 = _mm256_packs_epi32(a_i32, a_i32);
                const __m256i a_lo = _mm256_shuffle_epi8(a_16, shuf_lo);
                const __m256i a_hi = _mm256_shuffle_epi8(a_16, shuf_hi);

                const __m256i out_lo =
                    _mm256_add_epi16(bg_lo, _mm256_mulhrs_epi16(_mm256_sub_epi16(fg_lo, bg_lo), a_lo));
                const __m256i out_hi =
                    _mm256_add_epi16(bg_hi, _mm256_mulhrs_epi16(_mm256_sub_epi16(fg_hi, bg_hi), a_hi));

                const __m256i lo_u8 = _mm256_srli_epi16(_mm256_add_epi16(out_lo, v32_16), 6);
                const __m256i hi_u8 = _mm256_srli_epi16(_mm256_add_epi16(out_hi, v32_16), 6);
                const __m256i packed = _mm256_or_si256(_mm256_packus_epi16(lo_u8, hi_u8), valpha255);
                _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4), packed);
            }
            for (; x < width; ++x) {
                const float alpha =
                    std::clamp(lerp_f(mask_vrow[mask_x0[x]], mask_vrow[mask_x1[x]], mask_wx[x]), 0.0F, 1.0F);
                const uint32_t p0 = bg_u8[bg_x0[x]];
                const uint32_t p1 = bg_u8[bg_x1[x]];
                const float bwx = bg_wx[x];
                const size_t px = static_cast<size_t>(x) * 4;
                for (int c = 0; c < 3; ++c) {
                    const float c0 = static_cast<float>((p0 >> (c * 8)) & 0xFFu);
                    const float c1 = static_cast<float>((p1 >> (c * 8)) & 0xFFu);
                    const float bc = lerp_f(c0, c1, bwx);
                    out_row[px + c] = float_to_u8(bc + alpha * (static_cast<float>(fg_row[px + c]) - bc));
                }
                out_row[px + 3] = 255;
            }
        }

        void composite_row_from_rgb_avx512(const uint8_t* fg_row,
                                           uint8_t* out_row,
                                           int width,
                                           const float* mask_row0,
                                           const float* mask_row1,
                                           float mask_wy,
                                           int mask_w,
                                           const int* mask_x0,
                                           const int* mask_x1,
                                           const float* mask_wx,
                                           float* mask_vrow,
                                           const float* bg_row0,
                                           const float* bg_row1,
                                           float bg_wy,
                                           int bg_w,
                                           const int* bg_x0,
                                           const int* bg_x1,
                                           const float* bg_wx,
                                           float* bg_r,
                                           float* bg_g,
                                           float* bg_b) {
            vinterp_mask_avx512(mask_row0, mask_row1, mask_wy, mask_w, mask_vrow);
            if (bg_w <= 512) {
                alignas(32) uint32_t bg_u8[512];
                const __m256 vwy256 = _mm256_set1_ps(bg_wy);
                const __m128 vwy128 = _mm_set1_ps(bg_wy);
                const __m256 vhalf256 = _mm256_set1_ps(0.5F);
                const __m128 vhalf128 = _mm_set1_ps(0.5F);
                const __m256 vzero256 = _mm256_setzero_ps();
                const __m256 v255_256 = _mm256_set1_ps(255.0F);
                const __m128i shuf_rgb2rgba = _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
                const __m128i valpha128 = _mm_set1_epi32(static_cast<int>(0xFF000000u));
                __m256 vmin = vzero256;
                __m256 vmax = v255_256;
                __m128 vmin128 = _mm_setzero_ps();
                __m128 vmax128 = _mm_set1_ps(255.0F);
                int i = 0;
                for (; i + 4 <= bg_w; i += 4) {
                    const size_t k = static_cast<size_t>(i) * kRgbChannels;
                    const __m256 a0 = _mm256_loadu_ps(bg_row0 + k);
                    const __m256 b0 = _mm256_loadu_ps(bg_row1 + k);
                    const __m256 v0 = _mm256_fmadd_ps(_mm256_sub_ps(b0, a0), vwy256, a0);
                    const __m128 a1 = _mm_loadu_ps(bg_row0 + k + 8);
                    const __m128 b1 = _mm_loadu_ps(bg_row1 + k + 8);
                    const __m128 v1 = _mm_fmadd_ps(_mm_sub_ps(b1, a1), vwy128, a1);
                    vmin = _mm256_min_ps(vmin, v0);
                    vmax = _mm256_max_ps(vmax, v0);
                    vmin128 = _mm_min_ps(vmin128, v1);
                    vmax128 = _mm_max_ps(vmax128, v1);
                    const __m256i i0 = _mm256_cvttps_epi32(_mm256_add_ps(v0, vhalf256));
                    const __m128i i1 = _mm_cvttps_epi32(_mm_add_ps(v1, vhalf128));
                    const __m128i p01 = _mm_packus_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
                    const __m128i p2 = _mm_packus_epi32(i1, i1);
                    const __m128i bytes = _mm_packus_epi16(p01, p2);
                    const __m128i rgba4 = _mm_or_si128(_mm_shuffle_epi8(bytes, shuf_rgb2rgba), valpha128);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(bg_u8 + i), rgba4);
                }
                const __m256 ok256 = _mm256_and_ps(_mm256_cmp_ps(vmin, vzero256, _CMP_GE_OQ),
                                                   _mm256_cmp_ps(vmax, v255_256, _CMP_LE_OQ));
                const __m128 ok128 = _mm_and_ps(_mm_cmpge_ps(vmin128, _mm_setzero_ps()),
                                                _mm_cmple_ps(vmax128, _mm_set1_ps(255.0F)));
                bool in_range = (_mm256_movemask_ps(ok256) == 0xFF) && (_mm_movemask_ps(ok128) == 0xF);
                for (; i < bg_w; ++i) {
                    const size_t idx = static_cast<size_t>(i) * kRgbChannels;
                    const float r = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                    const float g = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                    const float b = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
                    if (!(r >= 0.0F && r <= 255.0F && g >= 0.0F && g <= 255.0F && b >= 0.0F && b <= 255.0F)) {
                        in_range = false;
                        break;
                    }
                    const uint32_t rq = static_cast<uint32_t>(static_cast<int>(r + 0.5F));
                    const uint32_t gq = static_cast<uint32_t>(static_cast<int>(g + 0.5F));
                    const uint32_t bq = static_cast<uint32_t>(static_cast<int>(b + 0.5F));
                    bg_u8[i] = rq | (gq << 8) | (bq << 16) | 0xFF000000u;
                }
                if (in_range) {
                    composite_blur_q6_avx2(fg_row,
                                           out_row,
                                           width,
                                           mask_vrow,
                                           mask_w,
                                           mask_x0,
                                           mask_x1,
                                           mask_wx,
                                           bg_u8,
                                           bg_w,
                                           bg_x0,
                                           bg_x1,
                                           bg_wx);
                    return;
                }
            }
            for (int i = 0; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * kRgbChannels;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            composite_blend_avx512(fg_row,
                                   out_row,
                                   width,
                                   mask_vrow,
                                   mask_x0,
                                   mask_x1,
                                   mask_wx,
                                   bg_r,
                                   bg_g,
                                   bg_b,
                                   bg_x0,
                                   bg_x1,
                                   bg_wx,
                                   is_identity_axis(width, bg_w, bg_x0, bg_wx));
        }

        void composite_row_from_rgba_avx512(const uint8_t* fg_row,
                                            uint8_t* out_row,
                                            int width,
                                            const float* mask_row0,
                                            const float* mask_row1,
                                            float mask_wy,
                                            int mask_w,
                                            const int* mask_x0,
                                            const int* mask_x1,
                                            const float* mask_wx,
                                            float* mask_vrow,
                                            const uint8_t* bg_row0,
                                            const uint8_t* bg_row1,
                                            float bg_wy,
                                            int bg_w,
                                            const int* bg_x0,
                                            const int* bg_x1,
                                            const float* bg_wx,
                                            float* bg_r,
                                            float* bg_g,
                                            float* bg_b) {
            vinterp_mask_avx512(mask_row0, mask_row1, mask_wy, mask_w, mask_vrow);
            const bool bg_id = is_identity_axis(width, bg_w, bg_x0, bg_wx);
            if (bg_id && (bg_wy == 0.0F || bg_row0 == bg_row1)) {
                composite_replace_identity_avx2(
                    fg_row, bg_row0, out_row, width, mask_vrow, mask_w, mask_x0, mask_x1, mask_wx);
                return;
            }
            const __m512 vwy = _mm512_set1_ps(bg_wy);
            const __m512i vmask8 = _mm512_set1_epi32(0xFF);
            int i = 0;
            for (; i + 16 <= bg_w; i += 16) {
                const __m512i p0 = _mm512_loadu_si512(bg_row0 + static_cast<size_t>(i) * 4);
                const __m512i p1 = _mm512_loadu_si512(bg_row1 + static_cast<size_t>(i) * 4);
                const __m512 r0 = _mm512_cvtepi32_ps(_mm512_and_si512(p0, vmask8));
                const __m512 r1 = _mm512_cvtepi32_ps(_mm512_and_si512(p1, vmask8));
                _mm512_storeu_ps(bg_r + i, _mm512_fmadd_ps(_mm512_sub_ps(r1, r0), vwy, r0));
                const __m512 g0 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(p0, 8), vmask8));
                const __m512 g1 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(p1, 8), vmask8));
                _mm512_storeu_ps(bg_g + i, _mm512_fmadd_ps(_mm512_sub_ps(g1, g0), vwy, g0));
                const __m512 b0 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(p0, 16), vmask8));
                const __m512 b1 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(p1, 16), vmask8));
                _mm512_storeu_ps(bg_b + i, _mm512_fmadd_ps(_mm512_sub_ps(b1, b0), vwy, b0));
            }
            for (; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * 4;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            composite_blend_avx512(fg_row,
                                   out_row,
                                   width,
                                   mask_vrow,
                                   mask_x0,
                                   mask_x1,
                                   mask_wx,
                                   bg_r,
                                   bg_g,
                                   bg_b,
                                   bg_x0,
                                   bg_x1,
                                   bg_wx,
                                   bg_id);
        }

        void resize_rgba_to_planar_chw_avx512(const uint8_t* rgba,
                                              int stride,
                                              const int* x0,
                                              const int* x1,
                                              const float* wx,
                                              int dst_w,
                                              const int* y0,
                                              const int* y1,
                                              const float* wy,
                                              int dst_h,
                                              float* dst_chw) {
            const __m512 vscale = _mm512_set1_ps(kNormScale);
            const __m512 vneg_one = _mm512_set1_ps(-1.0F);
            const __m512i vmask8 = _mm512_set1_epi32(0xFF);
            const size_t row_stride = static_cast<size_t>(stride);
            const size_t plane = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
            float* dst_r = dst_chw;
            float* dst_g = dst_chw + plane;
            float* dst_b = dst_chw + 2 * plane;

            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                const __m512 vwy = _mm512_set1_ps(fwy);
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                int x = 0;
                for (; x + 16 <= dst_w; x += 16) {
                    alignas(64) uint32_t p00[16], p01[16], p10[16], p11[16];
                    for (int k = 0; k < 16; ++k) {
                        const size_t i0 = static_cast<size_t>(x0[x + k]) * 4;
                        const size_t i1 = static_cast<size_t>(x1[x + k]) * 4;
                        std::memcpy(&p00[k], r0 + i0, 4);
                        std::memcpy(&p01[k], r0 + i1, 4);
                        std::memcpy(&p10[k], r1 + i0, 4);
                        std::memcpy(&p11[k], r1 + i1, 4);
                    }
                    const __m512i v00 = _mm512_load_si512(p00);
                    const __m512i v01 = _mm512_load_si512(p01);
                    const __m512i v10 = _mm512_load_si512(p10);
                    const __m512i v11 = _mm512_load_si512(p11);
                    const __m512 vwx = _mm512_loadu_ps(wx + x);

                    auto interp_ch = [&](int shift) -> __m512 {
                        const __m512 c00 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v00, shift), vmask8));
                        const __m512 c01 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v01, shift), vmask8));
                        const __m512 c10 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v10, shift), vmask8));
                        const __m512 c11 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(v11, shift), vmask8));
                        const __m512 top = _mm512_fmadd_ps(_mm512_sub_ps(c01, c00), vwx, c00);
                        const __m512 bot = _mm512_fmadd_ps(_mm512_sub_ps(c11, c10), vwx, c10);
                        return _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_sub_ps(bot, top), vwy, top), vscale, vneg_one);
                    };

                    _mm512_storeu_ps(dst_r + row_off + static_cast<size_t>(x), interp_ch(0));
                    _mm512_storeu_ps(dst_g + row_off + static_cast<size_t>(x), interp_ch(8));
                    _mm512_storeu_ps(dst_b + row_off + static_cast<size_t>(x), interp_ch(16));
                }
                for (; x < dst_w; ++x) {
                    const size_t i0 = static_cast<size_t>(x0[x]) * 4;
                    const size_t i1 = static_cast<size_t>(x1[x]) * 4;
                    const float fwx = wx[x];
                    const float tr = lerp_f(r0[i0 + 0], r0[i1 + 0], fwx);
                    const float br = lerp_f(r1[i0 + 0], r1[i1 + 0], fwx);
                    const float tg = lerp_f(r0[i0 + 1], r0[i1 + 1], fwx);
                    const float bg = lerp_f(r1[i0 + 1], r1[i1 + 1], fwx);
                    const float tb = lerp_f(r0[i0 + 2], r0[i1 + 2], fwx);
                    const float bb = lerp_f(r1[i0 + 2], r1[i1 + 2], fwx);
                    dst_r[row_off + static_cast<size_t>(x)] = lerp_f(tr, br, fwy) * kNormScale - 1.0F;
                    dst_g[row_off + static_cast<size_t>(x)] = lerp_f(tg, bg, fwy) * kNormScale - 1.0F;
                    dst_b[row_off + static_cast<size_t>(x)] = lerp_f(tb, bb, fwy) * kNormScale - 1.0F;
                }
            }
        }

        // Cache-tiled, register-blocked 8x32 AVX-512F SGEMM ([Cout, Cin] x [Cin, Spatial]).
        // Uses 16 ZMM accumulators + 2 ZMM inputs + 1 ZMM broadcast = 19 of 32 ZMM registers (zero spills).
        void conv1x1_nchw_avx512(const float* input,
                                 const float* weights,
                                 const float* bias,
                                 float* output,
                                 int cin,
                                 int cout,
                                 int spatial,
                                 FusedActivation act) {
            const size_t s_count = static_cast<size_t>(spatial);
            const size_t cin_sz = static_cast<size_t>(cin);

            // Fast vectorized dot-product path for spatial == 1 (SE-blocks).
            if (spatial == 1) {
                int oc = 0;
                for (; oc + 4 <= cout; oc += 4) {
                    const float* w0 = weights + static_cast<size_t>(oc + 0) * cin_sz;
                    const float* w1 = weights + static_cast<size_t>(oc + 1) * cin_sz;
                    const float* w2 = weights + static_cast<size_t>(oc + 2) * cin_sz;
                    const float* w3 = weights + static_cast<size_t>(oc + 3) * cin_sz;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    int ic = 0;
                    for (; ic + 16 <= cin; ic += 16) {
                        const __m512 xv = _mm512_loadu_ps(input + ic);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + ic), xv, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w1 + ic), xv, a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(w2 + ic), xv, a2);
                        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(w3 + ic), xv, a3);
                    }
                    float s0 = _mm512_reduce_add_ps(a0) + (bias ? bias[oc + 0] : 0.0F);
                    float s1 = _mm512_reduce_add_ps(a1) + (bias ? bias[oc + 1] : 0.0F);
                    float s2 = _mm512_reduce_add_ps(a2) + (bias ? bias[oc + 2] : 0.0F);
                    float s3 = _mm512_reduce_add_ps(a3) + (bias ? bias[oc + 3] : 0.0F);
                    for (; ic < cin; ++ic) {
                        const float x = input[ic];
                        s0 += w0[ic] * x;
                        s1 += w1[ic] * x;
                        s2 += w2[ic] * x;
                        s3 += w3[ic] * x;
                    }
                    output[oc + 0] = apply_activation_scalar(s0, act);
                    output[oc + 1] = apply_activation_scalar(s1, act);
                    output[oc + 2] = apply_activation_scalar(s2, act);
                    output[oc + 3] = apply_activation_scalar(s3, act);
                }
                for (; oc < cout; ++oc) {
                    const float* w0 = weights + static_cast<size_t>(oc) * cin_sz;
                    __m512 a0 = _mm512_setzero_ps();
                    int ic = 0;
                    for (; ic + 16 <= cin; ic += 16)
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w0 + ic), _mm512_loadu_ps(input + ic), a0);
                    float s0 = _mm512_reduce_add_ps(a0) + (bias ? bias[oc] : 0.0F);
                    for (; ic < cin; ++ic) s0 += w0[ic] * input[ic];
                    output[oc] = apply_activation_scalar(s0, act);
                }
                return;
            }

            size_t s = 0;
            for (; s + 32 <= s_count; s += 32) {
                int oc = 0;
                for (; oc + 8 <= cout; oc += 8) {
                    const float* w0 = weights + static_cast<size_t>(oc + 0) * cin_sz;
                    const float* w1 = weights + static_cast<size_t>(oc + 1) * cin_sz;
                    const float* w2 = weights + static_cast<size_t>(oc + 2) * cin_sz;
                    const float* w3 = weights + static_cast<size_t>(oc + 3) * cin_sz;
                    const float* w4 = weights + static_cast<size_t>(oc + 4) * cin_sz;
                    const float* w5 = weights + static_cast<size_t>(oc + 5) * cin_sz;
                    const float* w6 = weights + static_cast<size_t>(oc + 6) * cin_sz;
                    const float* w7 = weights + static_cast<size_t>(oc + 7) * cin_sz;
                    __m512 a00 = _mm512_set1_ps(bias ? bias[oc + 0] : 0.0F), a01 = a00;
                    __m512 a10 = _mm512_set1_ps(bias ? bias[oc + 1] : 0.0F), a11 = a10;
                    __m512 a20 = _mm512_set1_ps(bias ? bias[oc + 2] : 0.0F), a21 = a20;
                    __m512 a30 = _mm512_set1_ps(bias ? bias[oc + 3] : 0.0F), a31 = a30;
                    __m512 a40 = _mm512_set1_ps(bias ? bias[oc + 4] : 0.0F), a41 = a40;
                    __m512 a50 = _mm512_set1_ps(bias ? bias[oc + 5] : 0.0F), a51 = a50;
                    __m512 a60 = _mm512_set1_ps(bias ? bias[oc + 6] : 0.0F), a61 = a60;
                    __m512 a70 = _mm512_set1_ps(bias ? bias[oc + 7] : 0.0F), a71 = a70;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        const __m512 x0 = _mm512_loadu_ps(in_ptr);
                        const __m512 x1 = _mm512_loadu_ps(in_ptr + 16);
                        __m512 vw = _mm512_set1_ps(w0[ic]);
                        a00 = _mm512_fmadd_ps(vw, x0, a00);
                        a01 = _mm512_fmadd_ps(vw, x1, a01);
                        vw = _mm512_set1_ps(w1[ic]);
                        a10 = _mm512_fmadd_ps(vw, x0, a10);
                        a11 = _mm512_fmadd_ps(vw, x1, a11);
                        vw = _mm512_set1_ps(w2[ic]);
                        a20 = _mm512_fmadd_ps(vw, x0, a20);
                        a21 = _mm512_fmadd_ps(vw, x1, a21);
                        vw = _mm512_set1_ps(w3[ic]);
                        a30 = _mm512_fmadd_ps(vw, x0, a30);
                        a31 = _mm512_fmadd_ps(vw, x1, a31);
                        vw = _mm512_set1_ps(w4[ic]);
                        a40 = _mm512_fmadd_ps(vw, x0, a40);
                        a41 = _mm512_fmadd_ps(vw, x1, a41);
                        vw = _mm512_set1_ps(w5[ic]);
                        a50 = _mm512_fmadd_ps(vw, x0, a50);
                        a51 = _mm512_fmadd_ps(vw, x1, a51);
                        vw = _mm512_set1_ps(w6[ic]);
                        a60 = _mm512_fmadd_ps(vw, x0, a60);
                        a61 = _mm512_fmadd_ps(vw, x1, a61);
                        vw = _mm512_set1_ps(w7[ic]);
                        a70 = _mm512_fmadd_ps(vw, x0, a70);
                        a71 = _mm512_fmadd_ps(vw, x1, a71);
                    }
                    float* o0 = output + static_cast<size_t>(oc + 0) * s_count + s;
                    float* o1 = output + static_cast<size_t>(oc + 1) * s_count + s;
                    float* o2 = output + static_cast<size_t>(oc + 2) * s_count + s;
                    float* o3 = output + static_cast<size_t>(oc + 3) * s_count + s;
                    float* o4 = output + static_cast<size_t>(oc + 4) * s_count + s;
                    float* o5 = output + static_cast<size_t>(oc + 5) * s_count + s;
                    float* o6 = output + static_cast<size_t>(oc + 6) * s_count + s;
                    float* o7 = output + static_cast<size_t>(oc + 7) * s_count + s;
                    _mm512_storeu_ps(o0, apply_act_avx512(a00, act));
                    _mm512_storeu_ps(o0 + 16, apply_act_avx512(a01, act));
                    _mm512_storeu_ps(o1, apply_act_avx512(a10, act));
                    _mm512_storeu_ps(o1 + 16, apply_act_avx512(a11, act));
                    _mm512_storeu_ps(o2, apply_act_avx512(a20, act));
                    _mm512_storeu_ps(o2 + 16, apply_act_avx512(a21, act));
                    _mm512_storeu_ps(o3, apply_act_avx512(a30, act));
                    _mm512_storeu_ps(o3 + 16, apply_act_avx512(a31, act));
                    _mm512_storeu_ps(o4, apply_act_avx512(a40, act));
                    _mm512_storeu_ps(o4 + 16, apply_act_avx512(a41, act));
                    _mm512_storeu_ps(o5, apply_act_avx512(a50, act));
                    _mm512_storeu_ps(o5 + 16, apply_act_avx512(a51, act));
                    _mm512_storeu_ps(o6, apply_act_avx512(a60, act));
                    _mm512_storeu_ps(o6 + 16, apply_act_avx512(a61, act));
                    _mm512_storeu_ps(o7, apply_act_avx512(a70, act));
                    _mm512_storeu_ps(o7 + 16, apply_act_avx512(a71, act));
                }
                for (; oc < cout; ++oc) {
                    const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                    __m512 a0 = _mm512_set1_ps(bias ? bias[oc] : 0.0F), a1 = a0;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        const __m512 vw = _mm512_set1_ps(w_row[ic]);
                        a0 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(in_ptr), a0);
                        a1 = _mm512_fmadd_ps(vw, _mm512_loadu_ps(in_ptr + 16), a1);
                    }
                    float* o = output + static_cast<size_t>(oc) * s_count + s;
                    _mm512_storeu_ps(o, apply_act_avx512(a0, act));
                    _mm512_storeu_ps(o + 16, apply_act_avx512(a1, act));
                }
            }
            for (; s + 16 <= s_count; s += 16) {
                int oc = 0;
                for (; oc + 4 <= cout; oc += 4) {
                    const float* w0 = weights + static_cast<size_t>(oc + 0) * cin_sz;
                    const float* w1 = weights + static_cast<size_t>(oc + 1) * cin_sz;
                    const float* w2 = weights + static_cast<size_t>(oc + 2) * cin_sz;
                    const float* w3 = weights + static_cast<size_t>(oc + 3) * cin_sz;
                    __m512 a0 = _mm512_set1_ps(bias ? bias[oc + 0] : 0.0F);
                    __m512 a1 = _mm512_set1_ps(bias ? bias[oc + 1] : 0.0F);
                    __m512 a2 = _mm512_set1_ps(bias ? bias[oc + 2] : 0.0F);
                    __m512 a3 = _mm512_set1_ps(bias ? bias[oc + 3] : 0.0F);
                    for (int ic = 0; ic < cin; ++ic) {
                        const __m512 x0 = _mm512_loadu_ps(input + static_cast<size_t>(ic) * s_count + s);
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(w0[ic]), x0, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(w1[ic]), x0, a1);
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(w2[ic]), x0, a2);
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(w3[ic]), x0, a3);
                    }
                    _mm512_storeu_ps(output + static_cast<size_t>(oc + 0) * s_count + s, apply_act_avx512(a0, act));
                    _mm512_storeu_ps(output + static_cast<size_t>(oc + 1) * s_count + s, apply_act_avx512(a1, act));
                    _mm512_storeu_ps(output + static_cast<size_t>(oc + 2) * s_count + s, apply_act_avx512(a2, act));
                    _mm512_storeu_ps(output + static_cast<size_t>(oc + 3) * s_count + s, apply_act_avx512(a3, act));
                }
                for (; oc < cout; ++oc) {
                    const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                    __m512 acc = _mm512_set1_ps(bias ? bias[oc] : 0.0F);
                    for (int ic = 0; ic < cin; ++ic) {
                        acc = _mm512_fmadd_ps(_mm512_set1_ps(w_row[ic]),
                                              _mm512_loadu_ps(input + static_cast<size_t>(ic) * s_count + s),
                                              acc);
                    }
                    _mm512_storeu_ps(output + static_cast<size_t>(oc) * s_count + s, apply_act_avx512(acc, act));
                }
            }
            for (; s + 8 <= s_count; s += 8) {
                for (int oc = 0; oc < cout; ++oc) {
                    const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                    __m256 acc = _mm256_set1_ps(bias ? bias[oc] : 0.0F);
                    for (int ic = 0; ic < cin; ++ic) {
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(w_row[ic]),
                                              _mm256_loadu_ps(input + static_cast<size_t>(ic) * s_count + s),
                                              acc);
                    }
                    _mm256_storeu_ps(output + static_cast<size_t>(oc) * s_count + s, apply_act_avx2(acc, act));
                }
            }
            for (; s < s_count; ++s) {
                for (int oc = 0; oc < cout; ++oc) {
                    const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                    float acc = bias ? bias[oc] : 0.0F;
                    for (int ic = 0; ic < cin; ++ic) acc += w_row[ic] * input[static_cast<size_t>(ic) * s_count + s];
                    output[static_cast<size_t>(oc) * s_count + s] = apply_activation_scalar(acc, act);
                }
            }
        }

        // Loads 16 stride-2 elements [p[0], p[2], ..., p[30]] using two 512-bit loads + single vpermt2ps.
        inline __m512 load_stride2_avx512(const float* p) noexcept {
            const __m512i idx = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            return _mm512_permutex2var_ps(_mm512_loadu_ps(p), idx, _mm512_loadu_ps(p + 16));
        }

        inline __m256 load_stride2_avx2(const float* p) noexcept {
            const __m256 v0 = _mm256_loadu_ps(p);
            const __m256 v1 = _mm256_loadu_ps(p + 8);
            const __m256 ev = _mm256_shuffle_ps(v0, v1, 0x88);
            return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(ev), 0xD8));
        }

        inline void fill_padded_row(float* dst, const float* src, int in_w, int pad_l, int need_len) noexcept {
            for (int i = 0; i < pad_l; ++i) dst[i] = 0.0F;
            std::memcpy(dst + pad_l, src, static_cast<size_t>(in_w) * sizeof(float));
            const int tail = pad_l + in_w;
            if (tail < need_len)
                std::memset(dst + tail, 0, static_cast<size_t>(need_len - tail) * sizeof(float));
        }

        inline void fill_deinterleaved_row_avx512(float* ev,
                                                  float* od,
                                                  float* tmp,
                                                  const float* src,
                                                  int in_w,
                                                  int pad_l,
                                                  int need_half) noexcept {
            const int half_aligned = (need_half + 15) & ~15;
            fill_padded_row(tmp, src, in_w, pad_l, half_aligned * 2);
            const __m512i idx_ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
            const __m512i idx_od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
            for (int i = 0; i < half_aligned; i += 16) {
                const __m512 v0 = _mm512_loadu_ps(tmp + i * 2);
                const __m512 v1 = _mm512_loadu_ps(tmp + i * 2 + 16);
                _mm512_storeu_ps(ev + i, _mm512_permutex2var_ps(v0, idx_ev, v1));
                _mm512_storeu_ps(od + i, _mm512_permutex2var_ps(v0, idx_od, v1));
            }
        }

        void conv3x3_s2_nchw_avx512(const float* input,
                                    const float* weights,
                                    const float* bias,
                                    float* output,
                                    int cin,
                                    int cout,
                                    int in_h,
                                    int in_w,
                                    int out_h,
                                    int out_w,
                                    int pad_t,
                                    int pad_l,
                                    FusedActivation act) {
            const size_t in_plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
            const size_t out_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);

            // Fast path: deinterleave each input row once and reuse across all output channels (4 oc at a time).
            if (cin > 0 && cin <= 4 && in_w > 0 && out_w > 0 && in_w <= 256 && out_w <= 256 && pad_l >= 0 &&
                pad_l <= 4 && (out_w - 1) * 2 + 3 <= 272) {
                alignas(64) float zero_half[160]{};
                alignas(64) float ev_buf[4][3][160];
                alignas(64) float od_buf[4][3][160];
                alignas(64) float tmp_row[320];
                int cached_iy[3] = {-1, -1, -1};
                const int need_half = ((out_w - 1) * 2 + 4) / 2 + 16;

                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy * 2 - pad_t;
                    const float* ev_ptrs[4][3];
                    const float* od_ptrs[4][3];
                    for (int ky = 0; ky < 3; ++ky) {
                        const int iy = iy_base + ky;
                        if (iy < 0 || iy >= in_h) {
                            for (int ic = 0; ic < cin; ++ic) {
                                ev_ptrs[ic][ky] = zero_half;
                                od_ptrs[ic][ky] = zero_half;
                            }
                        } else {
                            const int slot = iy % 3;
                            if (cached_iy[slot] != iy) {
                                for (int ic = 0; ic < cin; ++ic) {
                                    const float* src = input + static_cast<size_t>(ic) * in_plane +
                                                       static_cast<size_t>(iy) * static_cast<size_t>(in_w);
                                    fill_deinterleaved_row_avx512(
                                        ev_buf[ic][slot], od_buf[ic][slot], tmp_row, src, in_w, pad_l, need_half);
                                }
                                cached_iy[slot] = iy;
                            }
                            for (int ic = 0; ic < cin; ++ic) {
                                ev_ptrs[ic][ky] = ev_buf[ic][slot];
                                od_ptrs[ic][ky] = od_buf[ic][slot];
                            }
                        }
                    }

                    int oc = 0;
                    for (; oc + 4 <= cout; oc += 4) {
                        const float* w0 = weights + static_cast<size_t>(oc + 0) * static_cast<size_t>(cin) * 9;
                        const float* w1 = weights + static_cast<size_t>(oc + 1) * static_cast<size_t>(cin) * 9;
                        const float* w2 = weights + static_cast<size_t>(oc + 2) * static_cast<size_t>(cin) * 9;
                        const float* w3 = weights + static_cast<size_t>(oc + 3) * static_cast<size_t>(cin) * 9;
                        float* o0 = output + static_cast<size_t>(oc + 0) * out_plane +
                                    static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        float* o1 = output + static_cast<size_t>(oc + 1) * out_plane +
                                    static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        float* o2 = output + static_cast<size_t>(oc + 2) * out_plane +
                                    static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        float* o3 = output + static_cast<size_t>(oc + 3) * out_plane +
                                    static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        const __m512 vb0 = _mm512_set1_ps(bias ? bias[oc + 0] : 0.0F);
                        const __m512 vb1 = _mm512_set1_ps(bias ? bias[oc + 1] : 0.0F);
                        const __m512 vb2 = _mm512_set1_ps(bias ? bias[oc + 2] : 0.0F);
                        const __m512 vb3 = _mm512_set1_ps(bias ? bias[oc + 3] : 0.0F);
                        int ox = 0;
                        for (; ox + 16 <= out_w; ox += 16) {
                            __m512 a0 = vb0, a1 = vb1, a2 = vb2, a3 = vb3;
                            for (int ic = 0; ic < cin; ++ic) {
                                const size_t woff = static_cast<size_t>(ic) * 9;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const __m512 e0 = _mm512_loadu_ps(ev_ptrs[ic][ky] + ox);
                                    const __m512 od0 = _mm512_loadu_ps(od_ptrs[ic][ky] + ox);
                                    const __m512 e1 = _mm512_loadu_ps(ev_ptrs[ic][ky] + ox + 1);
                                    const size_t k = woff + static_cast<size_t>(ky) * 3;
                                    a0 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w0[k + 0]), a0);
                                    a1 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w1[k + 0]), a1);
                                    a2 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w2[k + 0]), a2);
                                    a3 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w3[k + 0]), a3);
                                    a0 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w0[k + 1]), a0);
                                    a1 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w1[k + 1]), a1);
                                    a2 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w2[k + 1]), a2);
                                    a3 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w3[k + 1]), a3);
                                    a0 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w0[k + 2]), a0);
                                    a1 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w1[k + 2]), a1);
                                    a2 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w2[k + 2]), a2);
                                    a3 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w3[k + 2]), a3);
                                }
                            }
                            _mm512_storeu_ps(o0 + ox, apply_act_avx512(a0, act));
                            _mm512_storeu_ps(o1 + ox, apply_act_avx512(a1, act));
                            _mm512_storeu_ps(o2 + ox, apply_act_avx512(a2, act));
                            _mm512_storeu_ps(o3 + ox, apply_act_avx512(a3, act));
                        }
                        if (ox < out_w) {
                            const __mmask16 mask = static_cast<__mmask16>((1u << (out_w - ox)) - 1u);
                            __m512 a0 = vb0, a1 = vb1, a2 = vb2, a3 = vb3;
                            for (int ic = 0; ic < cin; ++ic) {
                                const size_t woff = static_cast<size_t>(ic) * 9;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const __m512 e0 = _mm512_loadu_ps(ev_ptrs[ic][ky] + ox);
                                    const __m512 od0 = _mm512_loadu_ps(od_ptrs[ic][ky] + ox);
                                    const __m512 e1 = _mm512_loadu_ps(ev_ptrs[ic][ky] + ox + 1);
                                    const size_t k = woff + static_cast<size_t>(ky) * 3;
                                    a0 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w0[k + 0]), a0);
                                    a1 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w1[k + 0]), a1);
                                    a2 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w2[k + 0]), a2);
                                    a3 = _mm512_fmadd_ps(e0, _mm512_set1_ps(w3[k + 0]), a3);
                                    a0 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w0[k + 1]), a0);
                                    a1 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w1[k + 1]), a1);
                                    a2 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w2[k + 1]), a2);
                                    a3 = _mm512_fmadd_ps(od0, _mm512_set1_ps(w3[k + 1]), a3);
                                    a0 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w0[k + 2]), a0);
                                    a1 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w1[k + 2]), a1);
                                    a2 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w2[k + 2]), a2);
                                    a3 = _mm512_fmadd_ps(e1, _mm512_set1_ps(w3[k + 2]), a3);
                                }
                            }
                            _mm512_mask_storeu_ps(o0 + ox, mask, apply_act_avx512(a0, act));
                            _mm512_mask_storeu_ps(o1 + ox, mask, apply_act_avx512(a1, act));
                            _mm512_mask_storeu_ps(o2 + ox, mask, apply_act_avx512(a2, act));
                            _mm512_mask_storeu_ps(o3 + ox, mask, apply_act_avx512(a3, act));
                        }
                    }
                    for (; oc < cout; ++oc) {
                        const float* w0 = weights + static_cast<size_t>(oc) * static_cast<size_t>(cin) * 9;
                        float* o0 = output + static_cast<size_t>(oc) * out_plane +
                                    static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        const __m512 vb0 = _mm512_set1_ps(bias ? bias[oc] : 0.0F);
                        int ox = 0;
                        for (; ox + 16 <= out_w; ox += 16) {
                            __m512 a0 = vb0;
                            for (int ic = 0; ic < cin; ++ic) {
                                const size_t woff = static_cast<size_t>(ic) * 9;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const size_t k = woff + static_cast<size_t>(ky) * 3;
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev_ptrs[ic][ky] + ox), _mm512_set1_ps(w0[k + 0]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od_ptrs[ic][ky] + ox), _mm512_set1_ps(w0[k + 1]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev_ptrs[ic][ky] + ox + 1), _mm512_set1_ps(w0[k + 2]), a0);
                                }
                            }
                            _mm512_storeu_ps(o0 + ox, apply_act_avx512(a0, act));
                        }
                        if (ox < out_w) {
                            const __mmask16 mask = static_cast<__mmask16>((1u << (out_w - ox)) - 1u);
                            __m512 a0 = vb0;
                            for (int ic = 0; ic < cin; ++ic) {
                                const size_t woff = static_cast<size_t>(ic) * 9;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const size_t k = woff + static_cast<size_t>(ky) * 3;
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev_ptrs[ic][ky] + ox), _mm512_set1_ps(w0[k + 0]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od_ptrs[ic][ky] + ox), _mm512_set1_ps(w0[k + 1]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev_ptrs[ic][ky] + ox + 1), _mm512_set1_ps(w0[k + 2]), a0);
                                }
                            }
                            _mm512_mask_storeu_ps(o0 + ox, mask, apply_act_avx512(a0, act));
                        }
                    }
                }
                return;
            }

            const int x_safe_beg = std::clamp((pad_l + 1) / 2, 0, out_w);
            const int x_safe_end = std::max(x_safe_beg, std::min(out_w, (in_w - 2 + pad_l) / 2));

            for (int oc = 0; oc < cout; ++oc) {
                const float b = bias ? bias[oc] : 0.0F;
                const __m512 vb = _mm512_set1_ps(b);
                const __m256 vb2 = _mm256_set1_ps(b);
                float* out_c = output + static_cast<size_t>(oc) * out_plane;
                const float* w_oc = weights + static_cast<size_t>(oc) * static_cast<size_t>(cin) * 9;
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy * 2 - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    auto scalar_px = [&](int ox) {
                        const int ix_base = ox * 2 - pad_l;
                        float acc = b;
                        for (int ic = 0; ic < cin; ++ic) {
                            const float* in_ic = input + static_cast<size_t>(ic) * in_plane;
                            const float* w_k = w_oc + static_cast<size_t>(ic) * 9;
                            for (int ky = 0; ky < 3; ++ky) {
                                const int iy = iy_base + ky;
                                if (iy < 0 || iy >= in_h)
                                    continue;
                                const float* in_row = in_ic + static_cast<size_t>(iy) * static_cast<size_t>(in_w);
                                for (int kx = 0; kx < 3; ++kx) {
                                    const int ix = ix_base + kx;
                                    if (ix >= 0 && ix < in_w)
                                        acc += in_row[ix] * w_k[ky * 3 + kx];
                                }
                            }
                        }
                        out_row[ox] = apply_activation_scalar(acc, act);
                    };

                    if (iy_base < 0 || iy_base + 2 >= in_h) {
                        for (int ox = 0; ox < out_w; ++ox) scalar_px(ox);
                        continue;
                    }
                    for (int ox = 0; ox < x_safe_beg; ++ox) scalar_px(ox);
                    int ox = x_safe_beg;
                    for (; ox + 32 <= x_safe_end; ox += 32) {
                        __m512 acc0 = vb;
                        __m512 acc1 = vb;
                        const int ix_base0 = ox * 2 - pad_l;
                        const int ix_base1 = (ox + 16) * 2 - pad_l;
                        for (int ic = 0; ic < cin; ++ic) {
                            const float* in_ic = input + static_cast<size_t>(ic) * in_plane;
                            const float* w_k = w_oc + static_cast<size_t>(ic) * 9;
                            for (int ky = 0; ky < 3; ++ky) {
                                const float* r0 =
                                    in_ic + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base0;
                                const float* r1 =
                                    in_ic + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base1;
                                const __m512 wk0 = _mm512_set1_ps(w_k[ky * 3 + 0]);
                                const __m512 wk1 = _mm512_set1_ps(w_k[ky * 3 + 1]);
                                const __m512 wk2 = _mm512_set1_ps(w_k[ky * 3 + 2]);
                                acc0 = _mm512_fmadd_ps(load_stride2_avx512(r0 + 0), wk0, acc0);
                                acc1 = _mm512_fmadd_ps(load_stride2_avx512(r1 + 0), wk0, acc1);
                                acc0 = _mm512_fmadd_ps(load_stride2_avx512(r0 + 1), wk1, acc0);
                                acc1 = _mm512_fmadd_ps(load_stride2_avx512(r1 + 1), wk1, acc1);
                                acc0 = _mm512_fmadd_ps(load_stride2_avx512(r0 + 2), wk2, acc0);
                                acc1 = _mm512_fmadd_ps(load_stride2_avx512(r1 + 2), wk2, acc1);
                            }
                        }
                        _mm512_storeu_ps(out_row + ox, apply_act_avx512(acc0, act));
                        _mm512_storeu_ps(out_row + ox + 16, apply_act_avx512(acc1, act));
                    }
                    for (; ox + 16 <= x_safe_end; ox += 16) {
                        __m512 acc = vb;
                        const int ix_base = ox * 2 - pad_l;
                        for (int ic = 0; ic < cin; ++ic) {
                            const float* in_ic = input + static_cast<size_t>(ic) * in_plane;
                            const float* w_k = w_oc + static_cast<size_t>(ic) * 9;
                            for (int ky = 0; ky < 3; ++ky) {
                                const float* r =
                                    in_ic + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base;
                                acc = _mm512_fmadd_ps(load_stride2_avx512(r + 0), _mm512_set1_ps(w_k[ky * 3 + 0]), acc);
                                acc = _mm512_fmadd_ps(load_stride2_avx512(r + 1), _mm512_set1_ps(w_k[ky * 3 + 1]), acc);
                                acc = _mm512_fmadd_ps(load_stride2_avx512(r + 2), _mm512_set1_ps(w_k[ky * 3 + 2]), acc);
                            }
                        }
                        _mm512_storeu_ps(out_row + ox, apply_act_avx512(acc, act));
                    }
                    for (; ox + 8 <= x_safe_end; ox += 8) {
                        __m256 acc = vb2;
                        const int ix_base = ox * 2 - pad_l;
                        for (int ic = 0; ic < cin; ++ic) {
                            const float* in_ic = input + static_cast<size_t>(ic) * in_plane;
                            const float* w_k = w_oc + static_cast<size_t>(ic) * 9;
                            for (int ky = 0; ky < 3; ++ky) {
                                const float* r =
                                    in_ic + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base;
                                acc = _mm256_fmadd_ps(load_stride2_avx2(r + 0), _mm256_set1_ps(w_k[ky * 3 + 0]), acc);
                                acc = _mm256_fmadd_ps(load_stride2_avx2(r + 1), _mm256_set1_ps(w_k[ky * 3 + 1]), acc);
                                acc = _mm256_fmadd_ps(load_stride2_avx2(r + 2), _mm256_set1_ps(w_k[ky * 3 + 2]), acc);
                            }
                        }
                        _mm256_storeu_ps(out_row + ox, apply_act_avx2(acc, act));
                    }
                    for (; ox < out_w; ++ox) scalar_px(ox);
                }
            }
        }

        void depthwise_conv_nchw_avx512(const float* input,
                                        const float* weights,
                                        const float* bias,
                                        float* output,
                                        int channels,
                                        int in_h,
                                        int in_w,
                                        int out_h,
                                        int out_w,
                                        int kh,
                                        int kw,
                                        int sh,
                                        int sw,
                                        int pad_t,
                                        int pad_l,
                                        FusedActivation act) {
            const size_t in_plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
            const size_t out_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
            const size_t k_plane = static_cast<size_t>(kh) * static_cast<size_t>(kw);

            // Fast zero-padded rolling-row paths for 3x3 and 5x5 (stride 1 and stride 2), eliminating scalar borders.
            const bool can_pad_s1 = sh == 1 && sw == 1 && (kh == 3 || kh == 5) && kw == kh && in_w > 0 && out_w > 0 &&
                                    in_w <= 256 && out_w <= 256 && pad_l >= 0 && pad_l <= 4 &&
                                    out_w + kw + 16 <= 288;
            if (can_pad_s1) {
                alignas(64) float zero_row[288]{};
                alignas(64) float pad_rows[5][288];
                const int need_len = std::max(pad_l + in_w, out_w + kw - 1) + 16;

                if (kh == 3) {
                    for (int c = 0; c < channels; ++c) {
                        const float* in_c = input + static_cast<size_t>(c) * in_plane;
                        const float* w = weights + static_cast<size_t>(c) * 9;
                        float* out_c = output + static_cast<size_t>(c) * out_plane;
                        const float b = bias ? bias[c] : 0.0F;
                        const __m512 vb = _mm512_set1_ps(b);
                        const __m512 w0 = _mm512_set1_ps(w[0]), w1 = _mm512_set1_ps(w[1]), w2 = _mm512_set1_ps(w[2]);
                        const __m512 w3 = _mm512_set1_ps(w[3]), w4 = _mm512_set1_ps(w[4]), w5 = _mm512_set1_ps(w[5]);
                        const __m512 w6 = _mm512_set1_ps(w[6]), w7 = _mm512_set1_ps(w[7]), w8 = _mm512_set1_ps(w[8]);
                        int cached_iy[3] = {-1, -1, -1};
                        for (int oy = 0; oy < out_h; ++oy) {
                            const int iy_base = oy - pad_t;
                            const float* rp[3];
                            for (int ky = 0; ky < 3; ++ky) {
                                const int iy = iy_base + ky;
                                if (iy < 0 || iy >= in_h) {
                                    rp[ky] = zero_row;
                                } else {
                                    const int slot = iy % 3;
                                    if (cached_iy[slot] != iy) {
                                        fill_padded_row(pad_rows[slot],
                                                        in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w),
                                                        in_w,
                                                        pad_l,
                                                        need_len);
                                        cached_iy[slot] = iy;
                                    }
                                    rp[ky] = pad_rows[slot];
                                }
                            }
                            const float* r0 = rp[0];
                            const float* r1 = rp[1];
                            const float* r2 = rp[2];
                            float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                            int ox = 0;
                            for (; ox + 32 <= out_w; ox += 32) {
                                __m512 a0 = vb, a1 = vb;
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 0), w0, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 16), w0, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 1), w1, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 17), w1, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 2), w2, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 18), w2, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 0), w3, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 16), w3, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 1), w4, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 17), w4, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 2), w5, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 18), w5, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 0), w6, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 16), w6, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 1), w7, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 17), w7, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 2), w8, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 18), w8, a1);
                                _mm512_storeu_ps(out_row + ox, apply_act_avx512(a0, act));
                                _mm512_storeu_ps(out_row + ox + 16, apply_act_avx512(a1, act));
                            }
                            for (; ox + 16 <= out_w; ox += 16) {
                                __m512 acc = vb;
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 0), w0, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 1), w1, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 2), w2, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 0), w3, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 1), w4, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 2), w5, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 0), w6, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 1), w7, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 2), w8, acc);
                                _mm512_storeu_ps(out_row + ox, apply_act_avx512(acc, act));
                            }
                            if (ox < out_w) {
                                const __mmask16 mask = static_cast<__mmask16>((1u << (out_w - ox)) - 1u);
                                __m512 acc = vb;
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 0), w0, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 1), w1, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + ox + 2), w2, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 0), w3, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 1), w4, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + ox + 2), w5, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 0), w6, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 1), w7, acc);
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + ox + 2), w8, acc);
                                _mm512_mask_storeu_ps(out_row + ox, mask, apply_act_avx512(acc, act));
                            }
                        }
                    }
                    return;
                }

                // 5x5 stride-1 AVX-512F unrolled path (2x16 = 32 px/iter, 0 scalar border pixels).
                for (int c = 0; c < channels; ++c) {
                    const float* in_c = input + static_cast<size_t>(c) * in_plane;
                    const float* w = weights + static_cast<size_t>(c) * 25;
                    float* out_c = output + static_cast<size_t>(c) * out_plane;
                    const __m512 vb = _mm512_set1_ps(bias ? bias[c] : 0.0F);
                    int cached_iy[5] = {-1, -1, -1, -1, -1};
                    for (int oy = 0; oy < out_h; ++oy) {
                        const int iy_base = oy - pad_t;
                        const float* rp[5];
                        for (int ky = 0; ky < 5; ++ky) {
                            const int iy = iy_base + ky;
                            if (iy < 0 || iy >= in_h) {
                                rp[ky] = zero_row;
                            } else {
                                const int slot = iy % 5;
                                if (cached_iy[slot] != iy) {
                                    fill_padded_row(pad_rows[slot],
                                                    in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w),
                                                    in_w,
                                                    pad_l,
                                                    need_len);
                                    cached_iy[slot] = iy;
                                }
                                rp[ky] = pad_rows[slot];
                            }
                        }
                        float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        int ox = 0;
                        for (; ox + 32 <= out_w; ox += 32) {
                            __m512 a0 = vb, a1 = vb;
                            for (int ky = 0; ky < 5; ++ky) {
                                const float* r = rp[ky] + ox;
                                const float* wk = w + ky * 5;
                                const __m512 v0 = _mm512_set1_ps(wk[0]), v1 = _mm512_set1_ps(wk[1]);
                                const __m512 v2 = _mm512_set1_ps(wk[2]), v3 = _mm512_set1_ps(wk[3]);
                                const __m512 v4 = _mm512_set1_ps(wk[4]);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 0), v0, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 16), v0, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 1), v1, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 17), v1, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 2), v2, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 18), v2, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 3), v3, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 19), v3, a1);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 4), v4, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 20), v4, a1);
                            }
                            _mm512_storeu_ps(out_row + ox, apply_act_avx512(a0, act));
                            _mm512_storeu_ps(out_row + ox + 16, apply_act_avx512(a1, act));
                        }
                        for (; ox + 16 <= out_w; ox += 16) {
                            __m512 a0 = vb;
                            for (int ky = 0; ky < 5; ++ky) {
                                const float* r = rp[ky] + ox;
                                const float* wk = w + ky * 5;
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 0), _mm512_set1_ps(wk[0]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 1), _mm512_set1_ps(wk[1]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 2), _mm512_set1_ps(wk[2]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 3), _mm512_set1_ps(wk[3]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 4), _mm512_set1_ps(wk[4]), a0);
                            }
                            _mm512_storeu_ps(out_row + ox, apply_act_avx512(a0, act));
                        }
                        if (ox < out_w) {
                            const __mmask16 mask = static_cast<__mmask16>((1u << (out_w - ox)) - 1u);
                            __m512 a0 = vb;
                            for (int ky = 0; ky < 5; ++ky) {
                                const float* r = rp[ky] + ox;
                                const float* wk = w + ky * 5;
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 0), _mm512_set1_ps(wk[0]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 1), _mm512_set1_ps(wk[1]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 2), _mm512_set1_ps(wk[2]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 3), _mm512_set1_ps(wk[3]), a0);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r + 4), _mm512_set1_ps(wk[4]), a0);
                            }
                            _mm512_mask_storeu_ps(out_row + ox, mask, apply_act_avx512(a0, act));
                        }
                    }
                }
                return;
            }

            // Fast zero-padded deinterleaved rolling-row paths for 3x3 and 5x5 stride-2.
            const bool can_pad_s2 = sh == 2 && sw == 2 && (kh == 3 || kh == 5) && kw == kh && in_w > 0 && out_w > 0 &&
                                    in_w <= 256 && out_w <= 256 && pad_l >= 0 && pad_l <= 4 &&
                                    (out_w - 1) * 2 + kw <= 272;
            if (can_pad_s2) {
                alignas(64) float zero_half[160]{};
                alignas(64) float ev_rows[5][160];
                alignas(64) float od_rows[5][160];
                alignas(64) float tmp_row[320];
                const int need_half = ((out_w - 1) * 2 + kw + 1) / 2 + 16;

                for (int c = 0; c < channels; ++c) {
                    const float* in_c = input + static_cast<size_t>(c) * in_plane;
                    const float* w = weights + static_cast<size_t>(c) * k_plane;
                    float* out_c = output + static_cast<size_t>(c) * out_plane;
                    const __m512 vb = _mm512_set1_ps(bias ? bias[c] : 0.0F);
                    int cached_iy[5] = {-1, -1, -1, -1, -1};
                    for (int oy = 0; oy < out_h; ++oy) {
                        const int iy_base = oy * 2 - pad_t;
                        const float* evp[5];
                        const float* odp[5];
                        for (int ky = 0; ky < kh; ++ky) {
                            const int iy = iy_base + ky;
                            if (iy < 0 || iy >= in_h) {
                                evp[ky] = zero_half;
                                odp[ky] = zero_half;
                            } else {
                                const int slot = iy % kh;
                                if (cached_iy[slot] != iy) {
                                    fill_deinterleaved_row_avx512(
                                        ev_rows[slot],
                                        od_rows[slot],
                                        tmp_row,
                                        in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w),
                                        in_w,
                                        pad_l,
                                        need_half);
                                    cached_iy[slot] = iy;
                                }
                                evp[ky] = ev_rows[slot];
                                odp[ky] = od_rows[slot];
                            }
                        }
                        float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        if (kh == 3) {
                            int ox = 0;
                            for (; ox + 32 <= out_w; ox += 32) {
                                __m512 a0 = vb, a1 = vb;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const float* ev = evp[ky] + ox;
                                    const float* od = odp[ky] + ox;
                                    const __m512 v0 = _mm512_set1_ps(w[ky * 3 + 0]);
                                    const __m512 v1 = _mm512_set1_ps(w[ky * 3 + 1]);
                                    const __m512 v2 = _mm512_set1_ps(w[ky * 3 + 2]);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 0), v0, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 16), v0, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 0), v1, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 16), v1, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 1), v2, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 17), v2, a1);
                                }
                                _mm512_storeu_ps(out_row + ox, apply_act_avx512(a0, act));
                                _mm512_storeu_ps(out_row + ox + 16, apply_act_avx512(a1, act));
                            }
                            for (; ox + 16 <= out_w; ox += 16) {
                                __m512 a0 = vb;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const float* ev = evp[ky] + ox;
                                    const float* od = odp[ky] + ox;
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 0), _mm512_set1_ps(w[ky * 3 + 0]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 0), _mm512_set1_ps(w[ky * 3 + 1]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 1), _mm512_set1_ps(w[ky * 3 + 2]), a0);
                                }
                                _mm512_storeu_ps(out_row + ox, apply_act_avx512(a0, act));
                            }
                            if (ox < out_w) {
                                const __mmask16 mask = static_cast<__mmask16>((1u << (out_w - ox)) - 1u);
                                __m512 a0 = vb;
                                for (int ky = 0; ky < 3; ++ky) {
                                    const float* ev = evp[ky] + ox;
                                    const float* od = odp[ky] + ox;
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 0), _mm512_set1_ps(w[ky * 3 + 0]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 0), _mm512_set1_ps(w[ky * 3 + 1]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 1), _mm512_set1_ps(w[ky * 3 + 2]), a0);
                                }
                                _mm512_mask_storeu_ps(out_row + ox, mask, apply_act_avx512(a0, act));
                            }
                        } else {
                            int ox = 0;
                            for (; ox + 32 <= out_w; ox += 32) {
                                __m512 a0 = vb, a1 = vb;
                                for (int ky = 0; ky < 5; ++ky) {
                                    const float* ev = evp[ky] + ox;
                                    const float* od = odp[ky] + ox;
                                    const float* wk = w + ky * 5;
                                    const __m512 v0 = _mm512_set1_ps(wk[0]), v1 = _mm512_set1_ps(wk[1]);
                                    const __m512 v2 = _mm512_set1_ps(wk[2]), v3 = _mm512_set1_ps(wk[3]);
                                    const __m512 v4 = _mm512_set1_ps(wk[4]);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 0), v0, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 16), v0, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 0), v1, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 16), v1, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 1), v2, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 17), v2, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 1), v3, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 17), v3, a1);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 2), v4, a0);
                                    a1 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 18), v4, a1);
                                }
                                _mm512_storeu_ps(out_row + ox, apply_act_avx512(a0, act));
                                _mm512_storeu_ps(out_row + ox + 16, apply_act_avx512(a1, act));
                            }
                            for (; ox + 16 <= out_w; ox += 16) {
                                __m512 a0 = vb;
                                for (int ky = 0; ky < 5; ++ky) {
                                    const float* ev = evp[ky] + ox;
                                    const float* od = odp[ky] + ox;
                                    const float* wk = w + ky * 5;
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 0), _mm512_set1_ps(wk[0]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 0), _mm512_set1_ps(wk[1]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 1), _mm512_set1_ps(wk[2]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 1), _mm512_set1_ps(wk[3]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 2), _mm512_set1_ps(wk[4]), a0);
                                }
                                _mm512_storeu_ps(out_row + ox, apply_act_avx512(a0, act));
                            }
                            if (ox < out_w) {
                                const __mmask16 mask = static_cast<__mmask16>((1u << (out_w - ox)) - 1u);
                                __m512 a0 = vb;
                                for (int ky = 0; ky < 5; ++ky) {
                                    const float* ev = evp[ky] + ox;
                                    const float* od = odp[ky] + ox;
                                    const float* wk = w + ky * 5;
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 0), _mm512_set1_ps(wk[0]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 0), _mm512_set1_ps(wk[1]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 1), _mm512_set1_ps(wk[2]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(od + 1), _mm512_set1_ps(wk[3]), a0);
                                    a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ev + 2), _mm512_set1_ps(wk[4]), a0);
                                }
                                _mm512_mask_storeu_ps(out_row + ox, mask, apply_act_avx512(a0, act));
                            }
                        }
                    }
                }
                return;
            }

            // Fast unrolled 3x3 stride-1 AVX-512F path (2x16 = 32 pixels/iter with 2 independent ZMM chains).
            if (kh == 3 && kw == 3 && sh == 1 && sw == 1) {
                const int x_safe_beg = std::min(out_w, pad_l);
                const int x_safe_end = std::max(x_safe_beg, std::min(out_w, in_w - 2 + pad_l));
                for (int c = 0; c < channels; ++c) {
                    const float* in_c = input + static_cast<size_t>(c) * in_plane;
                    const float* w = weights + static_cast<size_t>(c) * 9;
                    float* out_c = output + static_cast<size_t>(c) * out_plane;
                    const float b = bias ? bias[c] : 0.0F;
                    const __m512 vb = _mm512_set1_ps(b);
                    const __m512 w0 = _mm512_set1_ps(w[0]), w1 = _mm512_set1_ps(w[1]), w2 = _mm512_set1_ps(w[2]);
                    const __m512 w3 = _mm512_set1_ps(w[3]), w4 = _mm512_set1_ps(w[4]), w5 = _mm512_set1_ps(w[5]);
                    const __m512 w6 = _mm512_set1_ps(w[6]), w7 = _mm512_set1_ps(w[7]), w8 = _mm512_set1_ps(w[8]);
                    for (int oy = 0; oy < out_h; ++oy) {
                        const int iy_base = oy - pad_t;
                        float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        auto scalar_px = [&](int ox) {
                            const int ix_base = ox - pad_l;
                            float acc = b;
                            for (int ky = 0; ky < 3; ++ky) {
                                const int iy = iy_base + ky;
                                if (iy < 0 || iy >= in_h)
                                    continue;
                                const float* ir = in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w);
                                for (int kx = 0; kx < 3; ++kx) {
                                    const int ix = ix_base + kx;
                                    if (ix >= 0 && ix < in_w)
                                        acc += ir[ix] * w[ky * 3 + kx];
                                }
                            }
                            out_row[ox] = apply_activation_scalar(acc, act);
                        };
                        if (iy_base < 0 || iy_base + 2 >= in_h) {
                            for (int ox = 0; ox < out_w; ++ox) scalar_px(ox);
                            continue;
                        }
                        const float* r0 = in_c + static_cast<size_t>(iy_base + 0) * static_cast<size_t>(in_w);
                        const float* r1 = in_c + static_cast<size_t>(iy_base + 1) * static_cast<size_t>(in_w);
                        const float* r2 = in_c + static_cast<size_t>(iy_base + 2) * static_cast<size_t>(in_w);
                        for (int ox = 0; ox < x_safe_beg; ++ox) scalar_px(ox);
                        int ox = x_safe_beg;
                        for (; ox + 32 <= x_safe_end; ox += 32) {
                            const int b0 = ox - pad_l;
                            __m512 a0 = vb, a1 = vb;
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 0),  w0, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 16), w0, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 1),  w1, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 17), w1, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 2),  w2, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 18), w2, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 0),  w3, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 16), w3, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 1),  w4, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 17), w4, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 2),  w5, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 18), w5, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 0),  w6, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 16), w6, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 1),  w7, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 17), w7, a1);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 2),  w8, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 18), w8, a1);
                            _mm512_storeu_ps(out_row + ox,      apply_act_avx512(a0, act));
                            _mm512_storeu_ps(out_row + ox + 16, apply_act_avx512(a1, act));
                        }
                        for (; ox + 16 <= x_safe_end; ox += 16) {
                            const int b0 = ox - pad_l;
                            __m512 acc = vb;
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 0), w0, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 1), w1, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + b0 + 2), w2, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 0), w3, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 1), w4, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + b0 + 2), w5, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 0), w6, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 1), w7, acc);
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + b0 + 2), w8, acc);
                            _mm512_storeu_ps(out_row + ox, apply_act_avx512(acc, act));
                        }
                        for (; ox + 8 <= x_safe_end; ox += 8) {
                            const int b0 = ox - pad_l;
                            __m256 acc = _mm512_castps512_ps256(vb);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + b0 + 0), _mm512_castps512_ps256(w0), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + b0 + 1), _mm512_castps512_ps256(w1), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + b0 + 2), _mm512_castps512_ps256(w2), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + b0 + 0), _mm512_castps512_ps256(w3), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + b0 + 1), _mm512_castps512_ps256(w4), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + b0 + 2), _mm512_castps512_ps256(w5), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + b0 + 0), _mm512_castps512_ps256(w6), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + b0 + 1), _mm512_castps512_ps256(w7), acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + b0 + 2), _mm512_castps512_ps256(w8), acc);
                            _mm256_storeu_ps(out_row + ox, apply_act_avx2(acc, act));
                        }
                        for (; ox < out_w; ++ox) scalar_px(ox);
                    }
                }
                return;
            }

            // Fast vectorized stride-2 AVX-512F path for 3x3 and 5x5 depthwise convolutions.
            if (sh == 2 && sw == 2) {
                const int x_safe_beg = std::clamp((pad_l + 1) / 2, 0, out_w);
                const int x_safe_end = std::max(x_safe_beg, std::min(out_w, (in_w + 1 - kw + pad_l) / 2));
                for (int c = 0; c < channels; ++c) {
                    const float* in_c = input + static_cast<size_t>(c) * in_plane;
                    const float* w_c = weights + static_cast<size_t>(c) * k_plane;
                    float* out_c = output + static_cast<size_t>(c) * out_plane;
                    const float b = bias ? bias[c] : 0.0F;
                    const __m512 vb = _mm512_set1_ps(b);
                    const __m256 vb2 = _mm256_set1_ps(b);
                    for (int oy = 0; oy < out_h; ++oy) {
                        const int iy_base = oy * 2 - pad_t;
                        float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                        auto scalar_px = [&](int ox) {
                            const int ix_base = ox * 2 - pad_l;
                            float acc = b;
                            for (int ky = 0; ky < kh; ++ky) {
                                const int iy = iy_base + ky;
                                if (iy < 0 || iy >= in_h)
                                    continue;
                                const float* ir = in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w);
                                const float* wr = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                                for (int kx = 0; kx < kw; ++kx) {
                                    const int ix = ix_base + kx;
                                    if (ix >= 0 && ix < in_w)
                                        acc += ir[ix] * wr[kx];
                                }
                            }
                            out_row[ox] = apply_activation_scalar(acc, act);
                        };
                        if (iy_base < 0 || iy_base + kh - 1 >= in_h) {
                            for (int ox = 0; ox < out_w; ++ox) scalar_px(ox);
                            continue;
                        }
                        for (int ox = 0; ox < x_safe_beg; ++ox) scalar_px(ox);
                        int ox = x_safe_beg;
                        for (; ox + 16 <= x_safe_end; ox += 16) {
                            __m512 acc = vb;
                            const int ix_base = ox * 2 - pad_l;
                            for (int ky = 0; ky < kh; ++ky) {
                                const float* ir =
                                    in_c + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base;
                                const float* wr = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                                for (int kx = 0; kx < kw; ++kx) {
                                    acc = _mm512_fmadd_ps(load_stride2_avx512(ir + kx), _mm512_set1_ps(wr[kx]), acc);
                                }
                            }
                            _mm512_storeu_ps(out_row + ox, apply_act_avx512(acc, act));
                        }
                        for (; ox + 8 <= x_safe_end; ox += 8) {
                            __m256 acc = vb2;
                            const int ix_base = ox * 2 - pad_l;
                            for (int ky = 0; ky < kh; ++ky) {
                                const float* ir =
                                    in_c + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base;
                                const float* wr = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                                for (int kx = 0; kx < kw; ++kx) {
                                    acc = _mm256_fmadd_ps(load_stride2_avx2(ir + kx), _mm256_set1_ps(wr[kx]), acc);
                                }
                            }
                            _mm256_storeu_ps(out_row + ox, apply_act_avx2(acc, act));
                        }
                        for (; ox < out_w; ++ox) scalar_px(ox);
                    }
                }
                return;
            }

            // General stride-1 (e.g. 5x5) AVX-512F path (2x16 unrolled).
            const int x_safe_beg = std::min(out_w, pad_l);
            const int x_safe_end = std::max(x_safe_beg, std::min(out_w, in_w - kw + 1 + pad_l));
            for (int c = 0; c < channels; ++c) {
                const float* in_c = input + static_cast<size_t>(c) * in_plane;
                const float* w_c = weights + static_cast<size_t>(c) * k_plane;
                float* out_c = output + static_cast<size_t>(c) * out_plane;
                const float b = bias ? bias[c] : 0.0F;
                const __m512 vb = _mm512_set1_ps(b);
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy * sh - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    auto scalar_px = [&](int ox) {
                        const int ix_base = ox * sw - pad_l;
                        float acc = b;
                        for (int ky = 0; ky < kh; ++ky) {
                            const int iy = iy_base + ky;
                            if (iy < 0 || iy >= in_h)
                                continue;
                            const float* in_row = in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w);
                            const float* w_row = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                            for (int kx = 0; kx < kw; ++kx) {
                                const int ix = ix_base + kx;
                                if (ix >= 0 && ix < in_w)
                                    acc += in_row[ix] * w_row[kx];
                            }
                        }
                        out_row[ox] = apply_activation_scalar(acc, act);
                    };
                    if (sh != 1 || sw != 1 || iy_base < 0 || iy_base + kh - 1 >= in_h) {
                        for (int ox = 0; ox < out_w; ++ox) scalar_px(ox);
                        continue;
                    }
                    for (int ox = 0; ox < x_safe_beg; ++ox) scalar_px(ox);
                    int ox = x_safe_beg;
                    for (; ox + 32 <= x_safe_end; ox += 32) {
                        __m512 a0 = vb, a1 = vb;
                        const int ix_base = ox - pad_l;
                        for (int ky = 0; ky < kh; ++ky) {
                            const float* in_row =
                                in_c + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base;
                            const float* w_row = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                            for (int kx = 0; kx < kw; ++kx) {
                                const __m512 wk = _mm512_set1_ps(w_row[kx]);
                                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(in_row + kx),      wk, a0);
                                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(in_row + kx + 16), wk, a1);
                            }
                        }
                        _mm512_storeu_ps(out_row + ox,      apply_act_avx512(a0, act));
                        _mm512_storeu_ps(out_row + ox + 16, apply_act_avx512(a1, act));
                    }
                    for (; ox + 16 <= x_safe_end; ox += 16) {
                        __m512 acc = vb;
                        const int ix_base = ox - pad_l;
                        for (int ky = 0; ky < kh; ++ky) {
                            const float* in_row =
                                in_c + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base;
                            const float* w_row = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                            for (int kx = 0; kx < kw; ++kx) {
                                acc = _mm512_fmadd_ps(_mm512_loadu_ps(in_row + kx), _mm512_set1_ps(w_row[kx]), acc);
                            }
                        }
                        _mm512_storeu_ps(out_row + ox, apply_act_avx512(acc, act));
                    }
                    for (; ox + 8 <= x_safe_end; ox += 8) {
                        __m256 acc = _mm512_castps512_ps256(vb);
                        const int ix_base = ox - pad_l;
                        for (int ky = 0; ky < kh; ++ky) {
                            const float* in_row =
                                in_c + static_cast<size_t>(iy_base + ky) * static_cast<size_t>(in_w) + ix_base;
                            const float* w_row = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                            for (int kx = 0; kx < kw; ++kx) {
                                acc = _mm256_fmadd_ps(_mm256_loadu_ps(in_row + kx), _mm256_set1_ps(w_row[kx]), acc);
                            }
                        }
                        _mm256_storeu_ps(out_row + ox, apply_act_avx2(acc, act));
                    }
                    for (; ox < out_w; ++ox) scalar_px(ox);
                }
            }
        }

        void resize_bilinear_nchw_avx512(const float* input,
                                         float* output,
                                         int channels,
                                         int in_h,
                                         int in_w,
                                         int out_h,
                                         int out_w,
                                         const int* x0,
                                         const int* x1,
                                         const float* wx,
                                         const int* y0,
                                         const int* y1,
                                         const float* wy) {
            const size_t in_plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
            const size_t out_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
            if (in_w <= 256 && out_w >= in_w) {
                alignas(64) float vrow[256];
                for (int c = 0; c < channels; ++c) {
                    const float* in_c = input + static_cast<size_t>(c) * in_plane;
                    float* out_c = output + static_cast<size_t>(c) * out_plane;
                    for (int y = 0; y < out_h; ++y) {
                        const float* r0 = in_c + static_cast<size_t>(y0[y]) * static_cast<size_t>(in_w);
                        const float* r1 = in_c + static_cast<size_t>(y1[y]) * static_cast<size_t>(in_w);
                        const float fwy = wy[y];
                        const float* src_v = r0;
                        if (r0 != r1 && fwy != 0.0F) {
                            const __m512 vwy = _mm512_set1_ps(fwy);
                            int ix = 0;
                            for (; ix + 16 <= in_w; ix += 16) {
                                const __m512 a = _mm512_loadu_ps(r0 + ix);
                                const __m512 b = _mm512_loadu_ps(r1 + ix);
                                _mm512_store_ps(vrow + ix, _mm512_fmadd_ps(_mm512_sub_ps(b, a), vwy, a));
                            }
                            if (ix < in_w) {
                                const __mmask16 mask = static_cast<__mmask16>((1u << (in_w - ix)) - 1u);
                                const __m512 a = _mm512_maskz_loadu_ps(mask, r0 + ix);
                                const __m512 b = _mm512_maskz_loadu_ps(mask, r1 + ix);
                                _mm512_mask_storeu_ps(vrow + ix, mask, _mm512_fmadd_ps(_mm512_sub_ps(b, a), vwy, a));
                            }
                            src_v = vrow;
                        }
                        float* dst = out_c + static_cast<size_t>(y) * static_cast<size_t>(out_w);
                        int x = 0;
                        for (; x + 8 <= out_w; x += 8) {
                            const __m256 a = _mm256_set_ps(src_v[x0[x + 7]], src_v[x0[x + 6]], src_v[x0[x + 5]],
                                                           src_v[x0[x + 4]], src_v[x0[x + 3]], src_v[x0[x + 2]],
                                                           src_v[x0[x + 1]], src_v[x0[x + 0]]);
                            const __m256 b = _mm256_set_ps(src_v[x1[x + 7]], src_v[x1[x + 6]], src_v[x1[x + 5]],
                                                           src_v[x1[x + 4]], src_v[x1[x + 3]], src_v[x1[x + 2]],
                                                           src_v[x1[x + 1]], src_v[x1[x + 0]]);
                            const __m256 vwx = _mm256_loadu_ps(wx + x);
                            _mm256_storeu_ps(dst + x, _mm256_fmadd_ps(_mm256_sub_ps(b, a), vwx, a));
                        }
                        for (; x < out_w; ++x) dst[x] = lerp_f(src_v[x0[x]], src_v[x1[x]], wx[x]);
                    }
                }
                return;
            }
            for (int c = 0; c < channels; ++c) {
                const float* in_c = input + static_cast<size_t>(c) * in_plane;
                float* out_c = output + static_cast<size_t>(c) * out_plane;
                for (int y = 0; y < out_h; ++y) {
                    const float* r0 = in_c + static_cast<size_t>(y0[y]) * static_cast<size_t>(in_w);
                    const float* r1 = in_c + static_cast<size_t>(y1[y]) * static_cast<size_t>(in_w);
                    const float fwy = wy[y];
                    float* dst = out_c + static_cast<size_t>(y) * static_cast<size_t>(out_w);
                    for (int x = 0; x < out_w; ++x) {
                        const float top = lerp_f(r0[x0[x]], r0[x1[x]], wx[x]);
                        const float bot = lerp_f(r1[x0[x]], r1[x1[x]], wx[x]);
                        dst[x] = lerp_f(top, bot, fwy);
                    }
                }
            }
        }

        void add_nchw_avx512(const float* a, const float* b, float* out, size_t count, bool relu) {
            const __m512 vzero = _mm512_setzero_ps();
            size_t i = 0;
            if (relu) {
                for (; i + 32 <= count; i += 32) {
                    _mm512_storeu_ps(out + i,
                                     _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)), vzero));
                    _mm512_storeu_ps(out + i + 16,
                                     _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16)),
                                                   vzero));
                }
                for (; i + 16 <= count; i += 16)
                    _mm512_storeu_ps(out + i,
                                     _mm512_max_ps(_mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)), vzero));
                for (; i < count; ++i) {
                    const float v = a[i] + b[i];
                    out[i] = v > 0.0F ? v : 0.0F;
                }
            } else {
                for (; i + 32 <= count; i += 32) {
                    _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
                    _mm512_storeu_ps(out + i + 16,
                                     _mm512_add_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16)));
                }
                for (; i + 16 <= count; i += 16)
                    _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
                for (; i < count; ++i) out[i] = a[i] + b[i];
            }
        }

        void mul_channel_nchw_avx512(const float* input,
                                     const float* scale,
                                     float* output,
                                     int channels,
                                     size_t plane) {
            for (int c = 0; c < channels; ++c) {
                const float s = scale[c];
                const __m512 vs = _mm512_set1_ps(s);
                const float* src = input + static_cast<size_t>(c) * plane;
                float* dst = output + static_cast<size_t>(c) * plane;
                size_t i = 0;
                for (; i + 32 <= plane; i += 32) {
                    _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vs));
                    _mm512_storeu_ps(dst + i + 16, _mm512_mul_ps(_mm512_loadu_ps(src + i + 16), vs));
                }
                for (; i + 16 <= plane; i += 16) _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vs));
                for (; i < plane; ++i) dst[i] = src[i] * s;
            }
        }

        void global_avg_pool_nchw_avx512(const float* input, float* output, int channels, size_t plane) {
            const float inv = 1.0F / static_cast<float>(plane);
            for (int c = 0; c < channels; ++c) {
                const float* src = input + static_cast<size_t>(c) * plane;
                __m512 s0 = _mm512_setzero_ps();
                __m512 s1 = _mm512_setzero_ps();
                size_t i = 0;
                for (; i + 32 <= plane; i += 32) {
                    s0 = _mm512_add_ps(s0, _mm512_loadu_ps(src + i));
                    s1 = _mm512_add_ps(s1, _mm512_loadu_ps(src + i + 16));
                }
                s0 = _mm512_add_ps(s0, s1);
                for (; i + 16 <= plane; i += 16) s0 = _mm512_add_ps(s0, _mm512_loadu_ps(src + i));
                float sum = _mm512_reduce_add_ps(s0);
                for (; i < plane; ++i) sum += src[i];
                output[c] = sum * inv;
            }
        }

        void conv1x1_q8_nchw_avx512(const float* input,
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
            // On AVX-512F+VL CPUs without AVX-512-VNNI, delegate the integer dot-product
            // to AVX2 exact vpmaddwd while keeping AVX-512F free of any VNNI instructions.
            if (cin <= 0 || cout <= 0 || spatial <= 0)
                return;
            const size_t s_count = static_cast<size_t>(spatial);
            const size_t total_in = static_cast<size_t>(cin) * s_count;

            float x_min = input[0];
            float x_max = input[0];
            size_t idx = 0;
            if (total_in >= 32) {
                __m512 vmin0 = _mm512_loadu_ps(input);
                __m512 vmax0 = vmin0;
                __m512 vmin1 = _mm512_loadu_ps(input + 16);
                __m512 vmax1 = vmin1;
                idx = 32;
                for (; idx + 32 <= total_in; idx += 32) {
                    const __m512 v0 = _mm512_loadu_ps(input + idx);
                    const __m512 v1 = _mm512_loadu_ps(input + idx + 16);
                    vmin0 = _mm512_min_ps(vmin0, v0);
                    vmax0 = _mm512_max_ps(vmax0, v0);
                    vmin1 = _mm512_min_ps(vmin1, v1);
                    vmax1 = _mm512_max_ps(vmax1, v1);
                }
                vmin0 = _mm512_min_ps(vmin0, vmin1);
                vmax0 = _mm512_max_ps(vmax0, vmax1);
                for (; idx + 16 <= total_in; idx += 16) {
                    const __m512 v = _mm512_loadu_ps(input + idx);
                    vmin0 = _mm512_min_ps(vmin0, v);
                    vmax0 = _mm512_max_ps(vmax0, v);
                }
                x_min = _mm512_reduce_min_ps(vmin0);
                x_max = _mm512_reduce_max_ps(vmax0);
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

            const __m256 v_xmin = _mm256_set1_ps(x_min);
            const __m256 v_inv_scale = _mm256_set1_ps(inv_x_scale);
            const __m256 v_zero = _mm256_setzero_ps();
            const __m256 v_255 = _mm256_set1_ps(255.0F);

            const size_t cin_pad = (static_cast<size_t>(cin) + 3u) & ~size_t{3u};
            const size_t cin4 = cin_pad / 4u;
            const size_t s_tile = conv1x1_q8_tile_spatial(cin, spatial);

            auto quant8 = [&](const float* p) noexcept -> __m256i {
                const __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p), v_xmin), v_inv_scale);
                return _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(v, v_zero), v_255));
            };

            auto run_gemm_8px = [&](const uint8_t* x_blk, size_t s_abs, size_t s_valid) {
                const int oc_blk_end = cout & ~7;
                auto run_4oc = [&](int oc_base, const int8_t* w_base, size_t w_step) {
                    __m256i a0_lo = _mm256_setzero_si256(), a0_hi = _mm256_setzero_si256();
                    __m256i a1_lo = _mm256_setzero_si256(), a1_hi = _mm256_setzero_si256();
                    __m256i a2_lo = _mm256_setzero_si256(), a2_hi = _mm256_setzero_si256();
                    __m256i a3_lo = _mm256_setzero_si256(), a3_hi = _mm256_setzero_si256();
                    const int8_t* w_ptr = w_base;
                    for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                        const __m256i vx =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x_blk + ic4 * 32u));
                        const __m256i vx_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vx));
                        const __m256i vx_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vx, 1));
                        int32_t w0, w1, w2, w3;
                        std::memcpy(&w0, w_ptr + 0, 4);
                        std::memcpy(&w1, w_ptr + 4, 4);
                        std::memcpy(&w2, w_ptr + 8, 4);
                        std::memcpy(&w3, w_ptr + 12, 4);
                        const __m256i vw0 = _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(_mm_cvtsi32_si128(w0)));
                        const __m256i vw1 = _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(_mm_cvtsi32_si128(w1)));
                        const __m256i vw2 = _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(_mm_cvtsi32_si128(w2)));
                        const __m256i vw3 = _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(_mm_cvtsi32_si128(w3)));
                        a0_lo = _mm256_add_epi32(a0_lo, _mm256_madd_epi16(vx_lo, vw0));
                        a0_hi = _mm256_add_epi32(a0_hi, _mm256_madd_epi16(vx_hi, vw0));
                        a1_lo = _mm256_add_epi32(a1_lo, _mm256_madd_epi16(vx_lo, vw1));
                        a1_hi = _mm256_add_epi32(a1_hi, _mm256_madd_epi16(vx_hi, vw1));
                        a2_lo = _mm256_add_epi32(a2_lo, _mm256_madd_epi16(vx_lo, vw2));
                        a2_hi = _mm256_add_epi32(a2_hi, _mm256_madd_epi16(vx_hi, vw2));
                        a3_lo = _mm256_add_epi32(a3_lo, _mm256_madd_epi16(vx_lo, vw3));
                        a3_hi = _mm256_add_epi32(a3_hi, _mm256_madd_epi16(vx_hi, vw3));
                        w_ptr += w_step;
                    }
                    const __m256i sums[4] = {
                        _mm256_permute4x64_epi64(_mm256_hadd_epi32(a0_lo, a0_hi), 0xD8),
                        _mm256_permute4x64_epi64(_mm256_hadd_epi32(a1_lo, a1_hi), 0xD8),
                        _mm256_permute4x64_epi64(_mm256_hadd_epi32(a2_lo, a2_hi), 0xD8),
                        _mm256_permute4x64_epi64(_mm256_hadd_epi32(a3_lo, a3_hi), 0xD8),
                    };
                    for (int j = 0; j < 4; ++j) {
                        const int oc = oc_base + j;
                        const float ws = weight_scales[oc];
                        const float eff_scale = x_scale * ws;
                        const float eff_bias =
                            (bias ? bias[oc] : 0.0F) + x_min * ws * static_cast<float>(weight_col_sums[oc]);
                        const __m256 v = apply_act_avx2(
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[j]), _mm256_set1_ps(eff_scale), _mm256_set1_ps(eff_bias)),
                            act);
                        float* dst = output + static_cast<size_t>(oc) * s_count + s_abs;
                        if (s_valid == 8u) {
                            _mm256_storeu_ps(dst, v);
                        } else {
                            alignas(32) float tmp[8];
                            _mm256_store_ps(tmp, v);
                            for (size_t k = 0; k < s_valid; ++k) dst[k] = tmp[k];
                        }
                    }
                };

                for (int oc = 0; oc < oc_blk_end; oc += 8) {
                    const int8_t* w_blk = weights_packed + static_cast<size_t>(oc) * cin_pad;
                    run_4oc(oc, w_blk, 32u);
                    run_4oc(oc + 4, w_blk + 16, 32u);
                }
                for (int oc = oc_blk_end; oc < cout; ++oc) {
                    const int8_t* w_ptr = weights_packed + static_cast<size_t>(oc) * cin_pad;
                    __m256i a_lo = _mm256_setzero_si256();
                    __m256i a_hi = _mm256_setzero_si256();
                    for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                        const __m256i vx =
                            _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x_blk + ic4 * 32u));
                        const __m256i vx_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vx));
                        const __m256i vx_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(vx, 1));
                        int32_t w0;
                        std::memcpy(&w0, w_ptr, 4);
                        const __m256i vw = _mm256_broadcastq_epi64(_mm_cvtepi8_epi16(_mm_cvtsi32_si128(w0)));
                        a_lo = _mm256_add_epi32(a_lo, _mm256_madd_epi16(vx_lo, vw));
                        a_hi = _mm256_add_epi32(a_hi, _mm256_madd_epi16(vx_hi, vw));
                        w_ptr += 4;
                    }
                    const __m256i sum = _mm256_permute4x64_epi64(_mm256_hadd_epi32(a_lo, a_hi), 0xD8);
                    const float ws = weight_scales[oc];
                    const float eff_scale = x_scale * ws;
                    const float eff_bias =
                        (bias ? bias[oc] : 0.0F) + x_min * ws * static_cast<float>(weight_col_sums[oc]);
                    const __m256 v = apply_act_avx2(
                        _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(eff_scale), _mm256_set1_ps(eff_bias)),
                        act);
                    float* dst = output + static_cast<size_t>(oc) * s_count + s_abs;
                    if (s_valid == 8u) {
                        _mm256_storeu_ps(dst, v);
                    } else {
                        alignas(32) float tmp[8];
                        _mm256_store_ps(tmp, v);
                        for (size_t k = 0; k < s_valid; ++k) dst[k] = tmp[k];
                    }
                }
            };

            for (size_t s0 = 0; s0 < s_count; s0 += s_tile) {
                const size_t s_len = std::min(s_tile, s_count - s0);
                size_t s = 0;
                for (; s + 8u <= s_len; s += 8u) {
                    uint8_t* x_blk = q_scratch + s * cin_pad;
                    for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                        const size_t ic_base = ic4 * 4u;
                        const __m256i q0 =
                            ic_base + 0u < static_cast<size_t>(cin) ? quant8(input + (ic_base + 0u) * s_count + s0 + s)
                                                                    : _mm256_setzero_si256();
                        const __m256i q1 =
                            ic_base + 1u < static_cast<size_t>(cin) ? quant8(input + (ic_base + 1u) * s_count + s0 + s)
                                                                    : _mm256_setzero_si256();
                        const __m256i q2 =
                            ic_base + 2u < static_cast<size_t>(cin) ? quant8(input + (ic_base + 2u) * s_count + s0 + s)
                                                                    : _mm256_setzero_si256();
                        const __m256i q3 =
                            ic_base + 3u < static_cast<size_t>(cin) ? quant8(input + (ic_base + 3u) * s_count + s0 + s)
                                                                    : _mm256_setzero_si256();
                        const __m256i packed =
                            _mm256_or_si256(_mm256_or_si256(q0, _mm256_slli_epi32(q1, 8)),
                                            _mm256_or_si256(_mm256_slli_epi32(q2, 16), _mm256_slli_epi32(q3, 24)));
                        _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(x_blk + ic4 * 32u), packed);
                    }
                    run_gemm_8px(x_blk, s0 + s, 8u);
                }
                if (s < s_len) {
                    const size_t s_rem = s_len - s;
                    uint8_t* x_blk = q_scratch + s * cin_pad;
                    for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                        const size_t ic_base = ic4 * 4u;
                        uint8_t* dst = x_blk + ic4 * 32u;
                        std::memset(dst, 0, 32u);
                        for (size_t p = 0; p < s_rem; ++p) {
                            for (size_t k = 0; k < 4u; ++k) {
                                const size_t ic = ic_base + k;
                                if (ic < static_cast<size_t>(cin)) {
                                    const float v = input[ic * s_count + s0 + s + p];
                                    const float q = std::clamp((v - x_min) * inv_x_scale, 0.0F, 255.0F);
                                    dst[p * 4u + k] = static_cast<uint8_t>(std::lrintf(q));
                                }
                            }
                        }
                    }
                    run_gemm_8px(x_blk, s0 + s, s_rem);
                }
            }
        }

        void guided_filter_coeffs_avx512(const float* mean_i,
                                         const float* mean_p,
                                         const float* mean_ip,
                                         const float* mean_ii,
                                         float* out_a,
                                         float* out_b,
                                         size_t count,
                                         float eps) {
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 veps = _mm512_set1_ps(eps);
            size_t i = 0;
            for (; i + 16 <= count; i += 16) {
                const __m512 mi = _mm512_loadu_ps(mean_i + i);
                const __m512 mp = _mm512_loadu_ps(mean_p + i);
                const __m512 mip = _mm512_loadu_ps(mean_ip + i);
                const __m512 mii = _mm512_loadu_ps(mean_ii + i);
                const __m512 var_i = _mm512_max_ps(_mm512_sub_ps(mii, _mm512_mul_ps(mi, mi)), vzero);
                const __m512 cov_ip = _mm512_sub_ps(mip, _mm512_mul_ps(mi, mp));
                const __m512 a = _mm512_div_ps(cov_ip, _mm512_add_ps(var_i, veps));
                const __m512 b = _mm512_sub_ps(mp, _mm512_mul_ps(a, mi));
                _mm512_storeu_ps(out_a + i, a);
                _mm512_storeu_ps(out_b + i, b);
            }
            for (; i < count; ++i) {
                const float mi = mean_i[i];
                const float mp = mean_p[i];
                const float var_i = std::max(mean_ii[i] - mi * mi, 0.0F);
                const float cov_ip = mean_ip[i] - mi * mp;
                const float a = cov_ip / (var_i + eps);
                out_a[i] = a;
                out_b[i] = mp - a * mi;
            }
        }

        void guided_filter_ema_avx512(const float* mean_a,
                                      const float* mean_b,
                                      const float* guide,
                                      float* ema_mask,
                                      size_t count,
                                      bool has_ema,
                                      float delta_low,
                                      float inv_delta_span,
                                      float beta_min) {
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 vone = _mm512_set1_ps(1.0F);
            size_t i = 0;
            if (!has_ema) {
                for (; i + 16 <= count; i += 16) {
                    const __m512 ma = _mm512_loadu_ps(mean_a + i);
                    const __m512 mb = _mm512_loadu_ps(mean_b + i);
                    const __m512 g = _mm512_loadu_ps(guide + i);
                    const __m512 cur = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(ma, g, mb), vzero), vone);
                    _mm512_storeu_ps(ema_mask + i, cur);
                }
                for (; i < count; ++i) ema_mask[i] = std::clamp(mean_a[i] * guide[i] + mean_b[i], 0.0F, 1.0F);
                return;
            }
            const __m512i vabs_mask = _mm512_set1_epi32(0x7FFFFFFF);
            const __m512 vdelta_low = _mm512_set1_ps(delta_low);
            const __m512 vinv_span = _mm512_set1_ps(inv_delta_span);
            const __m512 vbeta_min = _mm512_set1_ps(beta_min);
            const __m512 vbeta_span = _mm512_set1_ps(1.0F - beta_min);
            for (; i + 16 <= count; i += 16) {
                const __m512 ma = _mm512_loadu_ps(mean_a + i);
                const __m512 mb = _mm512_loadu_ps(mean_b + i);
                const __m512 g = _mm512_loadu_ps(guide + i);
                const __m512 cur = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(ma, g, mb), vzero), vone);
                const __m512 prev = _mm512_loadu_ps(ema_mask + i);
                const __m512 diff = _mm512_sub_ps(cur, prev);
                const __m512 delta = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(diff), vabs_mask));
                const __m512 t =
                    _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(delta, vdelta_low), vinv_span), vzero), vone);
                const __m512 beta = _mm512_fmadd_ps(vbeta_span, _mm512_mul_ps(t, t), vbeta_min);
                const __m512 res = _mm512_min_ps(_mm512_max_ps(_mm512_fmadd_ps(beta, diff, prev), vzero), vone);
                _mm512_storeu_ps(ema_mask + i, res);
            }
            const float one_minus_beta_min = 1.0F - beta_min;
            for (; i < count; ++i) {
                const float cur = std::clamp(mean_a[i] * guide[i] + mean_b[i], 0.0F, 1.0F);
                const float prev = ema_mask[i];
                const float delta = std::abs(cur - prev);
                const float t = std::clamp((delta - delta_low) * inv_delta_span, 0.0F, 1.0F);
                const float beta = beta_min + one_minus_beta_min * t * t;
                ema_mask[i] = std::clamp(prev + beta * (cur - prev), 0.0F, 1.0F);
            }
        }

        void premul_blur_row_avx512(const float* src_rgb,
                                    const float* mask_row0,
                                    const float* mask_row1,
                                    float mask_wy,
                                    int mask_w,
                                    const int* mask_x0,
                                    const int* mask_x1,
                                    const float* mask_wx,
                                    float* mask_vrow,
                                    float* dst_premul_rgba,
                                    int width,
                                    float suppress) {
            vinterp_mask_avx512(mask_row0, mask_row1, mask_wy, mask_w, mask_vrow);
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vone = _mm256_set1_ps(1.0F);
            const __m256 vsup = _mm256_set1_ps(suppress);
            int x = 0;
            for (; x + 8 <= width; x += 8) {
                const __m256 m0 = _mm256_set_ps(mask_vrow[mask_x0[x + 7]],
                                                mask_vrow[mask_x0[x + 6]],
                                                mask_vrow[mask_x0[x + 5]],
                                                mask_vrow[mask_x0[x + 4]],
                                                mask_vrow[mask_x0[x + 3]],
                                                mask_vrow[mask_x0[x + 2]],
                                                mask_vrow[mask_x0[x + 1]],
                                                mask_vrow[mask_x0[x + 0]]);
                const __m256 m1 = _mm256_set_ps(mask_vrow[mask_x1[x + 7]],
                                                mask_vrow[mask_x1[x + 6]],
                                                mask_vrow[mask_x1[x + 5]],
                                                mask_vrow[mask_x1[x + 4]],
                                                mask_vrow[mask_x1[x + 3]],
                                                mask_vrow[mask_x1[x + 2]],
                                                mask_vrow[mask_x1[x + 1]],
                                                mask_vrow[mask_x1[x + 0]]);
                const __m256 mwx = _mm256_loadu_ps(mask_wx + x);
                const __m256 m = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_sub_ps(m1, m0), mwx, m0), vzero), vone);
                const __m256 bg_raw = _mm256_min_ps(_mm256_max_ps(_mm256_fnmadd_ps(vsup, m, vone), vzero), vone);
                const __m256 vbw = _mm256_mul_ps(bg_raw, bg_raw);
                alignas(32) float bw[8];
                _mm256_store_ps(bw, vbw);
                for (int k = 0; k < 8; ++k) {
                    const float w = bw[k];
                    const size_t rgb_idx = static_cast<size_t>(x + k) * kRgbChannels;
                    const size_t pm_idx = static_cast<size_t>(x + k) * kRgbaChannels;
                    dst_premul_rgba[pm_idx + 0] = src_rgb[rgb_idx + 0] * w;
                    dst_premul_rgba[pm_idx + 1] = src_rgb[rgb_idx + 1] * w;
                    dst_premul_rgba[pm_idx + 2] = src_rgb[rgb_idx + 2] * w;
                    dst_premul_rgba[pm_idx + 3] = w;
                }
            }
            for (; x < width; ++x) {
                const float m = std::clamp(lerp_f(mask_vrow[mask_x0[x]], mask_vrow[mask_x1[x]], mask_wx[x]), 0.0F, 1.0F);
                const float bg_raw = std::clamp(1.0F - suppress * m, 0.0F, 1.0F);
                const float bw = bg_raw * bg_raw;
                const size_t rgb_idx = static_cast<size_t>(x) * kRgbChannels;
                const size_t pm_idx = static_cast<size_t>(x) * kRgbaChannels;
                dst_premul_rgba[pm_idx + 0] = src_rgb[rgb_idx + 0] * bw;
                dst_premul_rgba[pm_idx + 1] = src_rgb[rgb_idx + 1] * bw;
                dst_premul_rgba[pm_idx + 2] = src_rgb[rgb_idx + 2] * bw;
                dst_premul_rgba[pm_idx + 3] = bw;
            }
        }

        void normalize_blur_rgb_avx512(const float* premul_rgba,
                                       float* blurred_rgb,
                                       size_t pixels,
                                       float weight_min,
                                       float inv_blend) {
            const __m128 vzero = _mm_setzero_ps();
            const __m128 vone = _mm_set1_ps(1.0F);
            const __m128 vwmin = _mm_set1_ps(weight_min);
            const __m128 vinv_blend = _mm_set1_ps(inv_blend);
            size_t i = 0;
            // Process 4 pixels at a time; require i + 4 < pixels so 4-float load/store on 3-ch RGB never over-reads.
            for (; i + 4 < pixels; i += 4) {
                const float* pm = premul_rgba + i * kRgbaChannels;
                const __m128 p0 = _mm_loadu_ps(pm + 0);
                const __m128 p1 = _mm_loadu_ps(pm + 4);
                const __m128 p2 = _mm_loadu_ps(pm + 8);
                const __m128 p3 = _mm_loadu_ps(pm + 12);
                const __m128 w01 = _mm_unpackhi_ps(p0, p1);
                const __m128 w23 = _mm_unpackhi_ps(p2, p3);
                const __m128 wb = _mm_movehl_ps(w23, w01);
                const __m128 mask = _mm_cmpgt_ps(wb, vwmin);
                if (_mm_movemask_ps(mask) == 0)
                    continue;
                const __m128 safe_wb = _mm_blendv_ps(vone, wb, mask);
                const __m128 inv_w = _mm_div_ps(vone, safe_wb);
                const __m128 t =
                    _mm_and_ps(mask, _mm_min_ps(_mm_max_ps(_mm_mul_ps(wb, vinv_blend), vzero), vone));

                float* dst = blurred_rgb + i * kRgbChannels;
                const __m128 fb0 = _mm_loadu_ps(dst + 0);
                const __m128 fb1 = _mm_loadu_ps(dst + 3);
                const __m128 fb2 = _mm_loadu_ps(dst + 6);
                const __m128 fb3 = _mm_loadu_ps(dst + 9);
                const __m128 o0 =
                    _mm_fmadd_ps(_mm_shuffle_ps(t, t, 0x00), _mm_fmsub_ps(p0, _mm_shuffle_ps(inv_w, inv_w, 0x00), fb0), fb0);
                const __m128 o1 =
                    _mm_fmadd_ps(_mm_shuffle_ps(t, t, 0x55), _mm_fmsub_ps(p1, _mm_shuffle_ps(inv_w, inv_w, 0x55), fb1), fb1);
                const __m128 o2 =
                    _mm_fmadd_ps(_mm_shuffle_ps(t, t, 0xAA), _mm_fmsub_ps(p2, _mm_shuffle_ps(inv_w, inv_w, 0xAA), fb2), fb2);
                const __m128 o3 =
                    _mm_fmadd_ps(_mm_shuffle_ps(t, t, 0xFF), _mm_fmsub_ps(p3, _mm_shuffle_ps(inv_w, inv_w, 0xFF), fb3), fb3);
                const __m128 o3_safe = _mm_blend_ps(o3, fb3, 0x8);
                _mm_storeu_ps(dst + 0, o0);
                _mm_storeu_ps(dst + 3, o1);
                _mm_storeu_ps(dst + 6, o2);
                _mm_storeu_ps(dst + 9, o3_safe);
            }
            for (; i < pixels; ++i) {
                const size_t pm_idx = i * kRgbaChannels;
                const size_t rgb_idx = i * kRgbChannels;
                const float wb = premul_rgba[pm_idx + 3];
                if (wb > weight_min) {
                    const float inv_w = 1.0F / wb;
                    const float t = std::clamp(wb * inv_blend, 0.0F, 1.0F);
                    const float fb0 = blurred_rgb[rgb_idx + 0];
                    const float fb1 = blurred_rgb[rgb_idx + 1];
                    const float fb2 = blurred_rgb[rgb_idx + 2];
                    blurred_rgb[rgb_idx + 0] = fb0 + t * (premul_rgba[pm_idx + 0] * inv_w - fb0);
                    blurred_rgb[rgb_idx + 1] = fb1 + t * (premul_rgba[pm_idx + 1] * inv_w - fb1);
                    blurred_rgb[rgb_idx + 2] = fb2 + t * (premul_rgba[pm_idx + 2] * inv_w - fb2);
                }
            }
        }

        void upsample_mask_row_q15_avx512(const float* mask_row,
                                          int mask_w,
                                          const int* x0,
                                          const int* x1,
                                          const float* wx,
                                          int width,
                                          int16_t* dst_q15) {
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vone = _mm256_set1_ps(1.0F);
            const __m256 v32767 = _mm256_set1_ps(32767.0F);
            const __m256 vhalf = _mm256_set1_ps(0.5F);
            const __m256i vnot7 = _mm256_set1_epi32(~7);
            const int mask_max_base = mask_w - 8;
            int x = 0;
            for (; x + 8 <= width; x += 8) {
                __m256 m0, m1;
                if (mask_max_base >= 0) [[likely]] {
                    const int m_base = std::min(x0[x], mask_max_base);
                    const __m256i vbase = _mm256_set1_epi32(m_base);
                    const __m256i off0 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x0 + x)), vbase);
                    const __m256i off1 = _mm256_sub_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x1 + x)), vbase);
                    if (_mm256_testz_si256(_mm256_or_si256(off0, off1), vnot7)) [[likely]] {
                        const __m256 mwin = _mm256_loadu_ps(mask_row + m_base);
                        m0 = _mm256_permutevar8x32_ps(mwin, off0);
                        m1 = _mm256_permutevar8x32_ps(mwin, off1);
                    } else {
                        gather_mask_pair_avx2(mask_row, x0, x1, x, m0, m1);
                    }
                } else {
                    gather_mask_pair_avx2(mask_row, x0, x1, x, m0, m1);
                }
                const __m256 vwx = _mm256_loadu_ps(wx + x);
                __m256 m = _mm256_fmadd_ps(_mm256_sub_ps(m1, m0), vwx, m0);
                m = _mm256_min_ps(_mm256_max_ps(m, vzero), vone);
                const __m256i q32 = _mm256_cvttps_epi32(_mm256_fmadd_ps(m, v32767, vhalf));
                const __m256i q16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q32, q32), 0xD8);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_q15 + x), _mm256_castsi256_si128(q16));
            }
            for (; x < width; ++x) {
                const float m = std::clamp(lerp_f(mask_row[x0[x]], mask_row[x1[x]], wx[x]), 0.0F, 1.0F);
                dst_q15[x] = static_cast<int16_t>(static_cast<int>(m * 32767.0F + 0.5F));
            }
        }

        void upsample_rgb_row_u8_avx512(const float* rgb_row,
                                        int bg_w,
                                        const int* x0,
                                        const int* x1,
                                        const float* wx,
                                        int width,
                                        uint8_t* dst_rgba) {
            if (bg_w <= 512) {
                alignas(32) float br[512], bg[512], bb[512];
                for (int i = 0; i < bg_w; ++i) {
                    const size_t idx = static_cast<size_t>(i) * kRgbChannels;
                    br[i] = rgb_row[idx + 0];
                    bg[i] = rgb_row[idx + 1];
                    bb[i] = rgb_row[idx + 2];
                }
                const __m256 vzero = _mm256_setzero_ps();
                const __m256 v255 = _mm256_set1_ps(255.0F);
                const __m256 vhalf = _mm256_set1_ps(0.5F);
                const __m256i vnot7 = _mm256_set1_epi32(~7);
                const __m256i valpha255 = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
                const int bg_max_base = bg_w - 8;
                int x = 0;
                for (; x + 8 <= width; x += 8) {
                    __m256 r0, r1, g0, g1, b0, b1;
                    if (bg_max_base >= 0) [[likely]] {
                        const int b_base = std::min(x0[x], bg_max_base);
                        const __m256i vbase = _mm256_set1_epi32(b_base);
                        const __m256i boff0 = _mm256_sub_epi32(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x0 + x)), vbase);
                        const __m256i boff1 = _mm256_sub_epi32(
                            _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(x1 + x)), vbase);
                        if (_mm256_testz_si256(_mm256_or_si256(boff0, boff1), vnot7)) [[likely]] {
                            const __m256 wr = _mm256_loadu_ps(br + b_base);
                            const __m256 wg = _mm256_loadu_ps(bg + b_base);
                            const __m256 wb = _mm256_loadu_ps(bb + b_base);
                            r0 = _mm256_permutevar8x32_ps(wr, boff0);
                            r1 = _mm256_permutevar8x32_ps(wr, boff1);
                            g0 = _mm256_permutevar8x32_ps(wg, boff0);
                            g1 = _mm256_permutevar8x32_ps(wg, boff1);
                            b0 = _mm256_permutevar8x32_ps(wb, boff0);
                            b1 = _mm256_permutevar8x32_ps(wb, boff1);
                        } else {
                            gather_mask_pair_avx2(br, x0, x1, x, r0, r1);
                            gather_mask_pair_avx2(bg, x0, x1, x, g0, g1);
                            gather_mask_pair_avx2(bb, x0, x1, x, b0, b1);
                        }
                    } else {
                        gather_mask_pair_avx2(br, x0, x1, x, r0, r1);
                        gather_mask_pair_avx2(bg, x0, x1, x, g0, g1);
                        gather_mask_pair_avx2(bb, x0, x1, x, b0, b1);
                    }
                    const __m256 bwx = _mm256_loadu_ps(wx + x);
                    const __m256 vr = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_sub_ps(r1, r0), bwx, r0), vzero), v255);
                    const __m256 vg = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_sub_ps(g1, g0), bwx, g0), vzero), v255);
                    const __m256 vb = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(_mm256_sub_ps(b1, b0), bwx, b0), vzero), v255);
                    const __m256i ir = _mm256_cvttps_epi32(_mm256_add_ps(vr, vhalf));
                    const __m256i ig = _mm256_cvttps_epi32(_mm256_add_ps(vg, vhalf));
                    const __m256i ib = _mm256_cvttps_epi32(_mm256_add_ps(vb, vhalf));
                    const __m256i packed = _mm256_or_si256(_mm256_or_si256(ir, _mm256_slli_epi32(ig, 8)),
                                                           _mm256_or_si256(_mm256_slli_epi32(ib, 16), valpha255));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(dst_rgba + static_cast<size_t>(x) * 4), packed);
                }
                for (; x < width; ++x) {
                    const float w = wx[x];
                    const size_t px = static_cast<size_t>(x) * 4;
                    dst_rgba[px + 0] = float_to_u8(lerp_f(br[x0[x]], br[x1[x]], w));
                    dst_rgba[px + 1] = float_to_u8(lerp_f(bg[x0[x]], bg[x1[x]], w));
                    dst_rgba[px + 2] = float_to_u8(lerp_f(bb[x0[x]], bb[x1[x]], w));
                    dst_rgba[px + 3] = 255;
                }
                return;
            }
            for (int x = 0; x < width; ++x) {
                const size_t i0 = static_cast<size_t>(x0[x]) * kRgbChannels;
                const size_t i1 = static_cast<size_t>(x1[x]) * kRgbChannels;
                const float w = wx[x];
                const size_t px = static_cast<size_t>(x) * 4;
                dst_rgba[px + 0] = float_to_u8(lerp_f(rgb_row[i0 + 0], rgb_row[i1 + 0], w));
                dst_rgba[px + 1] = float_to_u8(lerp_f(rgb_row[i0 + 1], rgb_row[i1 + 1], w));
                dst_rgba[px + 2] = float_to_u8(lerp_f(rgb_row[i0 + 2], rgb_row[i1 + 2], w));
                dst_rgba[px + 3] = 255;
            }
        }

        void composite_cached_replace_row_avx512(const uint8_t* fg_row,
                                                 const uint8_t* bg_row,
                                                 uint8_t* out_row,
                                                 int width,
                                                 const int16_t* mask_row0,
                                                 const int16_t* mask_row1,
                                                 float mask_wy) {
            const int16_t mwy_q15 = static_cast<int16_t>(std::clamp(mask_wy, 0.0F, 1.0F) * 32767.0F + 0.5F);
            const __m128i vmwy = _mm_set1_epi16(mwy_q15);
            const __m128i v32767_128 = _mm_set1_epi16(32767);
            const __m128i vzero_128 = _mm_setzero_si128();
            const __m256i vzero_i = _mm256_setzero_si256();
            const __m256i valpha255 = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
            const __m256i shuf_lo = _mm256_setr_epi8(
                0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11);
            const __m256i shuf_hi = _mm256_setr_epi8(
                4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15);

            int x = 0;
            for (; x + 8 <= width; x += 8) {
                const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask_row0 + x));
                const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask_row1 + x));
                const __m128i a_q15 = _mm_add_epi16(m0, _mm_mulhrs_epi16(_mm_sub_epi16(m1, m0), vmwy));

                if (_mm_movemask_epi8(_mm_cmpeq_epi16(a_q15, v32767_128)) == 0xFFFF) {
                    const __m256i fg_px =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(fg_px, valpha255));
                    continue;
                }
                if (_mm_movemask_epi8(_mm_cmpeq_epi16(a_q15, vzero_128)) == 0xFFFF) {
                    const __m256i bg_px =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_row + static_cast<size_t>(x) * 4));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(bg_px, valpha255));
                    continue;
                }

                const __m256i a_dup = _mm256_broadcastsi128_si256(a_q15);
                const __m256i a_lo = _mm256_shuffle_epi8(a_dup, shuf_lo);
                const __m256i a_hi = _mm256_shuffle_epi8(a_dup, shuf_hi);

                const __m256i fg_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                const __m256i bg_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_row + static_cast<size_t>(x) * 4));
                const __m256i fg_lo = _mm256_unpacklo_epi8(fg_px, vzero_i);
                const __m256i fg_hi = _mm256_unpackhi_epi8(fg_px, vzero_i);
                const __m256i bg_lo = _mm256_unpacklo_epi8(bg_px, vzero_i);
                const __m256i bg_hi = _mm256_unpackhi_epi8(bg_px, vzero_i);

                const __m256i out_lo =
                    _mm256_add_epi16(bg_lo, _mm256_mulhrs_epi16(_mm256_sub_epi16(fg_lo, bg_lo), a_lo));
                const __m256i out_hi =
                    _mm256_add_epi16(bg_hi, _mm256_mulhrs_epi16(_mm256_sub_epi16(fg_hi, bg_hi), a_hi));
                _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                    _mm256_or_si256(_mm256_packus_epi16(out_lo, out_hi), valpha255));
            }
            const float inv32767 = 1.0F / 32767.0F;
            for (; x < width; ++x) {
                const float alpha = std::clamp(
                    lerp_f(static_cast<float>(mask_row0[x]) * inv32767, static_cast<float>(mask_row1[x]) * inv32767, mask_wy),
                    0.0F,
                    1.0F);
                const size_t px = static_cast<size_t>(x) * 4;
                for (size_t c = 0; c < 3; ++c) {
                    const float bg = static_cast<float>(bg_row[px + c]);
                    out_row[px + c] = float_to_u8(bg + alpha * (static_cast<float>(fg_row[px + c]) - bg));
                }
                out_row[px + 3] = 255;
            }
        }

        void composite_cached_blur_row_avx512(const uint8_t* fg_row,
                                              uint8_t* out_row,
                                              int width,
                                              const int16_t* mask_row0,
                                              const int16_t* mask_row1,
                                              float mask_wy,
                                              const uint8_t* bg_row0,
                                              const uint8_t* bg_row1,
                                              float bg_wy) {
            const int16_t bwy_q15 = static_cast<int16_t>(std::clamp(bg_wy, 0.0F, 1.0F) * 32767.0F + 0.5F);
            if (bg_row0 == bg_row1 || bwy_q15 == 0) {
                composite_cached_replace_row_avx512(fg_row, bg_row0, out_row, width, mask_row0, mask_row1, mask_wy);
                return;
            }
            const int16_t mwy_q15 = static_cast<int16_t>(std::clamp(mask_wy, 0.0F, 1.0F) * 32767.0F + 0.5F);
            const __m128i vmwy = _mm_set1_epi16(mwy_q15);
            const __m256i vbwy = _mm256_set1_epi16(bwy_q15);
            const __m128i v32767_128 = _mm_set1_epi16(32767);
            const __m128i vzero_128 = _mm_setzero_si128();
            const __m256i vzero_i = _mm256_setzero_si256();
            const __m256i v32_16 = _mm256_set1_epi16(32);
            const __m256i valpha255 = _mm256_set1_epi32(static_cast<int>(0xFF000000u));
            const __m256i shuf_lo = _mm256_setr_epi8(
                0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 8, 9, 8, 9, 8, 9, 8, 9, 10, 11, 10, 11, 10, 11, 10, 11);
            const __m256i shuf_hi = _mm256_setr_epi8(
                4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7, 12, 13, 12, 13, 12, 13, 12, 13, 14, 15, 14, 15, 14, 15, 14, 15);

            int x = 0;
            for (; x + 8 <= width; x += 8) {
                const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask_row0 + x));
                const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mask_row1 + x));
                const __m128i a_q15 = _mm_add_epi16(m0, _mm_mulhrs_epi16(_mm_sub_epi16(m1, m0), vmwy));

                if (_mm_movemask_epi8(_mm_cmpeq_epi16(a_q15, v32767_128)) == 0xFFFF) {
                    const __m256i fg_px =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(fg_px, valpha255));
                    continue;
                }

                const __m256i b0_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_row0 + static_cast<size_t>(x) * 4));
                const __m256i b1_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(bg_row1 + static_cast<size_t>(x) * 4));
                const __m256i b0_lo = _mm256_slli_epi16(_mm256_unpacklo_epi8(b0_px, vzero_i), 6);
                const __m256i b0_hi = _mm256_slli_epi16(_mm256_unpackhi_epi8(b0_px, vzero_i), 6);
                const __m256i b1_lo = _mm256_slli_epi16(_mm256_unpacklo_epi8(b1_px, vzero_i), 6);
                const __m256i b1_hi = _mm256_slli_epi16(_mm256_unpackhi_epi8(b1_px, vzero_i), 6);
                const __m256i bg_lo = _mm256_add_epi16(b0_lo, _mm256_mulhrs_epi16(_mm256_sub_epi16(b1_lo, b0_lo), vbwy));
                const __m256i bg_hi = _mm256_add_epi16(b0_hi, _mm256_mulhrs_epi16(_mm256_sub_epi16(b1_hi, b0_hi), vbwy));

                if (_mm_movemask_epi8(_mm_cmpeq_epi16(a_q15, vzero_128)) == 0xFFFF) {
                    const __m256i lo_u8 = _mm256_srli_epi16(_mm256_add_epi16(bg_lo, v32_16), 6);
                    const __m256i hi_u8 = _mm256_srli_epi16(_mm256_add_epi16(bg_hi, v32_16), 6);
                    _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                        _mm256_or_si256(_mm256_packus_epi16(lo_u8, hi_u8), valpha255));
                    continue;
                }

                const __m256i a_dup = _mm256_broadcastsi128_si256(a_q15);
                const __m256i a_lo = _mm256_shuffle_epi8(a_dup, shuf_lo);
                const __m256i a_hi = _mm256_shuffle_epi8(a_dup, shuf_hi);

                const __m256i fg_px =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i_u*>(fg_row + static_cast<size_t>(x) * 4));
                const __m256i fg_lo = _mm256_slli_epi16(_mm256_unpacklo_epi8(fg_px, vzero_i), 6);
                const __m256i fg_hi = _mm256_slli_epi16(_mm256_unpackhi_epi8(fg_px, vzero_i), 6);

                const __m256i out_lo =
                    _mm256_add_epi16(bg_lo, _mm256_mulhrs_epi16(_mm256_sub_epi16(fg_lo, bg_lo), a_lo));
                const __m256i out_hi =
                    _mm256_add_epi16(bg_hi, _mm256_mulhrs_epi16(_mm256_sub_epi16(fg_hi, bg_hi), a_hi));
                const __m256i lo_u8 = _mm256_srli_epi16(_mm256_add_epi16(out_lo, v32_16), 6);
                const __m256i hi_u8 = _mm256_srli_epi16(_mm256_add_epi16(out_hi, v32_16), 6);
                _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(out_row + static_cast<size_t>(x) * 4),
                                    _mm256_or_si256(_mm256_packus_epi16(lo_u8, hi_u8), valpha255));
            }
            const float inv32767 = 1.0F / 32767.0F;
            for (; x < width; ++x) {
                const float alpha = std::clamp(
                    lerp_f(static_cast<float>(mask_row0[x]) * inv32767, static_cast<float>(mask_row1[x]) * inv32767, mask_wy),
                    0.0F,
                    1.0F);
                const size_t px = static_cast<size_t>(x) * 4;
                for (size_t c = 0; c < 3; ++c) {
                    const float bg = lerp_f(static_cast<float>(bg_row0[px + c]), static_cast<float>(bg_row1[px + c]), bg_wy);
                    out_row[px + c] = float_to_u8(bg + alpha * (static_cast<float>(fg_row[px + c]) - bg));
                }
                out_row[px + 3] = 255;
            }
        }

        void upsample_f32_row_avx512(const float* src_row,
                                     int /*src_w*/,
                                     const int* x0,
                                     const int* x1,
                                     const float* wx,
                                     int width,
                                     float* dst) {
            int x = 0;
            for (; x + 8 <= width; x += 8) {
                const __m256 v0 = _mm256_set_ps(src_row[x0[x + 7]], src_row[x0[x + 6]], src_row[x0[x + 5]],
                                                src_row[x0[x + 4]], src_row[x0[x + 3]], src_row[x0[x + 2]],
                                                src_row[x0[x + 1]], src_row[x0[x + 0]]);
                const __m256 v1 = _mm256_set_ps(src_row[x1[x + 7]], src_row[x1[x + 6]], src_row[x1[x + 5]],
                                                src_row[x1[x + 4]], src_row[x1[x + 3]], src_row[x1[x + 2]],
                                                src_row[x1[x + 1]], src_row[x1[x + 0]]);
                const __m256 vw = _mm256_loadu_ps(wx + x);
                _mm256_storeu_ps(dst + x, _mm256_fmadd_ps(_mm256_sub_ps(v1, v0), vw, v0));
            }
            for (; x < width; ++x) dst[x] = lerp_f(src_row[x0[x]], src_row[x1[x]], wx[x]);
        }

        void eval_guided_mask_row_q15_avx512(const uint8_t* fg_row,
                                             const float* a0,
                                             const float* a1,
                                             const float* b0,
                                             const float* b1,
                                             float wy,
                                             int width,
                                             int16_t* dst_q15) {
            const __m512 vwy = _mm512_set1_ps(wy);
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 vone = _mm512_set1_ps(1.0F);
            const __m512 vscale = _mm512_set1_ps(32767.0F);
            const __m512 vhalf = _mm512_set1_ps(0.5F);
            const __m512 vlr = _mm512_set1_ps(kLumaR);
            const __m512 vlg = _mm512_set1_ps(kLumaG);
            const __m512 vlb = _mm512_set1_ps(kLumaB);
            const __m512i vmask8 = _mm512_set1_epi32(0xFF);
            int x = 0;
            for (; x + 16 <= width; x += 16) {
                const __m512 va0 = _mm512_loadu_ps(a0 + x);
                const __m512 va1 = _mm512_loadu_ps(a1 + x);
                const __m512 vb0 = _mm512_loadu_ps(b0 + x);
                const __m512 vb1 = _mm512_loadu_ps(b1 + x);
                const __m512 a = _mm512_fmadd_ps(_mm512_sub_ps(va1, va0), vwy, va0);
                const __m512 b = _mm512_fmadd_ps(_mm512_sub_ps(vb1, vb0), vwy, vb0);
                __m512 alpha = b;
                if (_mm512_cmp_ps_mask(a, vzero, _CMP_NEQ_UQ) != 0) {
                    const __m512i fg_px = _mm512_loadu_si512(fg_row + static_cast<size_t>(x) * 4);
                    const __m512 r = _mm512_cvtepi32_ps(_mm512_and_si512(fg_px, vmask8));
                    const __m512 g = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(fg_px, 8), vmask8));
                    const __m512 bl = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(fg_px, 16), vmask8));
                    const __m512 luma = _mm512_fmadd_ps(bl, vlb, _mm512_fmadd_ps(g, vlg, _mm512_mul_ps(r, vlr)));
                    alpha = _mm512_fmadd_ps(a, luma, b);
                }
                alpha = _mm512_min_ps(_mm512_max_ps(alpha, vzero), vone);
                const __m512i q32 = _mm512_cvttps_epi32(_mm512_fmadd_ps(alpha, vscale, vhalf));
                const __m256i q16 = _mm512_cvtsepi32_epi16(q32);
                _mm256_storeu_si256(reinterpret_cast<__m256i_u*>(dst_q15 + x), q16);
            }
            for (; x < width; ++x) {
                const float a = lerp_f(a0[x], a1[x], wy);
                const float b = lerp_f(b0[x], b1[x], wy);
                float alpha = b;
                if (a != 0.0F) {
                    const size_t px = static_cast<size_t>(x) * 4;
                    const float luma = static_cast<float>(fg_row[px + 0]) * kLumaR +
                                       static_cast<float>(fg_row[px + 1]) * kLumaG +
                                       static_cast<float>(fg_row[px + 2]) * kLumaB;
                    alpha = a * luma + b;
                }
                alpha = std::clamp(alpha, 0.0F, 1.0F);
                dst_q15[x] = static_cast<int16_t>(static_cast<int>(alpha * 32767.0F + 0.5F));
            }
        }

        const EffectsOps kAvx512Ops{
            &all_finite_avx512,
            &horizontal_blur_rgb_avx512,
            &vertical_blur_rgb_avx512,
            &horizontal_blur_rgba_avx512,
            &vertical_blur_rgba_avx512,
            &box_filter_1ch_avx512,
            &downsample_rgba_to_rgb_avx512,
            &downsample_rgba_to_luma_avx512,
            &composite_row_from_rgb_avx512,
            &composite_row_from_rgba_avx512,
            &resize_rgba_to_planar_chw_avx512,
            &conv1x1_nchw_avx512,
            &conv1x1_q8_nchw_avx512,
            &depthwise_conv_nchw_avx512,
            &conv3x3_s2_nchw_avx512,
            &resize_bilinear_nchw_avx512,
            &add_nchw_avx512,
            &mul_channel_nchw_avx512,
            &global_avg_pool_nchw_avx512,
            &guided_filter_coeffs_avx512,
            &guided_filter_ema_avx512,
            &premul_blur_row_avx512,
            &normalize_blur_rgb_avx512,
            &upsample_mask_row_q15_avx512,
            &upsample_rgb_row_u8_avx512,
            &composite_cached_blur_row_avx512,
            &composite_cached_replace_row_avx512,
            &upsample_f32_row_avx512,
            &eval_guided_mask_row_q15_avx512,
        };
    } // namespace

    const EffectsOps& get_avx512_ops() noexcept { return kAvx512Ops; }

} // namespace dseg::detail
