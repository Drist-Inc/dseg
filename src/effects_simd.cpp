#include "dseg/test_hooks.hpp"
#include "effects_simd_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(DSEG_HAVE_DOTPROD) && defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(DSEG_HAVE_DOTPROD) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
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

        // =========================================================================
        // Scalar reference kernels
        // =========================================================================

        bool all_finite_scalar(const float* data, size_t count) {
            for (size_t i = 0; i < count; ++i) {
                if (!std::isfinite(data[i]))
                    return false;
            }
            return true;
        }

        struct ScalarIsaTag {};

        void horizontal_blur_rgb_scalar(const float* input, float* output, int width, int height, int radius) {
            horizontal_blur_impl<ScalarIsaTag, kRgbChannels>(input, output, width, height, radius);
        }

        void horizontal_blur_rgba_scalar(const float* input, float* output, int width, int height, int radius) {
            horizontal_blur_impl<ScalarIsaTag, kRgbaChannels>(input, output, width, height, radius);
        }

        void vertical_blur_scalar_n(const float* input,
                                    float* output,
                                    float* col_sum,
                                    int width,
                                    int height,
                                    int radius,
                                    size_t channels) {
            const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
            const size_t row_floats = static_cast<size_t>(width) * channels;
            std::fill_n(col_sum, row_floats, 0.0F);
            for (int y = -radius; y <= radius; ++y) {
                const float* src = input + static_cast<size_t>(std::clamp(y, 0, height - 1)) * row_floats;
                for (size_t i = 0; i < row_floats; ++i) col_sum[i] += src[i];
            }
            for (int y = 0; y < height; ++y) {
                float* dst = output + static_cast<size_t>(y) * row_floats;
                const float* leave = input + static_cast<size_t>(std::max(0, y - radius)) * row_floats;
                const float* enter = input + static_cast<size_t>(std::min(height - 1, y + radius + 1)) * row_floats;
                for (size_t i = 0; i < row_floats; ++i) {
                    dst[i] = col_sum[i] * normalization;
                    col_sum[i] += enter[i] - leave[i];
                }
            }
        }

        void
        vertical_blur_rgb_scalar(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_scalar_n(input, output, col_sum, width, height, radius, kRgbChannels);
        }

        void vertical_blur_rgba_scalar(const float* input,
                                       float* output,
                                       float* col_sum,
                                       int width,
                                       int height,
                                       int radius) {
            vertical_blur_scalar_n(input, output, col_sum, width, height, radius, kRgbaChannels);
        }

        void box_filter_1ch_scalar(const float* input,
                                   float* scratch,
                                   float* output,
                                   float* col_sum,
                                   int width,
                                   int height,
                                   int radius) {
            horizontal_blur_impl<ScalarIsaTag, 1>(input, scratch, width, height, radius);
            vertical_blur_scalar_n(scratch, output, col_sum, width, height, radius, 1);
        }

        void downsample_rgba_to_rgb_scalar(const uint8_t* rgba,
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
            const size_t row_stride = static_cast<size_t>(stride);
            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                float* out = dst_rgb + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * kRgbChannels;
                for (int x = 0; x < dst_w; ++x) {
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

        void downsample_rgba_to_luma_scalar(const uint8_t* rgba,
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
            const size_t row_stride = static_cast<size_t>(stride);
            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                float* out = dst_luma + static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                for (int x = 0; x < dst_w; ++x) {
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

        void composite_row_from_rgb_scalar(const uint8_t* fg_row,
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
            for (int i = 0; i < mask_w; ++i) mask_vrow[i] = lerp_f(mask_row0[i], mask_row1[i], mask_wy);
            for (int i = 0; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * kRgbChannels;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            for (int x = 0; x < width; ++x) {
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

        void composite_row_from_rgba_scalar(const uint8_t* fg_row,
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
            for (int i = 0; i < mask_w; ++i) mask_vrow[i] = lerp_f(mask_row0[i], mask_row1[i], mask_wy);
            for (int i = 0; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * 4;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            for (int x = 0; x < width; ++x) {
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

        void resize_rgba_to_planar_chw_scalar(const uint8_t* rgba,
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
            const size_t row_stride = static_cast<size_t>(stride);
            const size_t plane = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
            float* dst_r = dst_chw;
            float* dst_g = dst_chw + plane;
            float* dst_b = dst_chw + 2 * plane;
            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                for (int x = 0; x < dst_w; ++x) {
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

        void conv1x1_nchw_scalar(const float* input,
                                 const float* weights,
                                 const float* bias,
                                 float* output,
                                 int cin,
                                 int cout,
                                 int spatial,
                                 FusedActivation act) {
            const size_t s_count = static_cast<size_t>(spatial);
            const size_t cin_sz = static_cast<size_t>(cin);
            for (int oc = 0; oc < cout; ++oc) {
                const float b = bias ? bias[oc] : 0.0F;
                const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                float* out_row = output + static_cast<size_t>(oc) * s_count;
                std::fill_n(out_row, s_count, b);
                for (int ic = 0; ic < cin; ++ic) {
                    const float w = w_row[ic];
                    const float* in_row = input + static_cast<size_t>(ic) * s_count;
                    for (size_t s = 0; s < s_count; ++s) out_row[s] += w * in_row[s];
                }
                if (act != FusedActivation::None) {
                    for (size_t s = 0; s < s_count; ++s) out_row[s] = apply_activation_scalar(out_row[s], act);
                }
            }
        }

        void conv1x1_q8_nchw_scalar(const float* input,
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
            float x_min = input[0];
            float x_max = input[0];
            for (size_t i = 1; i < total_in; ++i) {
                const float v = input[i];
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

            const size_t cin_pad = (static_cast<size_t>(cin) + 3u) & ~size_t{3u};
            const size_t cin4 = cin_pad / 4u;
            const size_t s_tile = conv1x1_q8_tile_spatial(cin, spatial);

            for (size_t s0 = 0; s0 < s_count; s0 += s_tile) {
                const size_t s_len = std::min(s_tile, s_count - s0);
                // Pack [s_len, cin_pad] as [ic4, s, 4] in q_scratch.
                for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                    const size_t ic_base = ic4 * 4u;
                    uint8_t* dst = q_scratch + ic4 * s_len * 4u;
                    for (size_t s = 0; s < s_len; ++s) {
                        for (size_t k = 0; k < 4u; ++k) {
                            const size_t ic = ic_base + k;
                            if (ic < static_cast<size_t>(cin)) {
                                const float v = input[ic * s_count + s0 + s];
                                const float q = std::clamp((v - x_min) * inv_x_scale, 0.0F, 255.0F);
                                dst[s * 4u + k] = static_cast<uint8_t>(std::lrintf(q));
                            } else {
                                dst[s * 4u + k] = 0;
                            }
                        }
                    }
                }

                const int oc_blk_end = cout & ~7;
                for (int oc = 0; oc < cout; ++oc) {
                    const float ws = weight_scales[oc];
                    const float eff_scale = x_scale * ws;
                    const float eff_bias =
                        std::fma(x_min * ws, static_cast<float>(weight_col_sums[oc]), bias ? bias[oc] : 0.0F);
                    float* out_row = output + static_cast<size_t>(oc) * s_count + s0;
                    const bool in_blk8 = oc < oc_blk_end;
                    const int oc_blk = oc & ~7;
                    const int oc_sub = oc & 7;
                    const int8_t* w_base =
                        in_blk8 ? (weights_packed + static_cast<size_t>(oc_blk) * cin_pad + static_cast<size_t>(oc_sub) * 4u)
                                : (weights_packed + static_cast<size_t>(oc) * cin_pad);
                    const size_t w_step = in_blk8 ? 32u : 4u;

                    for (size_t s = 0; s < s_len; ++s) {
                        // Match the wrapping int32 SIMD accumulator even for very wide layers.
                        uint32_t acc = 0;
                        for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                            const int8_t* w_ptr = w_base + ic4 * w_step;
                            const uint8_t* x_ptr = q_scratch + (ic4 * s_len + s) * 4u;
                            acc += static_cast<int32_t>(x_ptr[0]) * static_cast<int32_t>(w_ptr[0]) +
                                   static_cast<int32_t>(x_ptr[1]) * static_cast<int32_t>(w_ptr[1]) +
                                   static_cast<int32_t>(x_ptr[2]) * static_cast<int32_t>(w_ptr[2]) +
                                   static_cast<int32_t>(x_ptr[3]) * static_cast<int32_t>(w_ptr[3]);
                        }
                        // Match the fused rounding of the SIMD Q8 epilogue.
                        const float dot = static_cast<float>(static_cast<int32_t>(acc));
                        const float val = std::fma(dot, eff_scale, eff_bias);
                        out_row[s] = act == FusedActivation::HardSwish
                                         ? val * std::clamp(std::fma(val, kInvSix, 0.5F), 0.0F, 1.0F)
                                         : apply_activation_scalar(val, act);
                    }
                }
            }
        }

        void depthwise_conv_nchw_scalar(const float* input,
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
            for (int c = 0; c < channels; ++c) {
                const float* in_c = input + static_cast<size_t>(c) * in_plane;
                const float* w_c = weights + static_cast<size_t>(c) * k_plane;
                float* out_c = output + static_cast<size_t>(c) * out_plane;
                const float b = bias ? bias[c] : 0.0F;
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy * sh - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    for (int ox = 0; ox < out_w; ++ox) {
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
                    }
                }
            }
        }

        void conv3x3_s2_nchw_scalar(const float* input,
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
            for (int oc = 0; oc < cout; ++oc) {
                const float b = bias ? bias[oc] : 0.0F;
                float* out_c = output + static_cast<size_t>(oc) * out_plane;
                const float* w_oc = weights + static_cast<size_t>(oc) * static_cast<size_t>(cin) * 9;
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy * 2 - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    for (int ox = 0; ox < out_w; ++ox) {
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
                    }
                }
            }
        }

        void resize_bilinear_nchw_scalar(const float* input,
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
            for (int c = 0; c < channels; ++c) {
                const float* in_c = input + static_cast<size_t>(c) * in_plane;
                float* out_c = output + static_cast<size_t>(c) * out_plane;
                for (int y = 0; y < out_h; ++y) {
                    const float* r0 = in_c + static_cast<size_t>(y0[y]) * static_cast<size_t>(in_w);
                    const float* r1 = in_c + static_cast<size_t>(y1[y]) * static_cast<size_t>(in_w);
                    const float fwy = wy[y];
                    float* dst = out_c + static_cast<size_t>(y) * static_cast<size_t>(out_w);
                    for (int x = 0; x < out_w; ++x) {
                        const int ix0 = x0[x];
                        const int ix1 = x1[x];
                        const float fwx = wx[x];
                        const float top = lerp_f(r0[ix0], r0[ix1], fwx);
                        const float bot = lerp_f(r1[ix0], r1[ix1], fwx);
                        dst[x] = lerp_f(top, bot, fwy);
                    }
                }
            }
        }

        void add_nchw_scalar(const float* a, const float* b, float* out, size_t count, bool relu) {
            if (relu) {
                for (size_t i = 0; i < count; ++i) {
                    const float v = a[i] + b[i];
                    out[i] = v > 0.0F ? v : 0.0F;
                }
            } else {
                for (size_t i = 0; i < count; ++i) out[i] = a[i] + b[i];
            }
        }

        void mul_channel_nchw_scalar(const float* input,
                                     const float* scale,
                                     float* output,
                                     int channels,
                                     size_t plane) {
            for (int c = 0; c < channels; ++c) {
                const float s = scale[c];
                const float* src = input + static_cast<size_t>(c) * plane;
                float* dst = output + static_cast<size_t>(c) * plane;
                for (size_t i = 0; i < plane; ++i) dst[i] = src[i] * s;
            }
        }

        void global_avg_pool_nchw_scalar(const float* input, float* output, int channels, size_t plane) {
            const float inv = 1.0F / static_cast<float>(plane);
            for (int c = 0; c < channels; ++c) {
                const float* src = input + static_cast<size_t>(c) * plane;
                float sum = 0.0F;
                for (size_t i = 0; i < plane; ++i) sum += src[i];
                output[c] = sum * inv;
            }
        }

        void guided_filter_coeffs_scalar(const float* mean_i,
                                         const float* mean_p,
                                         const float* mean_ip,
                                         const float* mean_ii,
                                         float* out_a,
                                         float* out_b,
                                         size_t count,
                                         float eps) {
            for (size_t i = 0; i < count; ++i) {
                const float mi = mean_i[i];
                const float mp = mean_p[i];
                const float var_i = std::max(mean_ii[i] - mi * mi, 0.0F);
                const float cov_ip = mean_ip[i] - mi * mp;
                const float a = cov_ip / (var_i + eps);
                out_a[i] = a;
                out_b[i] = mp - a * mi;
            }
        }

        void guided_filter_ema_scalar(const float* mean_a,
                                      const float* mean_b,
                                      const float* guide,
                                      float* ema_mask,
                                      size_t count,
                                      bool has_ema,
                                      float delta_low,
                                      float inv_delta_span,
                                      float beta_min) {
            if (!has_ema) {
                for (size_t i = 0; i < count; ++i)
                    ema_mask[i] = std::clamp(mean_a[i] * guide[i] + mean_b[i], 0.0F, 1.0F);
                return;
            }
            const float one_minus_beta_min = 1.0F - beta_min;
            for (size_t i = 0; i < count; ++i) {
                const float cur = std::clamp(mean_a[i] * guide[i] + mean_b[i], 0.0F, 1.0F);
                const float prev = ema_mask[i];
                const float delta = std::abs(cur - prev);
                const float t = std::clamp((delta - delta_low) * inv_delta_span, 0.0F, 1.0F);
                const float beta = beta_min + one_minus_beta_min * t * t;
                ema_mask[i] = std::clamp(prev + beta * (cur - prev), 0.0F, 1.0F);
            }
        }

        void premul_blur_row_scalar(const float* src_rgb,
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
            for (int i = 0; i < mask_w; ++i) mask_vrow[i] = lerp_f(mask_row0[i], mask_row1[i], mask_wy);
            for (int x = 0; x < width; ++x) {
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

        void normalize_blur_rgb_scalar(const float* premul_rgba,
                                       float* blurred_rgb,
                                       size_t pixels,
                                       float weight_min,
                                       float inv_blend) {
            for (size_t i = 0; i < pixels; ++i) {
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

        void upsample_mask_row_q15_scalar(const float* mask_row,
                                          int /*mask_w*/,
                                          const int* x0,
                                          const int* x1,
                                          const float* wx,
                                          int width,
                                          int16_t* dst_q15) {
            for (int x = 0; x < width; ++x) {
                const float m = std::clamp(lerp_f(mask_row[x0[x]], mask_row[x1[x]], wx[x]), 0.0F, 1.0F);
                dst_q15[x] = static_cast<int16_t>(static_cast<int>(m * 32767.0F + 0.5F));
            }
        }

        void upsample_rgb_row_u8_scalar(const float* rgb_row,
                                        int /*bg_w*/,
                                        const int* x0,
                                        const int* x1,
                                        const float* wx,
                                        int width,
                                        uint8_t* dst_rgba) {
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

        void composite_cached_blur_row_scalar(const uint8_t* fg_row,
                                              uint8_t* out_row,
                                              int width,
                                              const int16_t* mask_row0,
                                              const int16_t* mask_row1,
                                              float mask_wy,
                                              const uint8_t* bg_row0,
                                              const uint8_t* bg_row1,
                                              float bg_wy) {
            const float inv32767 = 1.0F / 32767.0F;
            for (int x = 0; x < width; ++x) {
                const float m0 = static_cast<float>(mask_row0[x]) * inv32767;
                const float m1 = static_cast<float>(mask_row1[x]) * inv32767;
                const float alpha = std::clamp(lerp_f(m0, m1, mask_wy), 0.0F, 1.0F);
                const size_t px = static_cast<size_t>(x) * 4;
                for (size_t c = 0; c < 3; ++c) {
                    const float bg = lerp_f(static_cast<float>(bg_row0[px + c]), static_cast<float>(bg_row1[px + c]), bg_wy);
                    out_row[px + c] = float_to_u8(bg + alpha * (static_cast<float>(fg_row[px + c]) - bg));
                }
                out_row[px + 3] = 255;
            }
        }

        void composite_cached_replace_row_scalar(const uint8_t* fg_row,
                                                 const uint8_t* bg_row,
                                                 uint8_t* out_row,
                                                 int width,
                                                 const int16_t* mask_row0,
                                                 const int16_t* mask_row1,
                                                 float mask_wy) {
            const float inv32767 = 1.0F / 32767.0F;
            for (int x = 0; x < width; ++x) {
                const float m0 = static_cast<float>(mask_row0[x]) * inv32767;
                const float m1 = static_cast<float>(mask_row1[x]) * inv32767;
                const float alpha = std::clamp(lerp_f(m0, m1, mask_wy), 0.0F, 1.0F);
                const size_t px = static_cast<size_t>(x) * 4;
                for (size_t c = 0; c < 3; ++c) {
                    const float bg = static_cast<float>(bg_row[px + c]);
                    out_row[px + c] = float_to_u8(bg + alpha * (static_cast<float>(fg_row[px + c]) - bg));
                }
                out_row[px + 3] = 255;
            }
        }

        void upsample_f32_row_scalar(const float* src_row,
                                     int /*src_w*/,
                                     const int* x0,
                                     const int* x1,
                                     const float* wx,
                                     int width,
                                     float* dst) {
            for (int x = 0; x < width; ++x) dst[x] = lerp_f(src_row[x0[x]], src_row[x1[x]], wx[x]);
        }

        void eval_guided_mask_row_q15_scalar(const uint8_t* fg_row,
                                             const float* a0,
                                             const float* a1,
                                             const float* b0,
                                             const float* b1,
                                             float wy,
                                             int width,
                                             int16_t* dst_q15) {
            for (int x = 0; x < width; ++x) {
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

        const EffectsOps kScalarOps{
            &all_finite_scalar,
            &horizontal_blur_rgb_scalar,
            &vertical_blur_rgb_scalar,
            &horizontal_blur_rgba_scalar,
            &vertical_blur_rgba_scalar,
            &box_filter_1ch_scalar,
            &downsample_rgba_to_rgb_scalar,
            &downsample_rgba_to_luma_scalar,
            &composite_row_from_rgb_scalar,
            &composite_row_from_rgba_scalar,
            &resize_rgba_to_planar_chw_scalar,
            &conv1x1_nchw_scalar,
            &conv1x1_q8_nchw_scalar,
            &depthwise_conv_nchw_scalar,
            &conv3x3_s2_nchw_scalar,
            &resize_bilinear_nchw_scalar,
            &add_nchw_scalar,
            &mul_channel_nchw_scalar,
            &global_avg_pool_nchw_scalar,
            &guided_filter_coeffs_scalar,
            &guided_filter_ema_scalar,
            &premul_blur_row_scalar,
            &normalize_blur_rgb_scalar,
            &upsample_mask_row_q15_scalar,
            &upsample_rgb_row_u8_scalar,
            &composite_cached_blur_row_scalar,
            &composite_cached_replace_row_scalar,
            &upsample_f32_row_scalar,
            &eval_guided_mask_row_q15_scalar,
        };

        // =========================================================================
        // Baseline SIMD kernels (SSE2 on x86_64, NEON on ARM64, SIMD128 on WASM)
        // =========================================================================

#if defined(__x86_64__) || defined(_M_X64)

        inline __m128i loadu_si128_bytes(const uint8_t* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
            return _mm_loadu_si128(reinterpret_cast<const __m128i_u*>(p));
#else
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
#endif
        }

        inline void storeu_si128_bytes(uint8_t* p, __m128i v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
            _mm_storeu_si128(reinterpret_cast<__m128i_u*>(p), v);
#else
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
#endif
        }

        inline __m128 apply_act_sse2(__m128 v, FusedActivation act) noexcept {
            if (act == FusedActivation::Relu)
                return _mm_max_ps(v, _mm_setzero_ps());
            if (act == FusedActivation::HardSwish) {
                const __m128 hs = _mm_min_ps(
                    _mm_max_ps(_mm_add_ps(_mm_mul_ps(v, _mm_set1_ps(kInvSix)), _mm_set1_ps(0.5F)), _mm_setzero_ps()),
                    _mm_set1_ps(1.0F));
                return _mm_mul_ps(v, hs);
            }
            return v;
        }

        bool all_finite_sse2(const float* data, size_t count) {
            const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
            __m128i bad = _mm_setzero_si128();
            size_t i = 0;
            for (; i + 4 <= count; i += 4) {
                const __m128i bits = _mm_castps_si128(_mm_loadu_ps(data + i));
                const __m128i exp = _mm_and_si128(bits, exp_mask);
                bad = _mm_or_si128(bad, _mm_cmpeq_epi32(exp, exp_mask));
            }
            if (_mm_movemask_epi8(bad) != 0)
                return false;
            for (; i < count; ++i) {
                if (!std::isfinite(data[i]))
                    return false;
            }
            return true;
        }

        void vertical_blur_sse2_n(const float* input,
                                  float* output,
                                  float* col_sum,
                                  int width,
                                  int height,
                                  int radius,
                                  size_t channels) {
            const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
            const __m128 vnorm = _mm_set1_ps(normalization);
            const size_t row_floats = static_cast<size_t>(width) * channels;
            std::fill_n(col_sum, row_floats, 0.0F);
            for (int y = -radius; y <= radius; ++y) {
                const float* src = input + static_cast<size_t>(std::clamp(y, 0, height - 1)) * row_floats;
                size_t i = 0;
                for (; i + 4 <= row_floats; i += 4) {
                    const __m128 s = _mm_loadu_ps(col_sum + i);
                    const __m128 v = _mm_loadu_ps(src + i);
                    _mm_storeu_ps(col_sum + i, _mm_add_ps(s, v));
                }
                for (; i < row_floats; ++i) col_sum[i] += src[i];
            }
            for (int y = 0; y < height; ++y) {
                float* dst = output + static_cast<size_t>(y) * row_floats;
                const float* leave = input + static_cast<size_t>(std::max(0, y - radius)) * row_floats;
                const float* enter = input + static_cast<size_t>(std::min(height - 1, y + radius + 1)) * row_floats;
                size_t i = 0;
                for (; i + 4 <= row_floats; i += 4) {
                    const __m128 s = _mm_loadu_ps(col_sum + i);
                    _mm_storeu_ps(dst + i, _mm_mul_ps(s, vnorm));
                    const __m128 e = _mm_loadu_ps(enter + i);
                    const __m128 l = _mm_loadu_ps(leave + i);
                    _mm_storeu_ps(col_sum + i, _mm_add_ps(s, _mm_sub_ps(e, l)));
                }
                for (; i < row_floats; ++i) {
                    dst[i] = col_sum[i] * normalization;
                    col_sum[i] += enter[i] - leave[i];
                }
            }
        }

        void
        vertical_blur_rgb_sse2(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_sse2_n(input, output, col_sum, width, height, radius, kRgbChannels);
        }

        void
        vertical_blur_rgba_sse2(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_sse2_n(input, output, col_sum, width, height, radius, kRgbaChannels);
        }

        void box_filter_1ch_sse2(const float* input,
                                 float* scratch,
                                 float* output,
                                 float* col_sum,
                                 int width,
                                 int height,
                                 int radius) {
            horizontal_blur_impl<ScalarIsaTag, 1>(input, scratch, width, height, radius);
            vertical_blur_sse2_n(scratch, output, col_sum, width, height, radius, 1);
        }

        void vinterp_mask_sse2(const float* row0, const float* row1, float wy, int count, float* dst) {
            const __m128 vwy = _mm_set1_ps(wy);
            int i = 0;
            for (; i + 4 <= count; i += 4) {
                const __m128 a = _mm_loadu_ps(row0 + i);
                const __m128 b = _mm_loadu_ps(row1 + i);
                _mm_storeu_ps(dst + i, _mm_add_ps(a, _mm_mul_ps(_mm_sub_ps(b, a), vwy)));
            }
            for (; i < count; ++i) dst[i] = lerp_f(row0[i], row1[i], wy);
        }

        void composite_blend_sse2(const uint8_t* fg_row,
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
                                  const float* bg_wx) {
            const __m128 vzero = _mm_setzero_ps();
            const __m128 vone = _mm_set1_ps(1.0F);
            const __m128 v255 = _mm_set1_ps(255.0F);
            const __m128 vhalf = _mm_set1_ps(0.5F);
            const __m128i vmask8 = _mm_set1_epi32(0xFF);
            const __m128i valpha255 = _mm_set1_epi32(static_cast<int>(0xFF000000u));

            int x = 0;
            for (; x + 4 <= width; x += 4) {
                const __m128 m0 = _mm_set_ps(mask_vrow[mask_x0[x + 3]],
                                             mask_vrow[mask_x0[x + 2]],
                                             mask_vrow[mask_x0[x + 1]],
                                             mask_vrow[mask_x0[x + 0]]);
                const __m128 m1 = _mm_set_ps(mask_vrow[mask_x1[x + 3]],
                                             mask_vrow[mask_x1[x + 2]],
                                             mask_vrow[mask_x1[x + 1]],
                                             mask_vrow[mask_x1[x + 0]]);
                const __m128 mwx = _mm_loadu_ps(mask_wx + x);
                __m128 alpha = _mm_add_ps(m0, _mm_mul_ps(_mm_sub_ps(m1, m0), mwx));
                alpha = _mm_min_ps(_mm_max_ps(alpha, vzero), vone);

                const int bx0_0 = bg_x0[x + 0];
                const int bx0_1 = bg_x0[x + 1];
                const int bx0_2 = bg_x0[x + 2];
                const int bx0_3 = bg_x0[x + 3];
                const int bx1_0 = bg_x1[x + 0];
                const int bx1_1 = bg_x1[x + 1];
                const int bx1_2 = bg_x1[x + 2];
                const int bx1_3 = bg_x1[x + 3];
                const __m128 bwx = _mm_loadu_ps(bg_wx + x);

                const __m128 br0 = _mm_set_ps(bg_r[bx0_3], bg_r[bx0_2], bg_r[bx0_1], bg_r[bx0_0]);
                const __m128 br1 = _mm_set_ps(bg_r[bx1_3], bg_r[bx1_2], bg_r[bx1_1], bg_r[bx1_0]);
                const __m128 br = _mm_add_ps(br0, _mm_mul_ps(_mm_sub_ps(br1, br0), bwx));

                const __m128 bg0 = _mm_set_ps(bg_g[bx0_3], bg_g[bx0_2], bg_g[bx0_1], bg_g[bx0_0]);
                const __m128 bg1 = _mm_set_ps(bg_g[bx1_3], bg_g[bx1_2], bg_g[bx1_1], bg_g[bx1_0]);
                const __m128 bg = _mm_add_ps(bg0, _mm_mul_ps(_mm_sub_ps(bg1, bg0), bwx));

                const __m128 bb0 = _mm_set_ps(bg_b[bx0_3], bg_b[bx0_2], bg_b[bx0_1], bg_b[bx0_0]);
                const __m128 bb1 = _mm_set_ps(bg_b[bx1_3], bg_b[bx1_2], bg_b[bx1_1], bg_b[bx1_0]);
                const __m128 bb = _mm_add_ps(bb0, _mm_mul_ps(_mm_sub_ps(bb1, bb0), bwx));

                const __m128i fg_px = loadu_si128_bytes(fg_row + static_cast<size_t>(x) * 4);
                const __m128 fg_r = _mm_cvtepi32_ps(_mm_and_si128(fg_px, vmask8));
                const __m128 fg_g = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(fg_px, 8), vmask8));
                const __m128 fg_b = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(fg_px, 16), vmask8));

                __m128 out_r = _mm_add_ps(br, _mm_mul_ps(alpha, _mm_sub_ps(fg_r, br)));
                __m128 out_g = _mm_add_ps(bg, _mm_mul_ps(alpha, _mm_sub_ps(fg_g, bg)));
                __m128 out_b = _mm_add_ps(bb, _mm_mul_ps(alpha, _mm_sub_ps(fg_b, bb)));

                out_r = _mm_min_ps(_mm_max_ps(out_r, vzero), v255);
                out_g = _mm_min_ps(_mm_max_ps(out_g, vzero), v255);
                out_b = _mm_min_ps(_mm_max_ps(out_b, vzero), v255);

                const __m128i ir = _mm_cvttps_epi32(_mm_add_ps(out_r, vhalf));
                const __m128i ig = _mm_cvttps_epi32(_mm_add_ps(out_g, vhalf));
                const __m128i ib = _mm_cvttps_epi32(_mm_add_ps(out_b, vhalf));

                const __m128i packed = _mm_or_si128(_mm_or_si128(ir, _mm_slli_epi32(ig, 8)),
                                                    _mm_or_si128(_mm_slli_epi32(ib, 16), valpha255));
                storeu_si128_bytes(out_row + static_cast<size_t>(x) * 4, packed);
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

        void composite_row_from_rgb_sse2(const uint8_t* fg_row,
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
            vinterp_mask_sse2(mask_row0, mask_row1, mask_wy, mask_w, mask_vrow);
            for (int i = 0; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * kRgbChannels;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            composite_blend_sse2(fg_row,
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
                                 bg_wx);
        }

        void composite_row_from_rgba_sse2(const uint8_t* fg_row,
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
            vinterp_mask_sse2(mask_row0, mask_row1, mask_wy, mask_w, mask_vrow);
            const __m128 vwy = _mm_set1_ps(bg_wy);
            const __m128i vmask8 = _mm_set1_epi32(0xFF);
            int i = 0;
            for (; i + 4 <= bg_w; i += 4) {
                const __m128i p0 = loadu_si128_bytes(bg_row0 + static_cast<size_t>(i) * 4);
                const __m128i p1 = loadu_si128_bytes(bg_row1 + static_cast<size_t>(i) * 4);
                const __m128 r0 = _mm_cvtepi32_ps(_mm_and_si128(p0, vmask8));
                const __m128 r1 = _mm_cvtepi32_ps(_mm_and_si128(p1, vmask8));
                _mm_storeu_ps(bg_r + i, _mm_add_ps(r0, _mm_mul_ps(_mm_sub_ps(r1, r0), vwy)));
                const __m128 g0 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p0, 8), vmask8));
                const __m128 g1 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p1, 8), vmask8));
                _mm_storeu_ps(bg_g + i, _mm_add_ps(g0, _mm_mul_ps(_mm_sub_ps(g1, g0), vwy)));
                const __m128 b0 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p0, 16), vmask8));
                const __m128 b1 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(p1, 16), vmask8));
                _mm_storeu_ps(bg_b + i, _mm_add_ps(b0, _mm_mul_ps(_mm_sub_ps(b1, b0), vwy)));
            }
            for (; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * 4;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            composite_blend_sse2(fg_row,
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
                                 bg_wx);
        }

        void resize_rgba_to_planar_chw_sse2(const uint8_t* rgba,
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
            const __m128 vscale = _mm_set1_ps(kNormScale);
            const __m128 vone = _mm_set1_ps(1.0F);
            const __m128i vmask8 = _mm_set1_epi32(0xFF);
            const size_t row_stride = static_cast<size_t>(stride);
            const size_t plane = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
            float* dst_r = dst_chw;
            float* dst_g = dst_chw + plane;
            float* dst_b = dst_chw + 2 * plane;

            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                const __m128 vwy = _mm_set1_ps(fwy);
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                int x = 0;
                for (; x + 4 <= dst_w; x += 4) {
                    alignas(16) uint32_t p00[4], p01[4], p10[4], p11[4];
                    for (int k = 0; k < 4; ++k) {
                        const size_t i0 = static_cast<size_t>(x0[x + k]) * 4;
                        const size_t i1 = static_cast<size_t>(x1[x + k]) * 4;
                        std::memcpy(&p00[k], r0 + i0, 4);
                        std::memcpy(&p01[k], r0 + i1, 4);
                        std::memcpy(&p10[k], r1 + i0, 4);
                        std::memcpy(&p11[k], r1 + i1, 4);
                    }
                    const __m128i v00 = _mm_load_si128(reinterpret_cast<const __m128i*>(p00));
                    const __m128i v01 = _mm_load_si128(reinterpret_cast<const __m128i*>(p01));
                    const __m128i v10 = _mm_load_si128(reinterpret_cast<const __m128i*>(p10));
                    const __m128i v11 = _mm_load_si128(reinterpret_cast<const __m128i*>(p11));
                    const __m128 vwx = _mm_loadu_ps(wx + x);

                    auto interp_ch = [&](int shift) -> __m128 {
                        const __m128 c00 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(v00, shift), vmask8));
                        const __m128 c01 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(v01, shift), vmask8));
                        const __m128 c10 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(v10, shift), vmask8));
                        const __m128 c11 = _mm_cvtepi32_ps(_mm_and_si128(_mm_srli_epi32(v11, shift), vmask8));
                        const __m128 top = _mm_add_ps(c00, _mm_mul_ps(_mm_sub_ps(c01, c00), vwx));
                        const __m128 bot = _mm_add_ps(c10, _mm_mul_ps(_mm_sub_ps(c11, c10), vwx));
                        return _mm_sub_ps(_mm_mul_ps(_mm_add_ps(top, _mm_mul_ps(_mm_sub_ps(bot, top), vwy)), vscale),
                                          vone);
                    };

                    _mm_storeu_ps(dst_r + row_off + static_cast<size_t>(x), interp_ch(0));
                    _mm_storeu_ps(dst_g + row_off + static_cast<size_t>(x), interp_ch(8));
                    _mm_storeu_ps(dst_b + row_off + static_cast<size_t>(x), interp_ch(16));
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

        void conv1x1_nchw_sse2(const float* input,
                               const float* weights,
                               const float* bias,
                               float* output,
                               int cin,
                               int cout,
                               int spatial,
                               FusedActivation act) {
            const size_t s_count = static_cast<size_t>(spatial);
            const size_t cin_sz = static_cast<size_t>(cin);
            size_t s = 0;
            for (; s + 8 <= s_count; s += 8) {
                int oc = 0;
                for (; oc + 4 <= cout; oc += 4) {
                    const float* w0 = weights + static_cast<size_t>(oc + 0) * cin_sz;
                    const float* w1 = weights + static_cast<size_t>(oc + 1) * cin_sz;
                    const float* w2 = weights + static_cast<size_t>(oc + 2) * cin_sz;
                    const float* w3 = weights + static_cast<size_t>(oc + 3) * cin_sz;
                    __m128 a00 = _mm_set1_ps(bias ? bias[oc + 0] : 0.0F), a01 = a00;
                    __m128 a10 = _mm_set1_ps(bias ? bias[oc + 1] : 0.0F), a11 = a10;
                    __m128 a20 = _mm_set1_ps(bias ? bias[oc + 2] : 0.0F), a21 = a20;
                    __m128 a30 = _mm_set1_ps(bias ? bias[oc + 3] : 0.0F), a31 = a30;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        const __m128 x0 = _mm_loadu_ps(in_ptr);
                        const __m128 x1 = _mm_loadu_ps(in_ptr + 4);
                        const __m128 vw0 = _mm_set1_ps(w0[ic]);
                        const __m128 vw1 = _mm_set1_ps(w1[ic]);
                        const __m128 vw2 = _mm_set1_ps(w2[ic]);
                        const __m128 vw3 = _mm_set1_ps(w3[ic]);
                        a00 = _mm_add_ps(a00, _mm_mul_ps(vw0, x0));
                        a01 = _mm_add_ps(a01, _mm_mul_ps(vw0, x1));
                        a10 = _mm_add_ps(a10, _mm_mul_ps(vw1, x0));
                        a11 = _mm_add_ps(a11, _mm_mul_ps(vw1, x1));
                        a20 = _mm_add_ps(a20, _mm_mul_ps(vw2, x0));
                        a21 = _mm_add_ps(a21, _mm_mul_ps(vw2, x1));
                        a30 = _mm_add_ps(a30, _mm_mul_ps(vw3, x0));
                        a31 = _mm_add_ps(a31, _mm_mul_ps(vw3, x1));
                    }
                    float* o0 = output + static_cast<size_t>(oc + 0) * s_count + s;
                    float* o1 = output + static_cast<size_t>(oc + 1) * s_count + s;
                    float* o2 = output + static_cast<size_t>(oc + 2) * s_count + s;
                    float* o3 = output + static_cast<size_t>(oc + 3) * s_count + s;
                    _mm_storeu_ps(o0, apply_act_sse2(a00, act));
                    _mm_storeu_ps(o0 + 4, apply_act_sse2(a01, act));
                    _mm_storeu_ps(o1, apply_act_sse2(a10, act));
                    _mm_storeu_ps(o1 + 4, apply_act_sse2(a11, act));
                    _mm_storeu_ps(o2, apply_act_sse2(a20, act));
                    _mm_storeu_ps(o2 + 4, apply_act_sse2(a21, act));
                    _mm_storeu_ps(o3, apply_act_sse2(a30, act));
                    _mm_storeu_ps(o3 + 4, apply_act_sse2(a31, act));
                }
                for (; oc < cout; ++oc) {
                    const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                    __m128 a0 = _mm_set1_ps(bias ? bias[oc] : 0.0F), a1 = a0;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        const __m128 vw = _mm_set1_ps(w_row[ic]);
                        a0 = _mm_add_ps(a0, _mm_mul_ps(vw, _mm_loadu_ps(in_ptr)));
                        a1 = _mm_add_ps(a1, _mm_mul_ps(vw, _mm_loadu_ps(in_ptr + 4)));
                    }
                    float* o = output + static_cast<size_t>(oc) * s_count + s;
                    _mm_storeu_ps(o, apply_act_sse2(a0, act));
                    _mm_storeu_ps(o + 4, apply_act_sse2(a1, act));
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

        void depthwise_conv_nchw_sse2(const float* input,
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
            if (sh != 1 || sw != 1) {
                depthwise_conv_nchw_scalar(input,
                                           weights,
                                           bias,
                                           output,
                                           channels,
                                           in_h,
                                           in_w,
                                           out_h,
                                           out_w,
                                           kh,
                                           kw,
                                           sh,
                                           sw,
                                           pad_t,
                                           pad_l,
                                           act);
                return;
            }
            const size_t in_plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
            const size_t out_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
            const size_t k_plane = static_cast<size_t>(kh) * static_cast<size_t>(kw);
            const int x_safe_beg = std::min(out_w, pad_l);
            const int x_safe_end = std::max(x_safe_beg, std::min(out_w, in_w - kw + 1 + pad_l));

            for (int c = 0; c < channels; ++c) {
                const float* in_c = input + static_cast<size_t>(c) * in_plane;
                const float* w_c = weights + static_cast<size_t>(c) * k_plane;
                float* out_c = output + static_cast<size_t>(c) * out_plane;
                const float b = bias ? bias[c] : 0.0F;
                const __m128 vb = _mm_set1_ps(b);
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    auto scalar_px = [&](int ox) {
                        const int ix_base = ox - pad_l;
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
                    for (int ox = 0; ox < x_safe_beg; ++ox) scalar_px(ox);
                    int ox = x_safe_beg;
                    for (; ox + 4 <= x_safe_end; ox += 4) {
                        __m128 acc = vb;
                        const int ix_base = ox - pad_l;
                        for (int ky = 0; ky < kh; ++ky) {
                            const int iy = iy_base + ky;
                            if (iy < 0 || iy >= in_h)
                                continue;
                            const float* in_row = in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w) + ix_base;
                            const float* w_row = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                            for (int kx = 0; kx < kw; ++kx) {
                                acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(in_row + kx), _mm_set1_ps(w_row[kx])));
                            }
                        }
                        _mm_storeu_ps(out_row + ox, apply_act_sse2(acc, act));
                    }
                    for (; ox < out_w; ++ox) scalar_px(ox);
                }
            }
        }

        const EffectsOps kBaselineOps{
            &all_finite_sse2,
            &horizontal_blur_rgb_scalar,
            &vertical_blur_rgb_sse2,
            &horizontal_blur_rgba_scalar,
            &vertical_blur_rgba_sse2,
            &box_filter_1ch_sse2,
            &downsample_rgba_to_rgb_scalar,
            &downsample_rgba_to_luma_scalar,
            &composite_row_from_rgb_sse2,
            &composite_row_from_rgba_sse2,
            &resize_rgba_to_planar_chw_sse2,
            &conv1x1_nchw_sse2,
            &conv1x1_q8_nchw_scalar,
            &depthwise_conv_nchw_sse2,
            &conv3x3_s2_nchw_scalar,
            &resize_bilinear_nchw_scalar,
            &add_nchw_scalar,
            &mul_channel_nchw_scalar,
            &global_avg_pool_nchw_scalar,
            &guided_filter_coeffs_scalar,
            &guided_filter_ema_scalar,
            &premul_blur_row_scalar,
            &normalize_blur_rgb_scalar,
            &upsample_mask_row_q15_scalar,
            &upsample_rgb_row_u8_scalar,
            &composite_cached_blur_row_scalar,
            &composite_cached_replace_row_scalar,
            &upsample_f32_row_scalar,
            &eval_guided_mask_row_q15_scalar,
        };

#elif defined(__aarch64__) || defined(_M_ARM64)

        bool all_finite_neon(const float* data, size_t count) {
            const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
            uint32x4_t bad = vdupq_n_u32(0);
            size_t i = 0;
            for (; i + 4 <= count; i += 4) {
                const uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(data + i));
                const uint32x4_t exp = vandq_u32(bits, exp_mask);
                bad = vorrq_u32(bad, vceqq_u32(exp, exp_mask));
            }
            if (vmaxvq_u32(bad) != 0)
                return false;
            for (; i < count; ++i) {
                if (!std::isfinite(data[i]))
                    return false;
            }
            return true;
        }

        void vertical_blur_neon_n(const float* input,
                                  float* output,
                                  float* col_sum,
                                  int width,
                                  int height,
                                  int radius,
                                  size_t channels) {
            const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
            const float32x4_t vnorm = vdupq_n_f32(normalization);
            const size_t row_floats = static_cast<size_t>(width) * channels;
            std::fill_n(col_sum, row_floats, 0.0F);
            for (int y = -radius; y <= radius; ++y) {
                const float* src = input + static_cast<size_t>(std::clamp(y, 0, height - 1)) * row_floats;
                size_t i = 0;
                for (; i + 4 <= row_floats; i += 4) {
                    vst1q_f32(col_sum + i, vaddq_f32(vld1q_f32(col_sum + i), vld1q_f32(src + i)));
                }
                for (; i < row_floats; ++i) col_sum[i] += src[i];
            }
            for (int y = 0; y < height; ++y) {
                float* dst = output + static_cast<size_t>(y) * row_floats;
                const float* leave = input + static_cast<size_t>(std::max(0, y - radius)) * row_floats;
                const float* enter = input + static_cast<size_t>(std::min(height - 1, y + radius + 1)) * row_floats;
                size_t i = 0;
                for (; i + 4 <= row_floats; i += 4) {
                    const float32x4_t s = vld1q_f32(col_sum + i);
                    vst1q_f32(dst + i, vmulq_f32(s, vnorm));
                    vst1q_f32(col_sum + i, vaddq_f32(s, vsubq_f32(vld1q_f32(enter + i), vld1q_f32(leave + i))));
                }
                for (; i < row_floats; ++i) {
                    dst[i] = col_sum[i] * normalization;
                    col_sum[i] += enter[i] - leave[i];
                }
            }
        }

        void
        vertical_blur_rgb_neon(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_neon_n(input, output, col_sum, width, height, radius, kRgbChannels);
        }

        void
        vertical_blur_rgba_neon(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_neon_n(input, output, col_sum, width, height, radius, kRgbaChannels);
        }

        void box_filter_1ch_neon(const float* input,
                                 float* scratch,
                                 float* output,
                                 float* col_sum,
                                 int width,
                                 int height,
                                 int radius) {
            horizontal_blur_impl<ScalarIsaTag, 1>(input, scratch, width, height, radius);
            vertical_blur_neon_n(scratch, output, col_sum, width, height, radius, 1);
        }

        void vinterp_mask_neon(const float* row0, const float* row1, float wy, int count, float* dst) {
            const float32x4_t vwy = vdupq_n_f32(wy);
            int i = 0;
            for (; i + 4 <= count; i += 4) {
                const float32x4_t a = vld1q_f32(row0 + i);
                const float32x4_t b = vld1q_f32(row1 + i);
                vst1q_f32(dst + i, vfmaq_f32(a, vsubq_f32(b, a), vwy));
            }
            for (; i < count; ++i) dst[i] = lerp_f(row0[i], row1[i], wy);
        }

        void composite_blend_neon(const uint8_t* fg_row,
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
                                  const float* bg_wx) {
            const float32x4_t vzero = vdupq_n_f32(0.0F);
            const float32x4_t vone = vdupq_n_f32(1.0F);
            const float32x4_t v255 = vdupq_n_f32(255.0F);
            const float32x4_t vhalf = vdupq_n_f32(0.5F);
            const uint32x4_t vmask8 = vdupq_n_u32(0xFFu);
            const uint32x4_t valpha255 = vdupq_n_u32(0xFF000000u);

            int x = 0;
            for (; x + 4 <= width; x += 4) {
                alignas(16) float m0a[4] = {mask_vrow[mask_x0[x + 0]],
                                            mask_vrow[mask_x0[x + 1]],
                                            mask_vrow[mask_x0[x + 2]],
                                            mask_vrow[mask_x0[x + 3]]};
                alignas(16) float m1a[4] = {mask_vrow[mask_x1[x + 0]],
                                            mask_vrow[mask_x1[x + 1]],
                                            mask_vrow[mask_x1[x + 2]],
                                            mask_vrow[mask_x1[x + 3]]};
                const float32x4_t m0 = vld1q_f32(m0a);
                const float32x4_t m1 = vld1q_f32(m1a);
                float32x4_t alpha = vfmaq_f32(m0, vsubq_f32(m1, m0), vld1q_f32(mask_wx + x));
                alpha = vminq_f32(vmaxq_f32(alpha, vzero), vone);

                const int bx0_0 = bg_x0[x + 0], bx0_1 = bg_x0[x + 1], bx0_2 = bg_x0[x + 2], bx0_3 = bg_x0[x + 3];
                const int bx1_0 = bg_x1[x + 0], bx1_1 = bg_x1[x + 1], bx1_2 = bg_x1[x + 2], bx1_3 = bg_x1[x + 3];
                const float32x4_t bwx = vld1q_f32(bg_wx + x);

                alignas(16) float br0a[4] = {bg_r[bx0_0], bg_r[bx0_1], bg_r[bx0_2], bg_r[bx0_3]};
                alignas(16) float br1a[4] = {bg_r[bx1_0], bg_r[bx1_1], bg_r[bx1_2], bg_r[bx1_3]};
                const float32x4_t br = vfmaq_f32(vld1q_f32(br0a), vsubq_f32(vld1q_f32(br1a), vld1q_f32(br0a)), bwx);

                alignas(16) float bg0a[4] = {bg_g[bx0_0], bg_g[bx0_1], bg_g[bx0_2], bg_g[bx0_3]};
                alignas(16) float bg1a[4] = {bg_g[bx1_0], bg_g[bx1_1], bg_g[bx1_2], bg_g[bx1_3]};
                const float32x4_t bg = vfmaq_f32(vld1q_f32(bg0a), vsubq_f32(vld1q_f32(bg1a), vld1q_f32(bg0a)), bwx);

                alignas(16) float bb0a[4] = {bg_b[bx0_0], bg_b[bx0_1], bg_b[bx0_2], bg_b[bx0_3]};
                alignas(16) float bb1a[4] = {bg_b[bx1_0], bg_b[bx1_1], bg_b[bx1_2], bg_b[bx1_3]};
                const float32x4_t bb = vfmaq_f32(vld1q_f32(bb0a), vsubq_f32(vld1q_f32(bb1a), vld1q_f32(bb0a)), bwx);

                const uint32x4_t fg_px = vreinterpretq_u32_u8(vld1q_u8(fg_row + static_cast<size_t>(x) * 4));
                const float32x4_t fg_r = vcvtq_f32_u32(vandq_u32(fg_px, vmask8));
                const float32x4_t fg_g = vcvtq_f32_u32(vandq_u32(vshrq_n_u32(fg_px, 8), vmask8));
                const float32x4_t fg_b = vcvtq_f32_u32(vandq_u32(vshrq_n_u32(fg_px, 16), vmask8));

                float32x4_t out_r = vminq_f32(vmaxq_f32(vfmaq_f32(br, alpha, vsubq_f32(fg_r, br)), vzero), v255);
                float32x4_t out_g = vminq_f32(vmaxq_f32(vfmaq_f32(bg, alpha, vsubq_f32(fg_g, bg)), vzero), v255);
                float32x4_t out_b = vminq_f32(vmaxq_f32(vfmaq_f32(bb, alpha, vsubq_f32(fg_b, bb)), vzero), v255);

                const uint32x4_t ir = vcvtq_u32_f32(vaddq_f32(out_r, vhalf));
                const uint32x4_t ig = vcvtq_u32_f32(vaddq_f32(out_g, vhalf));
                const uint32x4_t ib = vcvtq_u32_f32(vaddq_f32(out_b, vhalf));

                const uint32x4_t packed =
                    vorrq_u32(vorrq_u32(ir, vshlq_n_u32(ig, 8)), vorrq_u32(vshlq_n_u32(ib, 16), valpha255));
                vst1q_u8(out_row + static_cast<size_t>(x) * 4, vreinterpretq_u8_u32(packed));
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

        void composite_row_from_rgb_neon(const uint8_t* fg_row,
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
            vinterp_mask_neon(mask_row0, mask_row1, mask_wy, mask_w, mask_vrow);
            for (int i = 0; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * kRgbChannels;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            composite_blend_neon(fg_row,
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
                                 bg_wx);
        }

        void composite_row_from_rgba_neon(const uint8_t* fg_row,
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
            vinterp_mask_neon(mask_row0, mask_row1, mask_wy, mask_w, mask_vrow);
            const float32x4_t vwy = vdupq_n_f32(bg_wy);
            const uint32x4_t vmask8 = vdupq_n_u32(0xFFu);
            int i = 0;
            for (; i + 4 <= bg_w; i += 4) {
                const uint32x4_t p0 = vreinterpretq_u32_u8(vld1q_u8(bg_row0 + static_cast<size_t>(i) * 4));
                const uint32x4_t p1 = vreinterpretq_u32_u8(vld1q_u8(bg_row1 + static_cast<size_t>(i) * 4));
                const float32x4_t r0 = vcvtq_f32_u32(vandq_u32(p0, vmask8));
                const float32x4_t r1 = vcvtq_f32_u32(vandq_u32(p1, vmask8));
                vst1q_f32(bg_r + i, vfmaq_f32(r0, vsubq_f32(r1, r0), vwy));
                const float32x4_t g0 = vcvtq_f32_u32(vandq_u32(vshrq_n_u32(p0, 8), vmask8));
                const float32x4_t g1 = vcvtq_f32_u32(vandq_u32(vshrq_n_u32(p1, 8), vmask8));
                vst1q_f32(bg_g + i, vfmaq_f32(g0, vsubq_f32(g1, g0), vwy));
                const float32x4_t b0 = vcvtq_f32_u32(vandq_u32(vshrq_n_u32(p0, 16), vmask8));
                const float32x4_t b1 = vcvtq_f32_u32(vandq_u32(vshrq_n_u32(p1, 16), vmask8));
                vst1q_f32(bg_b + i, vfmaq_f32(b0, vsubq_f32(b1, b0), vwy));
            }
            for (; i < bg_w; ++i) {
                const size_t idx = static_cast<size_t>(i) * 4;
                bg_r[i] = lerp_f(bg_row0[idx + 0], bg_row1[idx + 0], bg_wy);
                bg_g[i] = lerp_f(bg_row0[idx + 1], bg_row1[idx + 1], bg_wy);
                bg_b[i] = lerp_f(bg_row0[idx + 2], bg_row1[idx + 2], bg_wy);
            }
            composite_blend_neon(fg_row,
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
                                 bg_wx);
        }

        void resize_rgba_to_planar_chw_neon(const uint8_t* rgba,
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
            const float32x4_t vscale = vdupq_n_f32(kNormScale);
            const float32x4_t vone = vdupq_n_f32(1.0F);
            const uint32x4_t vmask8 = vdupq_n_u32(0xFFu);
            const size_t row_stride = static_cast<size_t>(stride);
            const size_t plane = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
            float* dst_r = dst_chw;
            float* dst_g = dst_chw + plane;
            float* dst_b = dst_chw + 2 * plane;

            for (int y = 0; y < dst_h; ++y) {
                const uint8_t* r0 = rgba + static_cast<size_t>(y0[y]) * row_stride;
                const uint8_t* r1 = rgba + static_cast<size_t>(y1[y]) * row_stride;
                const float fwy = wy[y];
                const float32x4_t vwy = vdupq_n_f32(fwy);
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(dst_w);
                int x = 0;
                for (; x + 4 <= dst_w; x += 4) {
                    alignas(16) uint32_t p00[4], p01[4], p10[4], p11[4];
                    for (int k = 0; k < 4; ++k) {
                        const size_t i0 = static_cast<size_t>(x0[x + k]) * 4;
                        const size_t i1 = static_cast<size_t>(x1[x + k]) * 4;
                        std::memcpy(&p00[k], r0 + i0, 4);
                        std::memcpy(&p01[k], r0 + i1, 4);
                        std::memcpy(&p10[k], r1 + i0, 4);
                        std::memcpy(&p11[k], r1 + i1, 4);
                    }
                    const uint32x4_t v00 = vld1q_u32(p00);
                    const uint32x4_t v01 = vld1q_u32(p01);
                    const uint32x4_t v10 = vld1q_u32(p10);
                    const uint32x4_t v11 = vld1q_u32(p11);
                    const float32x4_t vwx = vld1q_f32(wx + x);

                    auto interp_ch = [&](int shift) -> float32x4_t {
                        const uint32x4_t s = vdupq_n_u32(static_cast<uint32_t>(-shift));
                        const float32x4_t c00 =
                            vcvtq_f32_u32(vandq_u32(vshlq_u32(v00, vreinterpretq_s32_u32(s)), vmask8));
                        const float32x4_t c01 =
                            vcvtq_f32_u32(vandq_u32(vshlq_u32(v01, vreinterpretq_s32_u32(s)), vmask8));
                        const float32x4_t c10 =
                            vcvtq_f32_u32(vandq_u32(vshlq_u32(v10, vreinterpretq_s32_u32(s)), vmask8));
                        const float32x4_t c11 =
                            vcvtq_f32_u32(vandq_u32(vshlq_u32(v11, vreinterpretq_s32_u32(s)), vmask8));
                        const float32x4_t top = vfmaq_f32(c00, vsubq_f32(c01, c00), vwx);
                        const float32x4_t bot = vfmaq_f32(c10, vsubq_f32(c11, c10), vwx);
                        return vsubq_f32(vmulq_f32(vfmaq_f32(top, vsubq_f32(bot, top), vwy), vscale), vone);
                    };

                    vst1q_f32(dst_r + row_off + static_cast<size_t>(x), interp_ch(0));
                    vst1q_f32(dst_g + row_off + static_cast<size_t>(x), interp_ch(8));
                    vst1q_f32(dst_b + row_off + static_cast<size_t>(x), interp_ch(16));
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

        void conv1x1_nchw_neon(const float* input,
                               const float* weights,
                               const float* bias,
                               float* output,
                               int cin,
                               int cout,
                               int spatial,
                               FusedActivation act) {
            const size_t s_count = static_cast<size_t>(spatial);
            const size_t cin_sz = static_cast<size_t>(cin);
            size_t s = 0;
            for (; s + 8 <= s_count; s += 8) {
                int oc = 0;
                for (; oc + 4 <= cout; oc += 4) {
                    const float* w0 = weights + static_cast<size_t>(oc + 0) * cin_sz;
                    const float* w1 = weights + static_cast<size_t>(oc + 1) * cin_sz;
                    const float* w2 = weights + static_cast<size_t>(oc + 2) * cin_sz;
                    const float* w3 = weights + static_cast<size_t>(oc + 3) * cin_sz;
                    float32x4_t a00 = vdupq_n_f32(bias ? bias[oc + 0] : 0.0F), a01 = a00;
                    float32x4_t a10 = vdupq_n_f32(bias ? bias[oc + 1] : 0.0F), a11 = a10;
                    float32x4_t a20 = vdupq_n_f32(bias ? bias[oc + 2] : 0.0F), a21 = a20;
                    float32x4_t a30 = vdupq_n_f32(bias ? bias[oc + 3] : 0.0F), a31 = a30;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        const float32x4_t x0 = vld1q_f32(in_ptr);
                        const float32x4_t x1 = vld1q_f32(in_ptr + 4);
                        a00 = vfmaq_n_f32(a00, x0, w0[ic]);
                        a01 = vfmaq_n_f32(a01, x1, w0[ic]);
                        a10 = vfmaq_n_f32(a10, x0, w1[ic]);
                        a11 = vfmaq_n_f32(a11, x1, w1[ic]);
                        a20 = vfmaq_n_f32(a20, x0, w2[ic]);
                        a21 = vfmaq_n_f32(a21, x1, w2[ic]);
                        a30 = vfmaq_n_f32(a30, x0, w3[ic]);
                        a31 = vfmaq_n_f32(a31, x1, w3[ic]);
                    }
                    float* o0 = output + static_cast<size_t>(oc + 0) * s_count + s;
                    float* o1 = output + static_cast<size_t>(oc + 1) * s_count + s;
                    float* o2 = output + static_cast<size_t>(oc + 2) * s_count + s;
                    float* o3 = output + static_cast<size_t>(oc + 3) * s_count + s;
                    vst1q_f32(o0, apply_act_neon(a00, act));
                    vst1q_f32(o0 + 4, apply_act_neon(a01, act));
                    vst1q_f32(o1, apply_act_neon(a10, act));
                    vst1q_f32(o1 + 4, apply_act_neon(a11, act));
                    vst1q_f32(o2, apply_act_neon(a20, act));
                    vst1q_f32(o2 + 4, apply_act_neon(a21, act));
                    vst1q_f32(o3, apply_act_neon(a30, act));
                    vst1q_f32(o3 + 4, apply_act_neon(a31, act));
                }
                for (; oc < cout; ++oc) {
                    const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                    float32x4_t a0 = vdupq_n_f32(bias ? bias[oc] : 0.0F), a1 = a0;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        a0 = vfmaq_n_f32(a0, vld1q_f32(in_ptr), w_row[ic]);
                        a1 = vfmaq_n_f32(a1, vld1q_f32(in_ptr + 4), w_row[ic]);
                    }
                    float* o = output + static_cast<size_t>(oc) * s_count + s;
                    vst1q_f32(o, apply_act_neon(a0, act));
                    vst1q_f32(o + 4, apply_act_neon(a1, act));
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

        void depthwise_conv_nchw_neon(const float* input,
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
            if (sh != 1 || sw != 1) {
                depthwise_conv_nchw_scalar(input,
                                           weights,
                                           bias,
                                           output,
                                           channels,
                                           in_h,
                                           in_w,
                                           out_h,
                                           out_w,
                                           kh,
                                           kw,
                                           sh,
                                           sw,
                                           pad_t,
                                           pad_l,
                                           act);
                return;
            }
            const size_t in_plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
            const size_t out_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
            const size_t k_plane = static_cast<size_t>(kh) * static_cast<size_t>(kw);
            const int x_safe_beg = std::min(out_w, pad_l);
            const int x_safe_end = std::max(x_safe_beg, std::min(out_w, in_w - kw + 1 + pad_l));

            for (int c = 0; c < channels; ++c) {
                const float* in_c = input + static_cast<size_t>(c) * in_plane;
                const float* w_c = weights + static_cast<size_t>(c) * k_plane;
                float* out_c = output + static_cast<size_t>(c) * out_plane;
                const float b = bias ? bias[c] : 0.0F;
                const float32x4_t vb = vdupq_n_f32(b);
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    auto scalar_px = [&](int ox) {
                        const int ix_base = ox - pad_l;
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
                    for (int ox = 0; ox < x_safe_beg; ++ox) scalar_px(ox);
                    int ox = x_safe_beg;
                    for (; ox + 4 <= x_safe_end; ox += 4) {
                        float32x4_t acc = vb;
                        const int ix_base = ox - pad_l;
                        for (int ky = 0; ky < kh; ++ky) {
                            const int iy = iy_base + ky;
                            if (iy < 0 || iy >= in_h)
                                continue;
                            const float* in_row = in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w) + ix_base;
                            const float* w_row = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                            for (int kx = 0; kx < kw; ++kx) {
                                acc = vfmaq_n_f32(acc, vld1q_f32(in_row + kx), w_row[kx]);
                            }
                        }
                        vst1q_f32(out_row + ox, apply_act_neon(acc, act));
                    }
                    for (; ox < out_w; ++ox) scalar_px(ox);
                }
            }
        }

        inline float32x4_t unit_neon(float32x4_t x) { return vminq_f32(vmaxq_f32(x, vdupq_n_f32(0)), vdupq_n_f32(1)); }

        inline float32x4_t bytes_neon(uint8x8_t bytes, int half) {
            const auto v = vmovl_u8(bytes);
            return vcvtq_f32_u32(vmovl_u16(half ? vget_high_u16(v) : vget_low_u16(v)));
        }

        void eval_guided_mask_row_q15_neon(const uint8_t* fg,
                                           const float* a0,
                                           const float* a1,
                                           const float* b0,
                                           const float* b1,
                                           float wy,
                                           int width,
                                           int16_t* dst) {
            int x = 0;
            for (; x <= width - 8; x += 8) {
                const auto rgb = vld4_u8(fg + static_cast<size_t>(x) * 4);
                for (int half = 0; half < 2; ++half) {
                    const int i = x + 4 * half;
                    auto interp = [&](const float* p, const float* q) {
                        const auto v = vld1q_f32(p + i);
                        return vfmaq_n_f32(v, vsubq_f32(vld1q_f32(q + i), v), wy);
                    };
                    const auto a = interp(a0, a1);
                    const auto b = interp(b0, b1);
                    auto luma = vmulq_n_f32(bytes_neon(rgb.val[0], half), kLumaR);
                    luma = vfmaq_n_f32(luma, bytes_neon(rgb.val[1], half), kLumaG);
                    luma = vfmaq_n_f32(luma, bytes_neon(rgb.val[2], half), kLumaB);
                    const auto alpha = unit_neon(vfmaq_f32(b, a, luma));
                    const auto q = vfmaq_n_f32(vdupq_n_f32(0.5F), alpha, 32767.0F);
                    vst1_s16(dst + i, vmovn_s32(vcvtq_s32_f32(q)));
                }
            }
            if (x < width)
                eval_guided_mask_row_q15_scalar(fg + static_cast<size_t>(x) * 4,
                                                a0 + x,
                                                a1 + x,
                                                b0 + x,
                                                b1 + x,
                                                wy,
                                                width - x,
                                                dst + x);
        }

        template<bool Blur>
        void composite_cached_neon(const uint8_t* fg,
                                   uint8_t* dst,
                                   int width,
                                   const int16_t* m0,
                                   const int16_t* m1,
                                   float wy,
                                   const uint8_t* bg0,
                                   const uint8_t* bg1,
                                   float bg_wy) {
            int x = 0;
            for (; x <= width - 8; x += 8) {
                const size_t px = static_cast<size_t>(x) * 4;
                const auto front = vld4_u8(fg + px);
                const auto back = vld4_u8(bg0 + px);
                uint8x8x4_t next{}, out;
                if constexpr (Blur)
                    next = vld4_u8(bg1 + px);
                float32x4_t alpha[2];
                for (int half = 0; half < 2; ++half) {
                    auto mask = [&](const int16_t* row) {
                        return vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vld1_s16(row + x + half * 4))), 1.F / 32767.F);
                    };
                    const auto a = mask(m0);
                    alpha[half] = unit_neon(vfmaq_n_f32(a, vsubq_f32(mask(m1), a), wy));
                }
                for (int c = 0; c < 3; ++c) {
                    auto blend = [&](int half) {
                        auto bg = bytes_neon(back.val[c], half);
                        if constexpr (Blur)
                            bg = vfmaq_n_f32(bg, vsubq_f32(bytes_neon(next.val[c], half), bg), bg_wy);
                        const auto v = vfmaq_f32(bg, alpha[half], vsubq_f32(bytes_neon(front.val[c], half), bg));
                        return vqmovn_u32(vcvtq_u32_f32(vaddq_f32(v, vdupq_n_f32(0.5F))));
                    };
                    out.val[c] = vqmovn_u16(vcombine_u16(blend(0), blend(1)));
                }
                out.val[3] = vdup_n_u8(255);
                vst4_u8(dst + px, out);
            }
            if (x < width) {
                const size_t px = static_cast<size_t>(x) * 4;
                if constexpr (Blur)
                    composite_cached_blur_row_scalar(fg + px,
                                                     dst + px,
                                                     width - x,
                                                     m0 + x,
                                                     m1 + x,
                                                     wy,
                                                     bg0 + px,
                                                     bg1 + px,
                                                     bg_wy);
                else
                    composite_cached_replace_row_scalar(fg + px, bg0 + px, dst + px, width - x, m0 + x, m1 + x, wy);
            }
        }

        void composite_cached_replace_row_neon(const uint8_t* fg,
                                               const uint8_t* bg,
                                               uint8_t* dst,
                                               int width,
                                               const int16_t* m0,
                                               const int16_t* m1,
                                               float wy) {
            composite_cached_neon<false>(fg, dst, width, m0, m1, wy, bg, nullptr, 0);
        }

        const EffectsOps kBaselineOps{
            &all_finite_neon,
            &horizontal_blur_rgb_scalar,
            &vertical_blur_rgb_neon,
            &horizontal_blur_rgba_scalar,
            &vertical_blur_rgba_neon,
            &box_filter_1ch_neon,
            &downsample_rgba_to_rgb_scalar,
            &downsample_rgba_to_luma_scalar,
            &composite_row_from_rgb_neon,
            &composite_row_from_rgba_neon,
            &resize_rgba_to_planar_chw_neon,
            &conv1x1_nchw_neon,
            &conv1x1_q8_nchw_scalar,
            &depthwise_conv_nchw_neon,
            &conv3x3_s2_nchw_scalar,
            &resize_bilinear_nchw_scalar,
            &add_nchw_scalar,
            &mul_channel_nchw_scalar,
            &global_avg_pool_nchw_scalar,
            &guided_filter_coeffs_scalar,
            &guided_filter_ema_scalar,
            &premul_blur_row_scalar,
            &normalize_blur_rgb_scalar,
            &upsample_mask_row_q15_scalar,
            &upsample_rgb_row_u8_scalar,
            &composite_cached_neon<true>,
            &composite_cached_replace_row_neon,
            &upsample_f32_row_scalar,
            &eval_guided_mask_row_q15_neon,
        };

#elif defined(__wasm_simd128__)

        inline v128_t apply_act_wasm(v128_t v, FusedActivation act) noexcept {
            if (act == FusedActivation::Relu)
                return wasm_f32x4_pmax(wasm_f32x4_const_splat(0.0F), v);
            if (act == FusedActivation::HardSwish) {
                const v128_t z = wasm_f32x4_const_splat(0.0F);
                const v128_t one = wasm_f32x4_const_splat(1.0F);
                const v128_t hs =
                    wasm_f32x4_pmin(one,
                                    wasm_f32x4_pmax(z,
                                                    wasm_f32x4_add(wasm_f32x4_mul(v, wasm_f32x4_const_splat(kInvSix)),
                                                                   wasm_f32x4_const_splat(0.5F))));
                return wasm_f32x4_mul(v, hs);
            }
            return v;
        }

        void vertical_blur_wasm_n(const float* input,
                                  float* output,
                                  float* col_sum,
                                  int width,
                                  int height,
                                  int radius,
                                  size_t channels) {
            const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
            const v128_t vnorm = wasm_f32x4_splat(normalization);
            const size_t row_floats = static_cast<size_t>(width) * channels;
            std::fill_n(col_sum, row_floats, 0.0F);
            for (int y = -radius; y <= radius; ++y) {
                const float* src = input + static_cast<size_t>(std::clamp(y, 0, height - 1)) * row_floats;
                size_t i = 0;
                for (; i + 4 <= row_floats; i += 4) {
                    wasm_v128_store(col_sum + i, wasm_f32x4_add(wasm_v128_load(col_sum + i), wasm_v128_load(src + i)));
                }
                for (; i < row_floats; ++i) col_sum[i] += src[i];
            }
            for (int y = 0; y < height; ++y) {
                float* dst = output + static_cast<size_t>(y) * row_floats;
                const float* leave = input + static_cast<size_t>(std::max(0, y - radius)) * row_floats;
                const float* enter = input + static_cast<size_t>(std::min(height - 1, y + radius + 1)) * row_floats;
                size_t i = 0;
                for (; i + 4 <= row_floats; i += 4) {
                    const v128_t s = wasm_v128_load(col_sum + i);
                    wasm_v128_store(dst + i, wasm_f32x4_mul(s, vnorm));
                    wasm_v128_store(
                        col_sum + i,
                        wasm_f32x4_add(s, wasm_f32x4_sub(wasm_v128_load(enter + i), wasm_v128_load(leave + i))));
                }
                for (; i < row_floats; ++i) {
                    dst[i] = col_sum[i] * normalization;
                    col_sum[i] += enter[i] - leave[i];
                }
            }
        }

        void
        vertical_blur_rgb_wasm(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_wasm_n(input, output, col_sum, width, height, radius, kRgbChannels);
        }

        void
        vertical_blur_rgba_wasm(const float* input, float* output, float* col_sum, int width, int height, int radius) {
            vertical_blur_wasm_n(input, output, col_sum, width, height, radius, kRgbaChannels);
        }

        void box_filter_1ch_wasm(const float* input,
                                 float* scratch,
                                 float* output,
                                 float* col_sum,
                                 int width,
                                 int height,
                                 int radius) {
            horizontal_blur_impl<ScalarIsaTag, 1>(input, scratch, width, height, radius);
            vertical_blur_wasm_n(scratch, output, col_sum, width, height, radius, 1);
        }

        void conv1x1_nchw_wasm(const float* input,
                               const float* weights,
                               const float* bias,
                               float* output,
                               int cin,
                               int cout,
                               int spatial,
                               FusedActivation act) {
            const size_t s_count = static_cast<size_t>(spatial);
            const size_t cin_sz = static_cast<size_t>(cin);
            size_t s = 0;
            for (; s + 8 <= s_count; s += 8) {
                int oc = 0;
                for (; oc + 4 <= cout; oc += 4) {
                    const float* w0 = weights + static_cast<size_t>(oc + 0) * cin_sz;
                    const float* w1 = weights + static_cast<size_t>(oc + 1) * cin_sz;
                    const float* w2 = weights + static_cast<size_t>(oc + 2) * cin_sz;
                    const float* w3 = weights + static_cast<size_t>(oc + 3) * cin_sz;
                    v128_t a00 = wasm_f32x4_splat(bias ? bias[oc + 0] : 0.0F), a01 = a00;
                    v128_t a10 = wasm_f32x4_splat(bias ? bias[oc + 1] : 0.0F), a11 = a10;
                    v128_t a20 = wasm_f32x4_splat(bias ? bias[oc + 2] : 0.0F), a21 = a20;
                    v128_t a30 = wasm_f32x4_splat(bias ? bias[oc + 3] : 0.0F), a31 = a30;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        const v128_t x0 = wasm_v128_load(in_ptr);
                        const v128_t x1 = wasm_v128_load(in_ptr + 4);
                        const v128_t vw0 = wasm_f32x4_splat(w0[ic]);
                        const v128_t vw1 = wasm_f32x4_splat(w1[ic]);
                        const v128_t vw2 = wasm_f32x4_splat(w2[ic]);
                        const v128_t vw3 = wasm_f32x4_splat(w3[ic]);
                        a00 = wasm_f32x4_add(a00, wasm_f32x4_mul(vw0, x0));
                        a01 = wasm_f32x4_add(a01, wasm_f32x4_mul(vw0, x1));
                        a10 = wasm_f32x4_add(a10, wasm_f32x4_mul(vw1, x0));
                        a11 = wasm_f32x4_add(a11, wasm_f32x4_mul(vw1, x1));
                        a20 = wasm_f32x4_add(a20, wasm_f32x4_mul(vw2, x0));
                        a21 = wasm_f32x4_add(a21, wasm_f32x4_mul(vw2, x1));
                        a30 = wasm_f32x4_add(a30, wasm_f32x4_mul(vw3, x0));
                        a31 = wasm_f32x4_add(a31, wasm_f32x4_mul(vw3, x1));
                    }
                    float* o0 = output + static_cast<size_t>(oc + 0) * s_count + s;
                    float* o1 = output + static_cast<size_t>(oc + 1) * s_count + s;
                    float* o2 = output + static_cast<size_t>(oc + 2) * s_count + s;
                    float* o3 = output + static_cast<size_t>(oc + 3) * s_count + s;
                    wasm_v128_store(o0, apply_act_wasm(a00, act));
                    wasm_v128_store(o0 + 4, apply_act_wasm(a01, act));
                    wasm_v128_store(o1, apply_act_wasm(a10, act));
                    wasm_v128_store(o1 + 4, apply_act_wasm(a11, act));
                    wasm_v128_store(o2, apply_act_wasm(a20, act));
                    wasm_v128_store(o2 + 4, apply_act_wasm(a21, act));
                    wasm_v128_store(o3, apply_act_wasm(a30, act));
                    wasm_v128_store(o3 + 4, apply_act_wasm(a31, act));
                }
                for (; oc < cout; ++oc) {
                    const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
                    v128_t a0 = wasm_f32x4_splat(bias ? bias[oc] : 0.0F), a1 = a0;
                    for (int ic = 0; ic < cin; ++ic) {
                        const float* in_ptr = input + static_cast<size_t>(ic) * s_count + s;
                        const v128_t vw = wasm_f32x4_splat(w_row[ic]);
                        a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(vw, wasm_v128_load(in_ptr)));
                        a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(vw, wasm_v128_load(in_ptr + 4)));
                    }
                    float* o = output + static_cast<size_t>(oc) * s_count + s;
                    wasm_v128_store(o, apply_act_wasm(a0, act));
                    wasm_v128_store(o + 4, apply_act_wasm(a1, act));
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

        void depthwise_conv_nchw_wasm(const float* input,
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
            if (sh != 1 || sw != 1) {
                depthwise_conv_nchw_scalar(input,
                                           weights,
                                           bias,
                                           output,
                                           channels,
                                           in_h,
                                           in_w,
                                           out_h,
                                           out_w,
                                           kh,
                                           kw,
                                           sh,
                                           sw,
                                           pad_t,
                                           pad_l,
                                           act);
                return;
            }
            const size_t in_plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
            const size_t out_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
            const size_t k_plane = static_cast<size_t>(kh) * static_cast<size_t>(kw);
            const int x_safe_beg = std::min(out_w, pad_l);
            const int x_safe_end = std::max(x_safe_beg, std::min(out_w, in_w - kw + 1 + pad_l));

            for (int c = 0; c < channels; ++c) {
                const float* in_c = input + static_cast<size_t>(c) * in_plane;
                const float* w_c = weights + static_cast<size_t>(c) * k_plane;
                float* out_c = output + static_cast<size_t>(c) * out_plane;
                const float b = bias ? bias[c] : 0.0F;
                const v128_t vb = wasm_f32x4_splat(b);
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    auto scalar_px = [&](int ox) {
                        const int ix_base = ox - pad_l;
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
                    for (int ox = 0; ox < x_safe_beg; ++ox) scalar_px(ox);
                    int ox = x_safe_beg;
                    for (; ox + 4 <= x_safe_end; ox += 4) {
                        v128_t acc = vb;
                        const int ix_base = ox - pad_l;
                        for (int ky = 0; ky < kh; ++ky) {
                            const int iy = iy_base + ky;
                            if (iy < 0 || iy >= in_h)
                                continue;
                            const float* in_row = in_c + static_cast<size_t>(iy) * static_cast<size_t>(in_w) + ix_base;
                            const float* w_row = w_c + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                            for (int kx = 0; kx < kw; ++kx) {
                                acc = wasm_f32x4_add(
                                    acc,
                                    wasm_f32x4_mul(wasm_v128_load(in_row + kx), wasm_f32x4_splat(w_row[kx])));
                            }
                        }
                        wasm_v128_store(out_row + ox, apply_act_wasm(acc, act));
                    }
                    for (; ox < out_w; ++ox) scalar_px(ox);
                }
            }
        }

        const EffectsOps kBaselineOps{
            &all_finite_scalar,
            &horizontal_blur_rgb_scalar,
            &vertical_blur_rgb_wasm,
            &horizontal_blur_rgba_scalar,
            &vertical_blur_rgba_wasm,
            &box_filter_1ch_wasm,
            &downsample_rgba_to_rgb_scalar,
            &downsample_rgba_to_luma_scalar,
            &composite_row_from_rgb_scalar,
            &composite_row_from_rgba_scalar,
            &resize_rgba_to_planar_chw_scalar,
            &conv1x1_nchw_wasm,
            &conv1x1_q8_nchw_scalar,
            &depthwise_conv_nchw_wasm,
            &conv3x3_s2_nchw_scalar,
            &resize_bilinear_nchw_scalar,
            &add_nchw_scalar,
            &mul_channel_nchw_scalar,
            &global_avg_pool_nchw_scalar,
            &guided_filter_coeffs_scalar,
            &guided_filter_ema_scalar,
            &premul_blur_row_scalar,
            &normalize_blur_rgb_scalar,
            &upsample_mask_row_q15_scalar,
            &upsample_rgb_row_u8_scalar,
            &composite_cached_blur_row_scalar,
            &composite_cached_replace_row_scalar,
            &upsample_f32_row_scalar,
            &eval_guided_mask_row_q15_scalar,
        };

#else

        const EffectsOps kBaselineOps = kScalarOps;

#endif

        // =========================================================================
        // Runtime CPUID + OSXSAVE detection (x86_64) & lock-free dispatch
        // =========================================================================

        bool detect_avx2_fma() noexcept {
#if defined(DSEG_X86_RTCD) && (defined(__x86_64__) || defined(_M_X64))
            uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
            int info[4]{};
            __cpuid(info, 0);
            const uint32_t max_leaf = static_cast<uint32_t>(info[0]);
            if (max_leaf < 7)
                return false;
            __cpuid(info, 1);
            ecx = static_cast<uint32_t>(info[2]);
            const bool has_osxsave = (ecx & (1u << 27)) != 0;
            const bool has_avx = (ecx & (1u << 28)) != 0;
            const bool has_fma = (ecx & (1u << 12)) != 0;
            if (!has_osxsave || !has_avx || !has_fma)
                return false;
            const uint64_t xcr0 = _xgetbv(0);
            if ((xcr0 & 0x6u) != 0x6u)
                return false;
            __cpuidex(info, 7, 0);
            ebx = static_cast<uint32_t>(info[1]);
            return (ebx & (1u << 5)) != 0;
#else
            const unsigned int max_leaf = __get_cpuid_max(0, nullptr);
            if (max_leaf < 7)
                return false;
            if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx))
                return false;
            const bool has_osxsave = (ecx & (1u << 27)) != 0;
            const bool has_avx = (ecx & (1u << 28)) != 0;
            const bool has_fma = (ecx & (1u << 12)) != 0;
            if (!has_osxsave || !has_avx || !has_fma)
                return false;
            uint32_t xcr0_lo = 0, xcr0_hi = 0;
            __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            if ((xcr0_lo & 0x6u) != 0x6u)
                return false;
            if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
                return false;
            return (ebx & (1u << 5)) != 0;
#endif
#else
            return false;
#endif
        }

        bool detect_avx512() noexcept {
#if defined(DSEG_X86_RTCD) && defined(DSEG_HAVE_AVX512) && (defined(__x86_64__) || defined(_M_X64))
            if (!detect_avx2_fma())
                return false;
            uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
            const uint64_t xcr0 = _xgetbv(0);
            if ((xcr0 & 0xE6u) != 0xE6u)
                return false;
            int info[4]{};
            __cpuidex(info, 7, 0);
            ebx = static_cast<uint32_t>(info[1]);
            const bool has_f = (ebx & (1u << 16)) != 0;
            const bool has_vl = (ebx & (1u << 31)) != 0;
            return has_f && has_vl;
#else
            uint32_t xcr0_lo = 0, xcr0_hi = 0;
            __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
            if ((xcr0_lo & 0xE6u) != 0xE6u)
                return false;
            if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
                return false;
            const bool has_f = (ebx & (1u << 16)) != 0;
            const bool has_vl = (ebx & (1u << 31)) != 0;
            return has_f && has_vl;
#endif
#else
            return false;
#endif
        }

        bool detect_avx512_vnni() noexcept {
#if defined(DSEG_X86_RTCD) && defined(DSEG_HAVE_AVX512_VNNI) && (defined(__x86_64__) || defined(_M_X64))
            if (!detect_avx512())
                return false;
            uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
            int info[4]{};
            __cpuidex(info, 7, 0);
            ecx = static_cast<uint32_t>(info[2]);
            return (ecx & (1u << 11)) != 0;
#else
            if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx))
                return false;
            return (ecx & (1u << 11)) != 0;
#endif
#else
            return false;
#endif
        }

#ifdef DSEG_ENABLE_TEST_HOOKS
        constinit std::atomic<SimdBackend> g_override{SimdBackend::Auto};
#endif
    } // namespace

#ifdef DSEG_X86_RTCD
    const EffectsOps& get_avx2_ops() noexcept;
#ifdef DSEG_HAVE_AVX512
    const EffectsOps& get_avx512_ops() noexcept;
#endif
#ifdef DSEG_HAVE_AVX512_VNNI
    const EffectsOps& get_avx512_vnni_ops() noexcept;
#endif
#endif

    void pack_conv1x1_weights_q8(const float* weights,
                                 int cin,
                                 int cout,
                                 int8_t* weights_packed,
                                 float* weight_scales,
                                 int32_t* weight_col_sums) noexcept {
        if (cin <= 0 || cout <= 0)
            return;
        const size_t cin_sz = static_cast<size_t>(cin);
        const size_t cin_pad = (cin_sz + 3u) & ~size_t{3u};
        const size_t cin4 = cin_pad / 4u;
        const int oc_blk_end = cout & ~7;

        for (int oc = 0; oc < cout; ++oc) {
            const float* w_row = weights + static_cast<size_t>(oc) * cin_sz;
            float max_abs = 0.0F;
            for (size_t ic = 0; ic < cin_sz; ++ic) {
                const float a = std::abs(w_row[ic]);
                if (a > max_abs)
                    max_abs = a;
            }
            const float scale = (std::isfinite(max_abs) && max_abs > 1.0e-30F) ? (max_abs / 127.0F) : 0.0F;
            const float inv_scale = scale > 0.0F ? (127.0F / max_abs) : 0.0F;
            weight_scales[oc] = scale;

            const bool in_blk8 = oc < oc_blk_end;
            const int oc_blk = oc & ~7;
            const int oc_sub = oc & 7;
            int8_t* dst_base =
                in_blk8 ? (weights_packed + static_cast<size_t>(oc_blk) * cin_pad + static_cast<size_t>(oc_sub) * 4u)
                        : (weights_packed + static_cast<size_t>(oc) * cin_pad);
            const size_t dst_step = in_blk8 ? 32u : 4u;

            int32_t col_sum = 0;
            for (size_t ic4 = 0; ic4 < cin4; ++ic4) {
                int8_t* dst = dst_base + ic4 * dst_step;
                for (size_t k = 0; k < 4u; ++k) {
                    const size_t ic = ic4 * 4u + k;
                    if (ic < cin_sz) {
                        const float scaled = std::clamp(w_row[ic] * inv_scale, -127.0F, 127.0F);
                        const int32_t q = static_cast<int32_t>(std::lrintf(scaled));
                        dst[k] = static_cast<int8_t>(q);
                        col_sum += q;
                    } else {
                        dst[k] = 0;
                    }
                }
            }
            weight_col_sums[oc] = col_sum;
        }
    }

#ifdef DSEG_HAVE_DOTPROD
    const EffectsOps& get_dotprod_ops(const EffectsOps& baseline) noexcept;
#endif

    bool cpu_supports_dotprod() noexcept {
#if defined(DSEG_HAVE_DOTPROD) && defined(__APPLE__)
        static const bool supported = [] {
            int value = 0;
            size_t size = sizeof(value);
            return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, nullptr, 0) == 0 && value == 1;
        }();
        return supported;
#elif defined(DSEG_HAVE_DOTPROD) && defined(__linux__) && defined(HWCAP_ASIMDDP)
        static const bool supported = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
        return supported;
#else
        return false;
#endif
    }

    bool cpu_supports_avx2_fma() noexcept {
        static constinit std::atomic<int> supported{-1};
        int value = supported.load(std::memory_order_acquire);
        if (value == -1) {
            const int detected = detect_avx2_fma();
            if (supported.compare_exchange_strong(value, detected, std::memory_order_acq_rel))
                return detected;
        }
        return value != 0;
    }

    bool cpu_supports_avx512() noexcept {
        static constinit std::atomic<int> supported{-1};
        int value = supported.load(std::memory_order_acquire);
        if (value == -1) {
            const int detected = detect_avx512();
            if (supported.compare_exchange_strong(value, detected, std::memory_order_acq_rel))
                return detected;
        }
        return value != 0;
    }

    bool cpu_supports_avx512_vnni() noexcept {
        static constinit std::atomic<int> supported{-1};
        int value = supported.load(std::memory_order_acquire);
        if (value == -1) {
            const int detected = detect_avx512_vnni();
            if (supported.compare_exchange_strong(value, detected, std::memory_order_acq_rel))
                return detected;
        }
        return value != 0;
    }

#ifdef DSEG_ENABLE_TEST_HOOKS
    const EffectsOps& get_scalar_ops() noexcept { return kScalarOps; }
    const EffectsOps& get_baseline_ops() noexcept { return kBaselineOps; }

    void set_simd_backend_override(SimdBackend backend) noexcept {
        g_override.store(backend, std::memory_order_release);
    }

    SimdBackend get_simd_backend_override() noexcept { return g_override.load(std::memory_order_acquire); }
#endif

    SimdBackend active_simd_backend() noexcept {
#ifdef DSEG_ENABLE_TEST_HOOKS
        const auto requested = get_simd_backend_override();
        if (requested == SimdBackend::Scalar || requested == SimdBackend::Baseline)
            return requested;
        if (requested == SimdBackend::DotProd)
            return cpu_supports_dotprod() ? SimdBackend::DotProd : SimdBackend::Baseline;
        if (requested == SimdBackend::Avx2)
            return cpu_supports_avx2_fma() ? SimdBackend::Avx2 : SimdBackend::Baseline;
        if (requested == SimdBackend::Avx512)
            return cpu_supports_avx512() ? SimdBackend::Avx512
                                         : (cpu_supports_avx2_fma() ? SimdBackend::Avx2 : SimdBackend::Baseline);
        if (requested == SimdBackend::Avx512Vnni)
            return cpu_supports_avx512_vnni()
                       ? SimdBackend::Avx512Vnni
                       : (cpu_supports_avx512() ? SimdBackend::Avx512
                                                : (cpu_supports_avx2_fma() ? SimdBackend::Avx2 : SimdBackend::Baseline));
#endif
        if (cpu_supports_dotprod())
            return SimdBackend::DotProd;
        if (cpu_supports_avx512_vnni())
            return SimdBackend::Avx512Vnni;
        if (cpu_supports_avx512())
            return SimdBackend::Avx512;
        return cpu_supports_avx2_fma() ? SimdBackend::Avx2 : SimdBackend::Baseline;
    }

    const EffectsOps& get_effects_ops() noexcept {
        const auto backend = active_simd_backend();
#ifdef DSEG_HAVE_DOTPROD
        if (backend == SimdBackend::DotProd)
            return get_dotprod_ops(kBaselineOps);
#endif
#ifdef DSEG_X86_RTCD
#ifdef DSEG_HAVE_AVX512_VNNI
        if (backend == SimdBackend::Avx512Vnni)
            return get_avx512_vnni_ops();
#endif
#ifdef DSEG_HAVE_AVX512
        if (backend == SimdBackend::Avx512)
            return get_avx512_ops();
#endif
        if (backend == SimdBackend::Avx2)
            return get_avx2_ops();
#endif
        return backend == SimdBackend::Scalar ? kScalarOps : kBaselineOps;
    }
} // namespace dseg::detail
