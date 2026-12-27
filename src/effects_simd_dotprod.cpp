#include "effects_simd_common.hpp"

#include <cmath>
#include <cstring>

#ifndef __ARM_FEATURE_DOTPROD
#error This translation unit requires ARM dot product instructions
#endif

namespace dseg::detail {
    namespace {
        // Each block holds eight spatial positions interleaved in groups of four channels.
        void pack_tile(const float* input,
                       size_t stride,
                       size_t cin,
                       size_t len,
                       size_t padded,
                       float minimum,
                       float inv_scale,
                       uint8_t* scratch) {
            for (size_t ic = 0; ic < cin; ic += 4) {
                for (size_t s = 0; s < len; s += 8) {
                    uint8x8x4_t group{};
                    for (size_t k = 0; k < 4 && ic + k < cin; ++k) {
                        const float* src = input + (ic + k) * stride + s;
                        float tail[8]{};
                        if (len - s < 8) {
                            std::memcpy(tail, src, (len - s) * sizeof(float));
                            src = tail;
                        }
                        auto quantize = [&](const float* p) {
                            const auto q = vmulq_n_f32(vsubq_f32(vld1q_f32(p), vdupq_n_f32(minimum)), inv_scale);
                            return vqmovn_u32(vcvtq_u32_f32(vrndiq_f32(q)));
                        };
                        const auto bytes = vqmovn_u16(vcombine_u16(quantize(src), quantize(src + 4)));
                        group.val[k] = veor_u8(bytes, vdup_n_u8(128));
                    }
                    vst4_u8(scratch + s * padded + ic * 8, group);
                }
            }
        }

        // Weights are packed in blocks of eight outputs, followed by individual rows.
        template<int Rows>
        void project(const uint8_t* scratch,
                     size_t padded,
                     size_t len,
                     const int8_t* weights,
                     const float* scales,
                     const int32_t* sums,
                     const float* bias,
                     float* output,
                     size_t stride,
                     float minimum,
                     float scale,
                     FusedActivation act) {
            for (size_t s = 0; s < len; s += 8) {
                int32x4_t lo[Rows], hi[Rows];
                for (int j = 0; j < Rows; ++j) {
                    // Undo centering modulo 2^32 before float conversion, including on wraparound.
                    lo[j] = hi[j] = vreinterpretq_s32_u32(vdupq_n_u32(static_cast<uint32_t>(sums[j]) << 7));
                }
                for (size_t ic = 0; ic < padded; ic += 4) {
                    const auto* x = scratch + s * padded + ic * 8;
                    const auto a = vreinterpretq_s8_u8(vld1q_u8(x));
                    const auto b = vreinterpretq_s8_u8(vld1q_u8(x + 16));
                    if constexpr (Rows == 8) {
                        for (int j : {0, 4}) {
                            const auto w = vld1q_s8(weights + ic * 8 + j * 4);
                            lo[j] = vdotq_laneq_s32(lo[j], a, w, 0);
                            hi[j] = vdotq_laneq_s32(hi[j], b, w, 0);
                            lo[j + 1] = vdotq_laneq_s32(lo[j + 1], a, w, 1);
                            hi[j + 1] = vdotq_laneq_s32(hi[j + 1], b, w, 1);
                            lo[j + 2] = vdotq_laneq_s32(lo[j + 2], a, w, 2);
                            hi[j + 2] = vdotq_laneq_s32(hi[j + 2], b, w, 2);
                            lo[j + 3] = vdotq_laneq_s32(lo[j + 3], a, w, 3);
                            hi[j + 3] = vdotq_laneq_s32(hi[j + 3], b, w, 3);
                        }
                    } else {
                        int32_t word;
                        std::memcpy(&word, weights + ic, sizeof(word));
                        const auto w = vreinterpretq_s8_s32(vdupq_n_s32(word));
                        lo[0] = vdotq_s32(lo[0], a, w);
                        hi[0] = vdotq_s32(hi[0], b, w);
                    }
                }
                for (int j = 0; j < Rows; ++j) {
                    const auto offset =
                        vdupq_n_f32(std::fma(minimum * scales[j], static_cast<float>(sums[j]), bias ? bias[j] : 0.0F));
                    auto finish = [&](int32x4_t dot) {
                        return apply_act_neon(vfmaq_n_f32(offset, vcvtq_f32_s32(dot), scale * scales[j]), act);
                    };
                    float* dst = output + j * stride + s;
                    float tail[8];
                    float* ptr = len - s < 8 ? tail : dst;
                    vst1q_f32(ptr, finish(lo[j]));
                    vst1q_f32(ptr + 4, finish(hi[j]));
                    if (len - s < 8)
                        std::memcpy(dst, tail, (len - s) * sizeof(float));
                }
            }
        }

        void conv1x1_q8_nchw_dotprod(const float* input,
                                     const int8_t* weights,
                                     const float* scales,
                                     const int32_t* sums,
                                     const float* bias,
                                     uint8_t* scratch,
                                     float* output,
                                     int cin,
                                     int cout,
                                     int spatial,
                                     FusedActivation act) {
            if (cin <= 0 || cout <= 0 || spatial <= 0)
                return;
            const size_t stride = spatial;
            const size_t count = cin * stride;
            auto low = vdupq_n_f32(input[0]), high = low;
            size_t i = 0;
            for (; i + 4 <= count; i += 4) {
                const auto x = vld1q_f32(input + i);
                low = vminq_f32(low, x);
                high = vmaxq_f32(high, x);
            }
            float minimum = vminvq_f32(low), maximum = vmaxvq_f32(high);
            for (; i < count; ++i) {
                minimum = std::min(minimum, input[i]);
                maximum = std::max(maximum, input[i]);
            }
            const float range = maximum - minimum;
            const bool valid = std::isfinite(range) && range > 1.e-30F;
            const float scale = valid ? range * (1.0F / 255.0F) : 0.0F;
            const float inv_scale = valid ? 255.0F / range : 0.0F;
            const size_t padded = (static_cast<size_t>(cin) + 3) & ~size_t{3};
            const size_t tile = conv1x1_q8_tile_spatial(cin, spatial);
            for (size_t s = 0; s < stride; s += tile) {
                const size_t len = std::min(tile, stride - s);
                pack_tile(input + s, stride, cin, len, padded, minimum, inv_scale, scratch);
                auto block = [&]<int Rows>(int oc) {
                    project<Rows>(scratch,
                                  padded,
                                  len,
                                  weights + oc * padded,
                                  scales + oc,
                                  sums + oc,
                                  bias ? bias + oc : nullptr,
                                  output + oc * stride + s,
                                  stride,
                                  minimum,
                                  scale,
                                  act);
                };
                int oc = 0;
                for (; oc <= cout - 8; oc += 8) block.operator()<8>(oc);
                for (; oc < cout; ++oc) block.operator()<1>(oc);
            }
        }
    } // namespace

    const EffectsOps& get_dotprod_ops(const EffectsOps& baseline) noexcept {
        static const EffectsOps ops = [&] {
            auto result = baseline;
            result.conv1x1_q8_nchw = &conv1x1_q8_nchw_dotprod;
            return result;
        }();
        return ops;
    }
} // namespace dseg::detail
