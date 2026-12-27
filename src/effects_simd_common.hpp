#pragma once

#include <algorithm>
#include <cstddef>

#if defined(__aarch64__) || defined(_M_ARM64)
#include "dseg/effects_simd.hpp"
#include <arm_neon.h>
#endif

namespace dseg::detail {
#if defined(__aarch64__) || defined(_M_ARM64)
    static inline float32x4_t apply_act_neon(float32x4_t v, FusedActivation act) noexcept {
        if (act == FusedActivation::Relu)
            return vmaxnmq_f32(v, vdupq_n_f32(0.0F));
        if (act == FusedActivation::HardSwish) {
            const float32x4_t hs =
                vminq_f32(vmaxq_f32(vfmaq_f32(vdupq_n_f32(0.5F), v, vdupq_n_f32(1.0F / 6.0F)), vdupq_n_f32(0.0F)),
                          vdupq_n_f32(1.0F));
            return vmulq_f32(v, hs);
        }
        return v;
    }
#endif

    template<typename IsaTag, size_t Channels>
    void horizontal_blur_impl(const float* input, float* output, int width, int height, int radius) {
        const float normalization = 1.0F / static_cast<float>(2 * radius + 1);
        const size_t row_stride = static_cast<size_t>(width) * Channels;
        for (int y = 0; y < height; ++y) {
            const float* in_row = input + static_cast<size_t>(y) * row_stride;
            float* out_row = output + static_cast<size_t>(y) * row_stride;
            float sum[Channels]{};
            for (int x = -radius; x <= radius; ++x) {
                const size_t idx = static_cast<size_t>(std::clamp(x, 0, width - 1)) * Channels;
                for (size_t c = 0; c < Channels; ++c) sum[c] += in_row[idx + c];
            }
            if (width > 2 * radius + 1) {
                int x = 0;
                for (; x < radius; ++x) {
                    const size_t idx = static_cast<size_t>(x) * Channels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * Channels;
                    for (size_t c = 0; c < Channels; ++c) {
                        out_row[idx + c] = sum[c] * normalization;
                        sum[c] += in_row[enter + c] - in_row[c];
                    }
                }
                const int mid_end = width - radius - 1;
                for (; x < mid_end; ++x) {
                    const size_t idx = static_cast<size_t>(x) * Channels;
                    const size_t leave = static_cast<size_t>(x - radius) * Channels;
                    const size_t enter = static_cast<size_t>(x + radius + 1) * Channels;
                    for (size_t c = 0; c < Channels; ++c) {
                        out_row[idx + c] = sum[c] * normalization;
                        sum[c] += in_row[enter + c] - in_row[leave + c];
                    }
                }
                const size_t last = static_cast<size_t>(width - 1) * Channels;
                for (; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(x) * Channels;
                    const size_t leave = static_cast<size_t>(x - radius) * Channels;
                    for (size_t c = 0; c < Channels; ++c) {
                        out_row[idx + c] = sum[c] * normalization;
                        sum[c] += in_row[last + c] - in_row[leave + c];
                    }
                }
            } else {
                for (int x = 0; x < width; ++x) {
                    const size_t idx = static_cast<size_t>(x) * Channels;
                    const size_t leave = static_cast<size_t>(std::max(0, x - radius)) * Channels;
                    const size_t enter = static_cast<size_t>(std::min(width - 1, x + radius + 1)) * Channels;
                    for (size_t c = 0; c < Channels; ++c) {
                        out_row[idx + c] = sum[c] * normalization;
                        sum[c] += in_row[enter + c] - in_row[leave + c];
                    }
                }
            }
        }
    }

} // namespace dseg::detail
