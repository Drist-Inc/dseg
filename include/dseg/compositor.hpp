#pragma once

#include "dseg/segmenter.hpp"

#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

namespace dseg {

    struct RgbaView {
        std::span<const uint8_t> pixels;
        int width = 0;
        int height = 0;
        int stride = 0;
    };

    struct RgbaMutView {
        std::span<uint8_t> pixels;
        int width = 0;
        int height = 0;
        int stride = 0;
    };

    struct GuidedCoeffsView {
        std::span<const float> a;
        std::span<const float> b;
        int width = Segmenter::kMaskWidth;
        int height = Segmenter::kMaskHeight;
    };

    struct BlurBackgroundView {
        std::span<const uint8_t> pixels;
        int width = 0;
        int height = 0;
        int stride = 0;
    };

    class Compositor {
    public:
        static constexpr size_t kGuidedCoeffPlaneElements = Segmenter::kMaskPixels;
        static constexpr size_t kGuidedCoeffPlaneBytes = kGuidedCoeffPlaneElements * sizeof(uint16_t);
        static constexpr size_t kGuidedCoeffsRg16fElements = Segmenter::kMaskPixels * 2;
        static constexpr size_t kGuidedCoeffsRg16fBytes = kGuidedCoeffsRg16fElements * sizeof(uint16_t);

        Compositor();
        ~Compositor();

        // Resets temporal mask smoothing state (call on camera reopen, device switch, or rotation change).
        void reset() noexcept;

        // Refines a 256x144 segmentation mask with edge-aware Guided Filter and motion-aware temporal EMA.
        [[nodiscard]] std::expected<std::span<const float>, std::string>
        refine_mask(RgbaView guide, std::span<const float> mask, bool is_replace = false);

        // Computes and returns the 256x144 temporal-smoothed Fast Guided Filter coefficients (a, b).
        [[nodiscard]] std::expected<GuidedCoeffsView, std::string>
        compute_guided_coeffs(RgbaView guide, std::span<const float> mask, bool is_replace = false);

        // Returns the most recently computed 256x144 guided filter coefficients (a, b) without recomputing.
        [[nodiscard]] GuidedCoeffsView last_guided_coeffs() const noexcept;

        // Packs 256x144 guided filter (a, b) coefficients into interleaved IEEE-754 binary16 RG16F
        // texels (4 bytes/texel, 147,456 bytes total) for GPU shader upload.
        [[nodiscard]] static std::expected<void, std::string>
        pack_guided_coeffs_rg16f(GuidedCoeffsView coeffs, std::span<uint16_t> dst_rg16f) noexcept;

        // Packs 256x144 guided filter (a, b) coefficients into two separate IEEE-754 binary16 R16F
        // planes (73,728 bytes each, 147,456 bytes total) for QRhiTexture::R16F upload.
        [[nodiscard]] static std::expected<void, std::string>
        pack_guided_coeffs_r16f_planes(GuidedCoeffsView coeffs,
                                       std::span<uint16_t> dst_a_r16f,
                                       std::span<uint16_t> dst_b_r16f) noexcept;

        // Produces a normalized-convolution background-only blurred RGBA image (same dimensions as small_rgba)
        // for browser offscreen compositing without foreground color halo bleed.
        [[nodiscard]] std::expected<std::span<const uint8_t>, std::string>
        blur_background_rgba(RgbaView small_rgba, std::span<const float> refined_mask);

        // Refines the mask (updating guided coefficients) and produces the <=320px blurred background RGBA8
        // texture for GPU compositing without performing full-resolution CPU compositing.
        [[nodiscard]] std::expected<BlurBackgroundView, std::string>
        blur_background_for_gpu(RgbaView foreground, std::span<const float> mask);

        [[nodiscard]] std::expected<std::span<const uint8_t>, std::string> blur(RgbaView foreground,
                                                                                std::span<const float> mask);
        [[nodiscard]] std::expected<void, std::string>
        blur_into(RgbaView foreground, std::span<const float> mask, RgbaMutView output);

        [[nodiscard]] std::expected<std::span<const uint8_t>, std::string>
        replace(RgbaView foreground, std::span<const float> mask, RgbaView background);
        [[nodiscard]] std::expected<void, std::string>
        replace_into(RgbaView foreground, std::span<const float> mask, RgbaView background, RgbaMutView output);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace dseg
