#pragma once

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

    class Compositor {
    public:
        Compositor();
        ~Compositor();

        // Resets temporal mask smoothing state (call on camera reopen, device switch, or rotation change).
        void reset() noexcept;

        // Refines a 256x144 segmentation mask with edge-aware Guided Filter and motion-aware temporal EMA.
        [[nodiscard]] std::expected<std::span<const float>, std::string>
        refine_mask(RgbaView guide, std::span<const float> mask, bool is_replace = false);

        // Produces a normalized-convolution background-only blurred RGBA image (same dimensions as small_rgba)
        // for browser offscreen compositing without foreground color halo bleed.
        [[nodiscard]] std::expected<std::span<const uint8_t>, std::string>
        blur_background_rgba(RgbaView small_rgba, std::span<const float> refined_mask);

        [[nodiscard]] std::expected<std::span<const uint8_t>, std::string> blur(RgbaView foreground,
                                                                                std::span<const float> mask);
        [[nodiscard]] std::expected<std::span<const uint8_t>, std::string>
        replace(RgbaView foreground, std::span<const float> mask, RgbaView background);

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

} // namespace dseg
