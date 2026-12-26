#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>

namespace dseg {

    class Segmenter {
    public:
        static constexpr int kMaskWidth = 256;
        static constexpr int kMaskHeight = 144;
        static constexpr size_t kMaskPixels = static_cast<size_t>(kMaskWidth) * kMaskHeight;

        struct Options {
            bool quantize_int8 = false;
        };

        static std::expected<std::unique_ptr<Segmenter>, std::string> create(std::span<const std::byte> model);
        static std::expected<std::unique_ptr<Segmenter>, std::string> create(std::span<const std::byte> model,
                                                                             Options options);
        ~Segmenter();

        // Bilinearly resizes RGBA input into planar float CHW in [-1, 1] (3 * kMaskPixels floats).
        [[nodiscard]] static std::expected<void, std::string>
        resize_input(std::span<const uint8_t> rgba, int width, int height, int stride, std::span<float> rgb_chw);

        [[nodiscard]] std::expected<std::span<const float>, std::string>
        process(std::span<const uint8_t> rgba, int width, int height, int stride);

    private:
        struct Impl;
        explicit Segmenter(std::unique_ptr<Impl> impl);

        std::unique_ptr<Impl> impl_;
    };

} // namespace dseg
