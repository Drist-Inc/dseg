#pragma once

#include <dseg/compositor.hpp>
#include <dseg/segmenter.hpp>
#include <dseg/test_hooks.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

// Keep checks active under NDEBUG.
#define CHECK(expr)                                                                                                    \
    do {                                                                                                               \
        if (!(expr)) {                                                                                                 \
            std::fprintf(stderr, "%s:%d failed %s\n", __FILE__, __LINE__, #expr);                                      \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (false)

namespace test {
    using namespace dseg;
    using namespace dseg::detail;
    constexpr auto pixels = Segmenter::kMaskPixels;
    constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();

    inline auto backends() {
        std::vector result{SimdBackend::Baseline, SimdBackend::Scalar};
        if (cpu_supports_dotprod())
            result.push_back(SimdBackend::DotProd);
        if (cpu_supports_avx2_fma())
            result.push_back(SimdBackend::Avx2);
        if (cpu_supports_avx512())
            result.push_back(SimdBackend::Avx512);
        if (cpu_supports_avx512_vnni())
            result.push_back(SimdBackend::Avx512Vnni);
        return result;
    }

    inline void put(std::vector<std::byte>& data, size_t pos, uint32_t value, int bytes = 4) {
        for (int i = 0; i < bytes; ++i) data.at(pos + i) = std::byte((value >> (8 * i)) & 255);
    }

    // A 1x1 projection of the first normalized channel plus a bias of 0.25.
    inline auto tiny_model() {
        std::vector<std::byte> data(134);
        const uint32_t header[] = {0x47455344, 1, 256, 144, 2, 2, 1, 3, 1, 1, 0, 3, 144, 256, 1, 1, 144, 256};
        for (size_t i = 0; i < std::size(header); ++i) put(data, i * 4, header[i]);
        for (int i : {72, 74, 75, 76, 77, 82, 96, 112}) data[i] = std::byte{1};
        put(data, 88, UINT32_MAX);
        put(data, 92, UINT32_MAX);
        put(data, 104, 3);
        put(data, 124, 0x3c00, 2);
        put(data, 130, 0x3e800000);
        return data;
    }

    inline auto model() {
#ifdef DSEG_MODEL_FILE
        std::ifstream input(DSEG_MODEL_FILE, std::ios::binary | std::ios::ate);
        CHECK(input && input.tellg() > 0);
        std::vector<std::byte> data(static_cast<size_t>(input.tellg()));
        input.seekg(0);
        CHECK(input.read(reinterpret_cast<char*>(data.data()), data.size()));
        std::printf("Model %s (%zu bytes)\n", DSEG_MODEL_FILE, data.size());
        return data;
#else
        std::puts("No external model configured, using synthetic 1x1 model");
        return tiny_model();
#endif
    }

    inline void pattern(std::span<uint8_t> image, unsigned seed) {
        std::mt19937 rng(seed);
        for (auto& c : image) c = static_cast<uint8_t>(rng());
    }

    inline void check_mask(std::span<const float> mask) {
        CHECK(mask.size() == pixels);
        for (float v : mask) CHECK(v >= 0 && v <= 1);
    }

    inline void check_image(std::span<const uint8_t> image, size_t count) {
        CHECK(image.size() == 4 * count);
        for (size_t i = 3; i < image.size(); i += 4) CHECK(image[i] == 255);
    }
} // namespace test
