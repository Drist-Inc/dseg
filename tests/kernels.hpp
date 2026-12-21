#pragma once
#include "test_support.hpp"

namespace test {
    // Use the identical cases with page-backed storage and ordinary vectors.
    template<class T>
    void freeze(T& buffer) {
        if constexpr (requires { buffer.read_only(); })
            buffer.read_only();
    }

    template<template<class> class Buffer, class Report>
    void kernels(const EffectsOps& ops, int w, int h, float scale, Report report) {
        const int n = w * h, stride = 4 * w + 3;
        std::mt19937 rng(761 + w);
        auto fill = [&](auto& buf, float factor) {
            for (auto& x : buf) x = (static_cast<float>(rng() % 2001) - 1000) * 0.001F * factor;
            freeze(buf);
        };
        auto floats = [&](const char* name, int count, auto run) {
            Buffer<float> out(count);
            std::fill(out.begin(), out.end(), nan_value);
            run(out.data());
            for (float x : out) CHECK(std::isfinite(x));
            report(name, std::span<const float>(out.data(), count));
        };
        Buffer<float> input(n * 3);
        fill(input, scale);
        CHECK(ops.all_finite(input.data(), n * 3));
        for (auto invalid : {nan_value, INFINITY, -INFINITY}) {
            Buffer<float> bad(w);
            std::fill(bad.begin(), bad.end(), 0.0F);
            bad[w - 1] = invalid;
            freeze(bad);
            CHECK(!ops.all_finite(bad.data(), w));
        }
        const int radius = w % 7 + 1;
        for (int c : {1, 3, 4}) {
            Buffer<float> src(n * c), col(w * c);
            fill(src, scale);
            if (c == 1) {
                Buffer<float> scratch(n);
                floats("box", n, [&](auto out) {
                    ops.box_filter_1ch(src.data(), scratch.data(), out, col.data(), w, h, radius);
                });
            } else {
                auto hor = c == 3 ? ops.horizontal_blur_rgb : ops.horizontal_blur_rgba;
                auto ver = c == 3 ? ops.vertical_blur_rgb : ops.vertical_blur_rgba;
                floats("horizontal", n * c, [&](auto out) { hor(src.data(), out, w, h, radius); });
                floats("vertical", n * c, [&](auto out) { ver(src.data(), out, col.data(), w, h, radius); });
            }
        }

        Buffer<uint8_t> bgra(stride * (h - 1) + 4 * w);
        pattern({bgra.data(), bgra.size()}, w);
        freeze(bgra);
        Buffer<int> x0(w), x1(w), y0(h), y1(h);
        Buffer<float> wx(w), wy(h);
        auto axis = [&](auto& a, auto& b, auto& t, int len) {
            for (int i = 0; i < len; ++i) {
                a[i] = i;
                b[i] = std::min(i + 1, len - 1);
                t[i] = float(rng() % 101) * 0.01F;
            }
            freeze(a);
            freeze(b);
            freeze(t);
        };
        axis(x0, x1, wx, w);
        axis(y0, y1, wy, h);
        auto resize = [&](const char* name, int count, auto func) {
            floats(name, count, [&](auto out) {
                func(bgra.data(), stride, x0.data(), x1.data(), wx.data(), w, y0.data(), y1.data(), wy.data(), h, out);
            });
        };
        resize("rgb", 3 * n, ops.downsample_rgba_to_rgb);
        resize("luma", n, ops.downsample_rgba_to_luma);
        resize("chw", 3 * n, ops.resize_rgba_to_planar_chw);

        Buffer<float> rgb(w * 3), mask(w), mv(w), r(w), g(w), b(w);
        fill(rgb, 255);
        fill(mask, 1.5F);
        auto blend = [&](const char* name, auto func, const auto* row0, const auto* row1) {
            Buffer<uint8_t> out(w * 4);
            std::fill(out.begin(), out.end(), 0xa5);
            func(bgra.data() + (h - 1) * stride,
                 out.data(),
                 w,
                 mask.data(),
                 wx.data(),
                 0.31F,
                 w,
                 x0.data(),
                 x1.data(),
                 wx.data(),
                 mv.data(),
                 row0,
                 row1,
                 0.73F,
                 w,
                 x0.data(),
                 x1.data(),
                 wx.data(),
                 r.data(),
                 g.data(),
                 b.data());
            std::span<const uint8_t> image(out.data(), 4 * w);
            check_image(image, w);
            report(name, image);
        };
        blend("blend_rgb", ops.composite_row_from_rgb, rgb.data(), rgb.data());
        blend("blend_rgba", ops.composite_row_from_rgba, bgra.data(), bgra.data() + (h - 1) * stride);

        Buffer<float> weights(3 * 7), bias(7), conv3(3 * 7 * 9);
        fill(weights, 1);
        fill(bias, 0.5F);
        fill(conv3, 0.2F);
        for (auto act : {FusedActivation::None, FusedActivation::Relu, FusedActivation::HardSwish}) {
            const auto* add = act == FusedActivation::None ? nullptr : bias.data();
            floats("conv1x1", n * 7, [&](auto out) {
                ops.conv1x1_nchw(input.data(), weights.data(), add, out, 3, 7, n, act);
            });
            int oh = (h + 1) / 2, ow = (w + 1) / 2;
            floats("conv3x3", oh * ow * 7, [&](auto out) {
                ops.conv3x3_s2_nchw(input.data(), conv3.data(), add, out, 3, 7, h, w, oh, ow, 1, 1, act);
            });
            for (int k : {3, 5})
                for (int step : {1, 2, 3}) {
                    Buffer<float> dw(3 * k * k);
                    fill(dw, 0.2F);
                    oh = (h + step - 1) / step;
                    ow = (w + step - 1) / step;
                    floats("depthwise", 3 * oh * ow, [&](auto out) {
                        ops.depthwise_conv_nchw(input.data(),
                                                dw.data(),
                                                add,
                                                out,
                                                3,
                                                h,
                                                w,
                                                oh,
                                                ow,
                                                k,
                                                k,
                                                step,
                                                step,
                                                k / 2,
                                                k / 2,
                                                act);
                    });
                }
        }
    }
} // namespace test
