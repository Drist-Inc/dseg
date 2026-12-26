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

        // In-range [0, 255] upsampled RGB background (exercises fast Q6 blur compositing path).
        {
            const int small_w = std::max(1, w / 2);
            Buffer<float> rgb_u8(small_w * 3);
            for (auto& v : rgb_u8) v = static_cast<float>(rng() % 2551) * 0.1F;
            freeze(rgb_u8);
            Buffer<int> bx0(w), bx1(w);
            Buffer<float> bwx(w);
            for (int i = 0; i < w; ++i) {
                const float pos = std::clamp((static_cast<float>(i) + 0.5F) * static_cast<float>(small_w) /
                                                 static_cast<float>(w) -
                                             0.5F,
                                             0.0F,
                                             static_cast<float>(small_w - 1));
                const int f = static_cast<int>(pos);
                bx0[i] = f;
                bx1[i] = std::min(f + 1, small_w - 1);
                bwx[i] = pos - static_cast<float>(f);
            }
            freeze(bx0);
            freeze(bx1);
            freeze(bwx);
            Buffer<uint8_t> out(w * 4);
            std::fill(out.begin(), out.end(), 0xa5);
            ops.composite_row_from_rgb(bgra.data() + (h - 1) * stride,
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
                                       rgb_u8.data(),
                                       rgb_u8.data(),
                                       0.47F,
                                       small_w,
                                       bx0.data(),
                                       bx1.data(),
                                       bwx.data(),
                                       r.data(),
                                       g.data(),
                                       b.data());
            std::span<const uint8_t> image(out.data(), 4 * w);
            check_image(image, w);
            report("blend_rgb_u8range", image);
        }

        // Identity 1:1 RGBA replace fast path (bg_wy == 0, bg_x0[x] == x, bg_wx[x] == 0).
        {
            Buffer<int> id_x(w);
            Buffer<float> id_w(w);
            for (int i = 0; i < w; ++i) {
                id_x[i] = i;
                id_w[i] = 0.0F;
            }
            freeze(id_x);
            freeze(id_w);
            Buffer<uint8_t> out(w * 4);
            std::fill(out.begin(), out.end(), 0xa5);
            ops.composite_row_from_rgba(bgra.data() + (h - 1) * stride,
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
                                        bgra.data(),
                                        bgra.data(),
                                        0.0F,
                                        w,
                                        id_x.data(),
                                        id_x.data(),
                                        id_w.data(),
                                        r.data(),
                                        g.data(),
                                        b.data());
            std::span<const uint8_t> image(out.data(), 4 * w);
            check_image(image, w);
            report("blend_rgba_id", image);
        }

        Buffer<float> weights(3 * 7), bias(7), conv3(3 * 7 * 9);
        fill(weights, 1);
        fill(bias, 0.5F);
        fill(conv3, 0.2F);
        constexpr int q_cin = 19, q_cout = 11;
        Buffer<float> q_in(q_cin * n), q_wf(q_cout * q_cin), q_bias(q_cout);
        fill(q_in, scale);
        fill(q_wf, 0.5F);
        fill(q_bias, 0.25F);
        Buffer<int8_t> q_wp(conv1x1_q8_packed_weight_bytes(q_cin, q_cout));
        Buffer<float> q_ws(q_cout);
        Buffer<int32_t> q_cs(q_cout);
        pack_conv1x1_weights_q8(q_wf.data(), q_cin, q_cout, q_wp.data(), q_ws.data(), q_cs.data());
        freeze(q_wp);
        freeze(q_ws);
        freeze(q_cs);
        Buffer<uint8_t> q_scratch(conv1x1_q8_scratch_bytes(q_cin, n));
        for (auto act : {FusedActivation::None, FusedActivation::Relu, FusedActivation::HardSwish}) {
            const auto* add = act == FusedActivation::None ? nullptr : bias.data();
            const auto* q_add = act == FusedActivation::None ? nullptr : q_bias.data();
            floats("conv1x1", n * 7, [&](auto out) {
                ops.conv1x1_nchw(input.data(), weights.data(), add, out, 3, 7, n, act);
            });
            floats("conv1x1_q8", n * q_cout, [&](auto out) {
                ops.conv1x1_q8_nchw(
                    q_in.data(), q_wp.data(), q_ws.data(), q_cs.data(), q_add, q_scratch.data(), out, q_cin, q_cout, n, act);
            });
            Buffer<float> sp1_in(19), sp1_w(7 * 19);
            fill(sp1_in, scale);
            fill(sp1_w, 0.25F);
            floats("conv1x1_sp1", 7, [&](auto out) {
                ops.conv1x1_nchw(sp1_in.data(), sp1_w.data(), add, out, 19, 7, 1, act);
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

        // Bilinear NCHW resize (upsample and downsample), Add, MulChannel, GlobalAvgPool.
        const int up_w = w * 2, up_h = h * 2;
        Buffer<int> ux0(up_w), ux1(up_w), uy0(up_h), uy1(up_h);
        Buffer<float> uwx(up_w), uwy(up_h);
        auto prep_resize = [&](auto& a, auto& b, auto& t, int in_len, int out_len) {
            const float s = static_cast<float>(in_len) / static_cast<float>(out_len);
            for (int i = 0; i < out_len; ++i) {
                const float src = std::clamp((static_cast<float>(i) + 0.5F) * s - 0.5F, 0.0F, static_cast<float>(in_len - 1));
                const int f = static_cast<int>(src);
                a[i] = f;
                b[i] = std::min(f + 1, in_len - 1);
                t[i] = src - static_cast<float>(f);
            }
            freeze(a);
            freeze(b);
            freeze(t);
        };
        prep_resize(ux0, ux1, uwx, w, up_w);
        prep_resize(uy0, uy1, uwy, h, up_h);
        floats("resize_bilinear_up", 3 * up_w * up_h, [&](auto out) {
            ops.resize_bilinear_nchw(
                input.data(), out, 3, h, w, up_h, up_w, ux0.data(), ux1.data(), uwx.data(), uy0.data(), uy1.data(), uwy.data());
        });
        const int dn_w = std::max(1, w / 2), dn_h = std::max(1, h / 2);
        Buffer<int> dx0(dn_w), dx1(dn_w), dy0(dn_h), dy1(dn_h);
        Buffer<float> dwx(dn_w), dwy(dn_h);
        prep_resize(dx0, dx1, dwx, w, dn_w);
        prep_resize(dy0, dy1, dwy, h, dn_h);
        floats("resize_bilinear_dn", 3 * dn_w * dn_h, [&](auto out) {
            ops.resize_bilinear_nchw(
                input.data(), out, 3, h, w, dn_h, dn_w, dx0.data(), dx1.data(), dwx.data(), dy0.data(), dy1.data(), dwy.data());
        });

        Buffer<float> input2(n * 3);
        fill(input2, scale);
        floats("add_nchw", n * 3, [&](auto out) { ops.add_nchw(input.data(), input2.data(), out, n * 3, false); });
        floats("add_nchw_relu", n * 3, [&](auto out) { ops.add_nchw(input.data(), input2.data(), out, n * 3, true); });

        Buffer<float> ch_scale(3);
        fill(ch_scale, 2.0F);
        floats("mul_channel_nchw", n * 3, [&](auto out) { ops.mul_channel_nchw(input.data(), ch_scale.data(), out, 3, n); });
        floats("global_avg_pool", 3, [&](auto out) { ops.global_avg_pool_nchw(input.data(), out, 3, n); });

        // Guided filter coefficients, EMA, premul_blur_row, and normalize_blur_rgb.
        {
            Buffer<float> mi(n), mp(n), mip(n), mii(n);
            fill(mi, scale);
            fill(mp, scale);
            fill(mip, scale);
            fill(mii, scale);
            Buffer<float> ga(n), gb(n);
            std::fill(ga.begin(), ga.end(), nan_value);
            std::fill(gb.begin(), gb.end(), nan_value);
            const float gf_eps = 0.1F * std::max(1.0F, scale * scale);
            ops.guided_filter_coeffs(mi.data(), mp.data(), mip.data(), mii.data(), ga.data(), gb.data(), n, gf_eps);
            for (float v : ga) CHECK(std::isfinite(v));
            for (float v : gb) CHECK(std::isfinite(v));
            report("gf_a", std::span<const float>(ga.data(), n));
            report("gf_b", std::span<const float>(gb.data(), n));

            Buffer<float> ema(n), ema_a(n), ema_b(n), ema_g(n);
            const float ema_scale = std::min(scale, 2.0F);
            fill(ema_a, ema_scale);
            fill(ema_b, ema_scale);
            fill(ema_g, ema_scale);
            std::fill(ema.begin(), ema.end(), nan_value);
            ops.guided_filter_ema(ema_a.data(), ema_b.data(), ema_g.data(), ema.data(), n, false, 0.05F, 4.0F, 0.30F);
            for (float v : ema) CHECK(std::isfinite(v));
            report("gf_ema_init", std::span<const float>(ema.data(), n));
            ops.guided_filter_ema(ema_b.data(), ema_a.data(), ema_g.data(), ema.data(), n, true, 0.05F, 4.0F, 0.30F);
            for (float v : ema) CHECK(std::isfinite(v));
            report("gf_ema_step", std::span<const float>(ema.data(), n));
        }
        floats("premul_blur_row", w * 4, [&](auto out) {
            ops.premul_blur_row(
                rgb.data(), mask.data(), wx.data(), 0.37F, w, x0.data(), x1.data(), wx.data(), mv.data(), out, w, 1.15F);
        });
        {
            Buffer<float> premul(n * 4);
            for (int i = 0; i < n; ++i) {
                premul[i * 4 + 0] = (static_cast<float>(rng() % 2001) - 1000) * 0.001F * scale;
                premul[i * 4 + 1] = (static_cast<float>(rng() % 2001) - 1000) * 0.001F * scale;
                premul[i * 4 + 2] = (static_cast<float>(rng() % 2001) - 1000) * 0.001F * scale;
                premul[i * 4 + 3] = (i % 5 == 0) ? 0.0F : static_cast<float>(rng() % 1001) * 0.001F;
            }
            freeze(premul);
            floats("normalize_blur_rgb", n * 3, [&](auto out) {
                std::copy_n(input.data(), n * 3, out);
                ops.normalize_blur_rgb(premul.data(), out, n, 1e-4F, 20.0F);
            });
        }

        // Cached 2-row upsample + compositing kernels.
        {
            const int small_w = std::max(1, w / 2);
            Buffer<float> m_row(small_w), rgb_u8(small_w * 3);
            for (auto& v : m_row) v = static_cast<float>(rng() % 1001) * 0.001F;
            for (auto& v : rgb_u8) v = static_cast<float>(rng() % 2551) * 0.1F;
            freeze(m_row);
            freeze(rgb_u8);
            Buffer<int> ux(w), ux2(w);
            Buffer<float> uwx(w);
            for (int i = 0; i < w; ++i) {
                const float pos = std::clamp(
                    (static_cast<float>(i) + 0.5F) * static_cast<float>(small_w) / static_cast<float>(w) - 0.5F,
                    0.0F,
                    static_cast<float>(small_w - 1));
                const int f = static_cast<int>(pos);
                ux[i] = f;
                ux2[i] = std::min(f + 1, small_w - 1);
                uwx[i] = pos - static_cast<float>(f);
            }
            freeze(ux);
            freeze(ux2);
            freeze(uwx);

            Buffer<int16_t> m_q0(w), m_q1(w);
            ops.upsample_mask_row_q15(m_row.data(), small_w, ux.data(), ux2.data(), uwx.data(), w, m_q0.data());
            for (int i = 0; i < w; ++i) m_q1[i] = static_cast<int16_t>(32767 - m_q0[i]);
            freeze(m_q0);
            freeze(m_q1);
            floats("upsample_mask_q15", w, [&](auto out) {
                for (int i = 0; i < w; ++i) out[i] = static_cast<float>(m_q0[i]) / 32767.0F;
            });

            Buffer<uint8_t> bg_up0(w * 4), bg_up1(w * 4);
            std::fill(bg_up0.begin(), bg_up0.end(), 0xa5);
            ops.upsample_rgb_row_u8(rgb_u8.data(), small_w, ux.data(), ux2.data(), uwx.data(), w, bg_up0.data());
            check_image({bg_up0.data(), static_cast<size_t>(w * 4)}, w);
            report("upsample_rgb_u8", std::span<const uint8_t>(bg_up0.data(), static_cast<size_t>(w * 4)));
            for (int i = 0; i < w * 4; ++i) bg_up1[i] = (i % 4 == 3) ? 255 : static_cast<uint8_t>(255 - bg_up0[i]);
            freeze(bg_up0);
            freeze(bg_up1);

            Buffer<uint8_t> out_blur(w * 4), out_rep(w * 4);
            std::fill(out_blur.begin(), out_blur.end(), 0xa5);
            std::fill(out_rep.begin(), out_rep.end(), 0xa5);
            ops.composite_cached_blur_row(bgra.data() + (h - 1) * stride,
                                          out_blur.data(),
                                          w,
                                          m_q0.data(),
                                          m_q1.data(),
                                          0.37F,
                                          bg_up0.data(),
                                          bg_up1.data(),
                                          0.61F);
            check_image({out_blur.data(), static_cast<size_t>(w * 4)}, w);
            report("cached_blur_row", std::span<const uint8_t>(out_blur.data(), static_cast<size_t>(w * 4)));

            ops.composite_cached_replace_row(
                bgra.data() + (h - 1) * stride, bg_up0.data(), out_rep.data(), w, m_q0.data(), m_q1.data(), 0.37F);
            check_image({out_rep.data(), static_cast<size_t>(w * 4)}, w);
            report("cached_replace_row", std::span<const uint8_t>(out_rep.data(), static_cast<size_t>(w * 4)));

            // Full-res guided row upsampling + Q15 mask evaluation.
            Buffer<float> ga0(w), ga1(w), gb0(w), gb1(w);
            floats("upsample_f32_row", w, [&](auto out) {
                ops.upsample_f32_row(m_row.data(), small_w, ux.data(), ux2.data(), uwx.data(), w, out);
            });
            for (int i = 0; i < w; ++i) {
                ga0[i] = (i % 3 == 0) ? 0.0F : 0.4F;
                ga1[i] = (i % 3 == 0) ? 0.0F : 0.6F;
                gb0[i] = static_cast<float>(i % 7) * 0.12F;
                gb1[i] = static_cast<float>((i + 2) % 7) * 0.12F;
            }
            freeze(ga0);
            freeze(ga1);
            freeze(gb0);
            freeze(gb1);
            Buffer<int16_t> gq(w);
            ops.eval_guided_mask_row_q15(
                bgra.data() + (h - 1) * stride, ga0.data(), ga1.data(), gb0.data(), gb1.data(), 0.37F, w, gq.data());
            std::vector<float> gq_f(static_cast<size_t>(w));
            for (int i = 0; i < w; ++i) gq_f[static_cast<size_t>(i)] = static_cast<float>(gq[i]) / 32767.0F;
            report("eval_guided_mask_q15", std::span<const float>(gq_f.data(), static_cast<size_t>(w)));
        }
    }
} // namespace test
