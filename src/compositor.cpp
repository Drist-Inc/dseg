#include "dseg/compositor.hpp"

#include "dseg/effects_simd.hpp"
#include "dseg/segmenter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <vector>

namespace dseg {
    namespace {
        constexpr int kBlurDimension = 320;
        constexpr size_t kRgbChannels = 3;
        constexpr size_t kRgbaChannels = 4;
        constexpr int kMaskW = Segmenter::kMaskWidth;
        constexpr int kMaskH = Segmenter::kMaskHeight;
        constexpr size_t kMaskPixels = Segmenter::kMaskPixels;

        // Fast Guided Filter parameters (at 256x144 luma guide in [0, 1]).
        constexpr int kGuidedRadius = 2;
        constexpr float kGuidedEps = 2e-4F;

        // Motion-aware temporal EMA parameters: strong anti-flicker on small jitter,
        // instant snap (beta = 1.0) on large motion to prevent ghosting.
        constexpr float kEmaDeltaLow = 0.05F;
        constexpr float kEmaDeltaSpan = 0.25F;
        constexpr float kEmaBetaMin = 0.30F;

        // Normalized-convolution background-only blur suppression & fallback parameters.
        constexpr float kBgMaskSuppress = 1.15F;
        constexpr float kBgWeightMin = 1e-4F;
        constexpr float kBgFallbackBlend = 0.05F;

        struct Coordinate {
            int first;
            int second;
            float weight;
        };

        struct AxisSoA {
            std::vector<int> first;
            std::vector<int> second;
            std::vector<float> weight;

            void resize(size_t count) {
                first.resize(count);
                second.resize(count);
                weight.resize(count);
            }
        };

        template<class View>
        std::expected<size_t, std::string> validate(View image) {
            if (image.width <= 0 || image.height <= 0 || image.stride <= 0)
                return std::unexpected("Camera effects require positive image dimensions and stride");
            if (static_cast<size_t>(image.width) > std::numeric_limits<size_t>::max() / 4)
                return std::unexpected("Camera effects RGBA row size overflows its buffer size");
            const size_t row = static_cast<size_t>(image.width) * 4;
            const size_t stride = static_cast<size_t>(image.stride);
            const size_t height = static_cast<size_t>(image.height);
            if (row > stride)
                return std::unexpected("Camera effects image stride is smaller than its RGBA row");
            if (height - 1 > (std::numeric_limits<size_t>::max() - row) / stride)
                return std::unexpected("Camera effects image dimensions overflow its buffer size");
            if ((height - 1) * stride + row > image.pixels.size())
                return std::unexpected("Camera effects image buffer is smaller than its dimensions");
            if (height > std::numeric_limits<size_t>::max() / row)
                return std::unexpected("Camera effects output dimensions overflow its buffer size");
            return row * height;
        }

        Coordinate coordinate(double position, int length) {
            const double clamped = std::clamp(position, 0.0, static_cast<double>(length - 1));
            const int first = static_cast<int>(clamped);
            return {first, std::min(first + 1, length - 1), static_cast<float>(clamped - first)};
        }

        void prepare_axis_soa(AxisSoA& axis, int src_len, int dst_len) {
            axis.resize(static_cast<size_t>(dst_len));
            for (int i = 0; i < dst_len; ++i) {
                const auto c = coordinate((i + 0.5) * src_len / dst_len - 0.5, src_len);
                axis.first[static_cast<size_t>(i)] = c.first;
                axis.second[static_cast<size_t>(i)] = c.second;
                axis.weight[static_cast<size_t>(i)] = c.weight;
            }
        }

        inline uint8_t float_to_u8(float v) noexcept {
            return static_cast<uint8_t>(std::clamp(v, 0.0F, 255.0F) + 0.5F);
        }

        // Portable IEEE-754 float32 -> binary16 (round-to-nearest-even), clamping non-finite to 0
        // and finite extremes to +-65504 so GPU shaders never observe Inf/NaN guided coefficients.
        inline uint16_t float_to_f16(float value) noexcept {
            if (!std::isfinite(value))
                return 0;
            constexpr float kMaxF16 = 65504.0F;
            const float clamped = std::clamp(value, -kMaxF16, kMaxF16);
            const uint32_t bits = std::bit_cast<uint32_t>(clamped);
            const uint32_t sign = (bits >> 16) & 0x8000u;
            const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            uint32_t mant = bits & 0x007FFFFFu;

            if (exp < -25)
                return static_cast<uint16_t>(sign);
            if (exp < -14) {
                // Subnormal binary16.
                const uint32_t shift = static_cast<uint32_t>(-14 - exp);
                const uint32_t full = mant | 0x00800000u;
                const uint32_t round_bit = 1u << (shift + 12u);
                uint32_t sub = full >> (shift + 13u);
                const uint32_t rem = full & ((round_bit << 1u) - 1u);
                if (rem > round_bit || (rem == round_bit && (sub & 1u) != 0u))
                    ++sub;
                return static_cast<uint16_t>(sign | sub);
            }

            // Normal binary16.
            uint32_t half_exp = static_cast<uint32_t>(exp + 15);
            const uint32_t round_bits = mant & 0x1FFFu;
            mant >>= 13;
            if (round_bits > 0x1000u || (round_bits == 0x1000u && (mant & 1u) != 0u)) {
                ++mant;
                if (mant == 0x400u) {
                    mant = 0;
                    ++half_exp;
                }
            }
            if (half_exp >= 31u)
                return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (half_exp << 10) | mant);
        }
    } // namespace

    struct Compositor::Impl {
        std::expected<void, std::string> process_into(RgbaView foreground,
                                                      std::span<const float> mask,
                                                      std::optional<RgbaView> background,
                                                      RgbaMutView dst);
        std::expected<std::span<const uint8_t>, std::string>
        process(RgbaView foreground, std::span<const float> mask, std::optional<RgbaView> background);
        void refine_mask_internal(RgbaView guide,
                                  std::span<const float> raw_mask,
                                  bool is_replace,
                                  const detail::EffectsOps& ops);
        void prepare_blur(RgbaView foreground, const float* refined_mask, const detail::EffectsOps& ops);
        void run_normalized_blur(const float* src_rgb,
                                 const float* refined_mask,
                                 int w,
                                 int h,
                                 const detail::EffectsOps& ops);

        std::vector<uint8_t> output;
        std::vector<uint8_t> small_blur_rgba;

        // Normalized-convolution blur buffers
        std::vector<float> blurred;
        std::vector<float> scratch_rgb;
        std::vector<float> col_sum_rgb;
        std::vector<float> premul_a;
        std::vector<float> premul_b;
        std::vector<float> col_sum_rgba;

        // Guided filter & temporal EMA buffers (fixed 256x144)
        std::array<float, kMaskPixels> guide_luma{};
        std::array<float, kMaskPixels> clamped_mask{};
        std::array<float, kMaskPixels> gf_scratch{};
        std::array<float, kMaskPixels> gf_mean_i{};
        std::array<float, kMaskPixels> gf_mean_p{};
        std::array<float, kMaskPixels> gf_prod{};
        std::array<float, kMaskPixels> gf_mean_ip{};
        std::array<float, kMaskPixels> gf_mean_ii{};
        std::array<float, kMaskPixels> gf_a{};
        std::array<float, kMaskPixels> gf_b{};
        std::array<float, kMaskPixels> gf_mean_a{};
        std::array<float, kMaskPixels> gf_mean_b{};
        std::array<float, kMaskW> gf_col_sum{};
        std::array<float, kMaskPixels> ema_mask{};
        std::array<float, kMaskPixels> ema_a{};
        std::array<float, kMaskPixels> ema_b{};

        std::array<float, kMaskW> mask_vrow{};
        std::vector<float> bg_r;
        std::vector<float> bg_g;
        std::vector<float> bg_b;
        std::vector<int16_t> mask_up0;
        std::vector<int16_t> mask_up1;
        std::vector<float> a_up0;
        std::vector<float> a_up1;
        std::vector<float> b_up0;
        std::vector<float> b_up1;
        std::vector<uint8_t> bg_up0;
        std::vector<uint8_t> bg_up1;

        AxisSoA guide_x;
        AxisSoA guide_y;
        AxisSoA mask_columns;
        AxisSoA background_columns;
        AxisSoA blur_x;
        AxisSoA blur_y;
        AxisSoA blur_mask_x;
        AxisSoA blur_mask_y;

        int blur_width = 0;
        int blur_height = 0;
        int cached_fg_w = 0;
        int cached_fg_h = 0;
        int cached_bg_w = 0;
        int cached_bg_h = 0;
        int cached_blur_fg_w = 0;
        int cached_blur_fg_h = 0;
        int cached_blur_mask_w = 0;
        int cached_blur_mask_h = 0;
        int cached_guide_w = 0;
        int cached_guide_h = 0;

        bool has_ema = false;
        int ema_fg_w = 0;
        int ema_fg_h = 0;
        bool ema_was_replace = false;
    };

    void Compositor::Impl::refine_mask_internal(RgbaView guide,
                                                std::span<const float> raw_mask,
                                                bool is_replace,
                                                const detail::EffectsOps& ops) {
        if (cached_guide_w != guide.width || cached_guide_h != guide.height) {
            prepare_axis_soa(guide_x, guide.width, kMaskW);
            prepare_axis_soa(guide_y, guide.height, kMaskH);
            cached_guide_w = guide.width;
            cached_guide_h = guide.height;
        }

        ops.downsample_rgba_to_luma(guide.pixels.data(),
                                    guide.stride,
                                    guide_x.first.data(),
                                    guide_x.second.data(),
                                    guide_x.weight.data(),
                                    kMaskW,
                                    guide_y.first.data(),
                                    guide_y.second.data(),
                                    guide_y.weight.data(),
                                    kMaskH,
                                    guide_luma.data());

        for (size_t i = 0; i < kMaskPixels; ++i) clamped_mask[i] = std::clamp(raw_mask[i], 0.0F, 1.0F);

        ops.box_filter_1ch(guide_luma.data(),
                           gf_scratch.data(),
                           gf_mean_i.data(),
                           gf_col_sum.data(),
                           kMaskW,
                           kMaskH,
                           kGuidedRadius);
        ops.box_filter_1ch(clamped_mask.data(),
                           gf_scratch.data(),
                           gf_mean_p.data(),
                           gf_col_sum.data(),
                           kMaskW,
                           kMaskH,
                           kGuidedRadius);

        for (size_t i = 0; i < kMaskPixels; ++i) gf_prod[i] = guide_luma[i] * clamped_mask[i];
        ops.box_filter_1ch(gf_prod.data(),
                           gf_scratch.data(),
                           gf_mean_ip.data(),
                           gf_col_sum.data(),
                           kMaskW,
                           kMaskH,
                           kGuidedRadius);

        for (size_t i = 0; i < kMaskPixels; ++i) gf_prod[i] = guide_luma[i] * guide_luma[i];
        ops.box_filter_1ch(gf_prod.data(),
                           gf_scratch.data(),
                           gf_mean_ii.data(),
                           gf_col_sum.data(),
                           kMaskW,
                           kMaskH,
                           kGuidedRadius);

        ops.guided_filter_coeffs(gf_mean_i.data(),
                                 gf_mean_p.data(),
                                 gf_mean_ip.data(),
                                 gf_mean_ii.data(),
                                 gf_a.data(),
                                 gf_b.data(),
                                 kMaskPixels,
                                 kGuidedEps);

        ops.box_filter_1ch(gf_a.data(),
                           gf_scratch.data(),
                           gf_mean_a.data(),
                           gf_col_sum.data(),
                           kMaskW,
                           kMaskH,
                           kGuidedRadius);
        ops.box_filter_1ch(gf_b.data(),
                           gf_scratch.data(),
                           gf_mean_b.data(),
                           gf_col_sum.data(),
                           kMaskW,
                           kMaskH,
                           kGuidedRadius);

        if (ema_fg_w != guide.width || ema_fg_h != guide.height || ema_was_replace != is_replace) {
            has_ema = false;
            ema_fg_w = guide.width;
            ema_fg_h = guide.height;
            ema_was_replace = is_replace;
        }

        constexpr float kInvSpan = 1.0F / kEmaDeltaSpan;
        if (!has_ema) {
            ema_a = gf_mean_a;
            ema_b = gf_mean_b;
        } else {
            for (size_t i = 0; i < kMaskPixels; ++i) {
                const float cur = std::clamp(gf_mean_a[i] * guide_luma[i] + gf_mean_b[i], 0.0F, 1.0F);
                const float delta = std::abs(cur - ema_mask[i]);
                const float t = std::clamp((delta - kEmaDeltaLow) * kInvSpan, 0.0F, 1.0F);
                const float beta = kEmaBetaMin + (1.0F - kEmaBetaMin) * t * t;
                ema_a[i] = beta >= 1.0F ? gf_mean_a[i] : ema_a[i] + beta * (gf_mean_a[i] - ema_a[i]);
                ema_b[i] = beta >= 1.0F ? gf_mean_b[i] : ema_b[i] + beta * (gf_mean_b[i] - ema_b[i]);
            }
        }
        ops.guided_filter_ema(gf_mean_a.data(),
                              gf_mean_b.data(),
                              guide_luma.data(),
                              ema_mask.data(),
                              kMaskPixels,
                              has_ema,
                              kEmaDeltaLow,
                              kInvSpan,
                              kEmaBetaMin);
        has_ema = true;
    }

    void Compositor::Impl::run_normalized_blur(const float* src_rgb,
                                               const float* refined_mask,
                                               int w,
                                               int h,
                                               const detail::EffectsOps& ops) {
        const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
        premul_a.resize(pixels * kRgbaChannels);
        premul_b.resize(pixels * kRgbaChannels);
        col_sum_rgba.resize(static_cast<size_t>(w) * kRgbaChannels);
        scratch_rgb.resize(pixels * kRgbChannels);
        col_sum_rgb.resize(static_cast<size_t>(w) * kRgbChannels);

        if (cached_blur_mask_w != w || cached_blur_mask_h != h) {
            prepare_axis_soa(blur_mask_x, kMaskW, w);
            prepare_axis_soa(blur_mask_y, kMaskH, h);
            cached_blur_mask_w = w;
            cached_blur_mask_h = h;
        }

        for (int y = 0; y < h; ++y) {
            const float* mr0 = refined_mask + static_cast<size_t>(blur_mask_y.first[static_cast<size_t>(y)]) * kMaskW;
            const float* mr1 = refined_mask + static_cast<size_t>(blur_mask_y.second[static_cast<size_t>(y)]) * kMaskW;
            const float mwy = blur_mask_y.weight[static_cast<size_t>(y)];
            const size_t row_px = static_cast<size_t>(y) * static_cast<size_t>(w);
            ops.premul_blur_row(src_rgb + row_px * kRgbChannels,
                                mr0,
                                mr1,
                                mwy,
                                kMaskW,
                                blur_mask_x.first.data(),
                                blur_mask_x.second.data(),
                                blur_mask_x.weight.data(),
                                mask_vrow.data(),
                                premul_a.data() + row_px * kRgbaChannels,
                                w,
                                kBgMaskSuppress);
        }

        const int radius = std::clamp(std::min(w, h) / 24, 2, 10);
        for (int pass = 0; pass < 3; ++pass) {
            ops.horizontal_blur_rgba(premul_a.data(), premul_b.data(), w, h, radius);
            ops.vertical_blur_rgba(premul_b.data(), premul_a.data(), col_sum_rgba.data(), w, h, radius);
            ops.horizontal_blur_rgb(blurred.data(), scratch_rgb.data(), w, h, radius);
            ops.vertical_blur_rgb(scratch_rgb.data(), blurred.data(), col_sum_rgb.data(), w, h, radius);
        }

        constexpr float kInvBlend = 1.0F / kBgFallbackBlend;
        ops.normalize_blur_rgb(premul_a.data(), blurred.data(), pixels, kBgWeightMin, kInvBlend);
    }

    void Compositor::Impl::prepare_blur(RgbaView foreground, const float* refined_mask, const detail::EffectsOps& ops) {
        const int longest = std::max(foreground.width, foreground.height);
        blur_width = longest <= kBlurDimension
                         ? foreground.width
                         : static_cast<int>(static_cast<int64_t>(foreground.width) * kBlurDimension / longest);
        blur_height = longest <= kBlurDimension
                          ? foreground.height
                          : static_cast<int>(static_cast<int64_t>(foreground.height) * kBlurDimension / longest);
        blur_width = std::max(1, blur_width);
        blur_height = std::max(1, blur_height);
        const size_t elements = static_cast<size_t>(blur_width) * static_cast<size_t>(blur_height) * kRgbChannels;
        blurred.resize(elements);

        if (cached_blur_fg_w != foreground.width || cached_blur_fg_h != foreground.height) {
            prepare_axis_soa(blur_x, foreground.width, blur_width);
            prepare_axis_soa(blur_y, foreground.height, blur_height);
            cached_blur_fg_w = foreground.width;
            cached_blur_fg_h = foreground.height;
        }

        ops.downsample_rgba_to_rgb(foreground.pixels.data(),
                                   foreground.stride,
                                   blur_x.first.data(),
                                   blur_x.second.data(),
                                   blur_x.weight.data(),
                                   blur_width,
                                   blur_y.first.data(),
                                   blur_y.second.data(),
                                   blur_y.weight.data(),
                                   blur_height,
                                   blurred.data());

        run_normalized_blur(blurred.data(), refined_mask, blur_width, blur_height, ops);
    }

    std::expected<void, std::string> Compositor::Impl::process_into(RgbaView foreground,
                                                                    std::span<const float> mask,
                                                                    std::optional<RgbaView> background,
                                                                    RgbaMutView dst) {
        const auto size = validate(foreground);
        if (!size)
            return std::unexpected(size.error());
        const auto dst_size = validate(dst);
        if (!dst_size)
            return std::unexpected(dst_size.error());
        if (dst.width != foreground.width || dst.height != foreground.height)
            return std::unexpected("Camera effects output dimensions must match foreground dimensions");
        if (mask.size() != kMaskPixels)
            return std::unexpected("Camera effects require a 256x144 segmentation mask");
        const auto& ops = detail::get_effects_ops();
        if (!ops.all_finite(mask.data(), mask.size()))
            return std::unexpected("Camera effects segmentation mask contains non-finite values");
        if (background) {
            const auto background_size = validate(*background);
            if (!background_size)
                return std::unexpected(background_size.error());
        }

        refine_mask_internal(foreground, mask, background.has_value(), ops);
        if (!background)
            prepare_blur(foreground, ema_mask.data(), ops);

        const int background_width = background ? background->width : blur_width;
        const int background_height = background ? background->height : blur_height;
        const double background_scale = std::max(static_cast<double>(foreground.width) / background_width,
                                                 static_cast<double>(foreground.height) / background_height);
        const double crop_x = (background_width - foreground.width / background_scale) / 2;
        const double crop_y = (background_height - foreground.height / background_scale) / 2;

        if (cached_fg_w != foreground.width || cached_fg_h != foreground.height || cached_bg_w != background_width ||
            cached_bg_h != background_height) {
            mask_columns.resize(static_cast<size_t>(foreground.width));
            background_columns.resize(static_cast<size_t>(foreground.width));
            bg_r.resize(static_cast<size_t>(background_width));
            bg_g.resize(static_cast<size_t>(background_width));
            bg_b.resize(static_cast<size_t>(background_width));
            mask_up0.resize(static_cast<size_t>(foreground.width));
            mask_up1.resize(static_cast<size_t>(foreground.width));
            bg_up0.resize(static_cast<size_t>(foreground.width) * kRgbaChannels);
            bg_up1.resize(static_cast<size_t>(foreground.width) * kRgbaChannels);
            a_up0.resize(static_cast<size_t>(foreground.width));
            a_up1.resize(static_cast<size_t>(foreground.width));
            b_up0.resize(static_cast<size_t>(foreground.width));
            b_up1.resize(static_cast<size_t>(foreground.width));
            for (int x = 0; x < foreground.width; ++x) {
                const auto mc = coordinate((x + 0.5) * kMaskW / foreground.width - 0.5, kMaskW);
                mask_columns.first[static_cast<size_t>(x)] = mc.first;
                mask_columns.second[static_cast<size_t>(x)] = mc.second;
                mask_columns.weight[static_cast<size_t>(x)] = mc.weight;
                const auto bc = coordinate(crop_x + (x + 0.5) / background_scale - 0.5, background_width);
                background_columns.first[static_cast<size_t>(x)] = bc.first;
                background_columns.second[static_cast<size_t>(x)] = bc.second;
                background_columns.weight[static_cast<size_t>(x)] = bc.weight;
            }
            cached_fg_w = foreground.width;
            cached_fg_h = foreground.height;
            cached_bg_w = background_width;
            cached_bg_h = background_height;
        }

        const bool is_identity_replace =
            background.has_value() && background->width == foreground.width && background->height == foreground.height;

        if (!background || is_identity_replace) {
            int cached_my0 = -1, cached_my1 = -1;
            int cached_by0 = -1, cached_by1 = -1;
            struct GuidedPair {
                const float* a0;
                const float* a1;
                const float* b0;
                const float* b1;
            };
            auto get_guided_pair = [&](int r0, int r1) -> GuidedPair {
                if (r0 == cached_my1 && r0 != cached_my0) {
                    std::swap(a_up0, a_up1);
                    std::swap(b_up0, b_up1);
                    std::swap(cached_my0, cached_my1);
                }
                if (cached_my0 != r0) {
                    ops.upsample_f32_row(ema_a.data() + static_cast<size_t>(r0) * kMaskW,
                                         kMaskW,
                                         mask_columns.first.data(),
                                         mask_columns.second.data(),
                                         mask_columns.weight.data(),
                                         foreground.width,
                                         a_up0.data());
                    ops.upsample_f32_row(ema_b.data() + static_cast<size_t>(r0) * kMaskW,
                                         kMaskW,
                                         mask_columns.first.data(),
                                         mask_columns.second.data(),
                                         mask_columns.weight.data(),
                                         foreground.width,
                                         b_up0.data());
                    cached_my0 = r0;
                }
                if (r1 == r0)
                    return {a_up0.data(), a_up0.data(), b_up0.data(), b_up0.data()};
                if (cached_my1 != r1) {
                    ops.upsample_f32_row(ema_a.data() + static_cast<size_t>(r1) * kMaskW,
                                         kMaskW,
                                         mask_columns.first.data(),
                                         mask_columns.second.data(),
                                         mask_columns.weight.data(),
                                         foreground.width,
                                         a_up1.data());
                    ops.upsample_f32_row(ema_b.data() + static_cast<size_t>(r1) * kMaskW,
                                         kMaskW,
                                         mask_columns.first.data(),
                                         mask_columns.second.data(),
                                         mask_columns.weight.data(),
                                         foreground.width,
                                         b_up1.data());
                    cached_my1 = r1;
                }
                return {a_up0.data(), a_up1.data(), b_up0.data(), b_up1.data()};
            };

            if (is_identity_replace) {
                for (int y = 0; y < foreground.height; ++y) {
                    const auto mask_y = coordinate((y + 0.5) * kMaskH / foreground.height - 0.5, kMaskH);
                    const auto gp = get_guided_pair(mask_y.first, mask_y.second);
                    const auto* source_row = foreground.pixels.data() + static_cast<size_t>(y) * foreground.stride;
                    const auto* bg_row = background->pixels.data() + static_cast<size_t>(y) * background->stride;
                    auto* target_row = dst.pixels.data() + static_cast<size_t>(y) * static_cast<size_t>(dst.stride);
                    ops.eval_guided_mask_row_q15(
                        source_row, gp.a0, gp.a1, gp.b0, gp.b1, mask_y.weight, foreground.width, mask_up0.data());
                    ops.composite_cached_replace_row(
                        source_row, bg_row, target_row, foreground.width, mask_up0.data(), mask_up0.data(), 0.0F);
                }
            } else {
                const size_t blur_row_floats = static_cast<size_t>(blur_width) * kRgbChannels;
                auto get_bg_pair = [&](int r0, int r1) -> std::pair<const uint8_t*, const uint8_t*> {
                    if (r0 == cached_by1 && r0 != cached_by0) {
                        std::swap(bg_up0, bg_up1);
                        std::swap(cached_by0, cached_by1);
                    }
                    if (cached_by0 != r0) {
                        ops.upsample_rgb_row_u8(blurred.data() + static_cast<size_t>(r0) * blur_row_floats,
                                                blur_width,
                                                background_columns.first.data(),
                                                background_columns.second.data(),
                                                background_columns.weight.data(),
                                                foreground.width,
                                                bg_up0.data());
                        cached_by0 = r0;
                    }
                    if (r1 == r0)
                        return {bg_up0.data(), bg_up0.data()};
                    if (cached_by1 != r1) {
                        ops.upsample_rgb_row_u8(blurred.data() + static_cast<size_t>(r1) * blur_row_floats,
                                                blur_width,
                                                background_columns.first.data(),
                                                background_columns.second.data(),
                                                background_columns.weight.data(),
                                                foreground.width,
                                                bg_up1.data());
                        cached_by1 = r1;
                    }
                    return {bg_up0.data(), bg_up1.data()};
                };

                for (int y = 0; y < foreground.height; ++y) {
                    const auto mask_y = coordinate((y + 0.5) * kMaskH / foreground.height - 0.5, kMaskH);
                    const auto background_y =
                        coordinate(crop_y + (y + 0.5) / background_scale - 0.5, background_height);
                    const auto gp = get_guided_pair(mask_y.first, mask_y.second);
                    const auto [b0, b1] = get_bg_pair(background_y.first, background_y.second);
                    const auto* source_row = foreground.pixels.data() + static_cast<size_t>(y) * foreground.stride;
                    auto* target_row = dst.pixels.data() + static_cast<size_t>(y) * static_cast<size_t>(dst.stride);
                    ops.eval_guided_mask_row_q15(
                        source_row, gp.a0, gp.a1, gp.b0, gp.b1, mask_y.weight, foreground.width, mask_up0.data());
                    ops.composite_cached_blur_row(source_row,
                                                  target_row,
                                                  foreground.width,
                                                  mask_up0.data(),
                                                  mask_up0.data(),
                                                  0.0F,
                                                  b0,
                                                  b1,
                                                  background_y.weight);
                }
            }
            return {};
        }

        for (int y = 0; y < foreground.height; ++y) {
            const auto mask_y = coordinate((y + 0.5) * kMaskH / foreground.height - 0.5, kMaskH);
            const auto background_y = coordinate(crop_y + (y + 0.5) / background_scale - 0.5, background_height);
            const auto* source_row = foreground.pixels.data() + static_cast<size_t>(y) * foreground.stride;
            auto* target_row = dst.pixels.data() + static_cast<size_t>(y) * static_cast<size_t>(dst.stride);
            const float* mask_row0 = ema_mask.data() + static_cast<size_t>(mask_y.first) * kMaskW;
            const float* mask_row1 = ema_mask.data() + static_cast<size_t>(mask_y.second) * kMaskW;

            const auto* bg_row0 =
                background->pixels.data() + static_cast<size_t>(background_y.first) * background->stride;
            const auto* bg_row1 =
                background->pixels.data() + static_cast<size_t>(background_y.second) * background->stride;
            ops.composite_row_from_rgba(source_row,
                                        target_row,
                                        foreground.width,
                                        mask_row0,
                                        mask_row1,
                                        mask_y.weight,
                                        kMaskW,
                                        mask_columns.first.data(),
                                        mask_columns.second.data(),
                                        mask_columns.weight.data(),
                                        mask_vrow.data(),
                                        bg_row0,
                                        bg_row1,
                                        background_y.weight,
                                        background_width,
                                        background_columns.first.data(),
                                        background_columns.second.data(),
                                        background_columns.weight.data(),
                                        bg_r.data(),
                                        bg_g.data(),
                                        bg_b.data());
        }
        return {};
    }

    std::expected<std::span<const uint8_t>, std::string>
    Compositor::Impl::process(RgbaView foreground, std::span<const float> mask, std::optional<RgbaView> background) {
        const auto size = validate(foreground);
        if (!size)
            return std::unexpected(size.error());
        output.resize(*size);
        const RgbaMutView dst{output, foreground.width, foreground.height, foreground.width * 4};
        if (auto rc = process_into(foreground, mask, background, dst); !rc)
            return std::unexpected(std::move(rc.error()));
        return std::span<const uint8_t>(output);
    }

    Compositor::Compositor()
        : impl_(std::make_unique<Impl>()) {}

    Compositor::~Compositor() = default;

    void Compositor::reset() noexcept {
        impl_->has_ema = false;
        impl_->ema_fg_w = 0;
        impl_->ema_fg_h = 0;
    }

    std::expected<std::span<const float>, std::string>
    Compositor::refine_mask(RgbaView guide, std::span<const float> mask, bool is_replace) {
        const auto size = validate(guide);
        if (!size)
            return std::unexpected(size.error());
        if (mask.size() != kMaskPixels)
            return std::unexpected("Camera effects require a 256x144 segmentation mask");
        const auto& ops = detail::get_effects_ops();
        if (!ops.all_finite(mask.data(), mask.size()))
            return std::unexpected("Camera effects segmentation mask contains non-finite values");
        impl_->refine_mask_internal(guide, mask, is_replace, ops);
        return std::span<const float>(impl_->ema_mask);
    }

    std::expected<std::span<const uint8_t>, std::string>
    Compositor::blur_background_rgba(RgbaView small_rgba, std::span<const float> refined_mask) {
        const auto size = validate(small_rgba);
        if (!size)
            return std::unexpected(size.error());
        if (small_rgba.width > kBlurDimension || small_rgba.height > kBlurDimension)
            return std::unexpected("Camera effects small blur image exceeds 320px side limit");
        if (refined_mask.size() != kMaskPixels)
            return std::unexpected("Camera effects require a 256x144 segmentation mask");
        const auto& ops = detail::get_effects_ops();
        if (!ops.all_finite(refined_mask.data(), refined_mask.size()))
            return std::unexpected("Camera effects segmentation mask contains non-finite values");

#if defined(__cpp_exceptions)
        try {
#endif
            const int w = small_rgba.width;
            const int h = small_rgba.height;
            const size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
            impl_->blurred.resize(pixels * kRgbChannels);
            for (int y = 0; y < h; ++y) {
                const uint8_t* src = small_rgba.pixels.data() + static_cast<size_t>(y) * small_rgba.stride;
                float* dst = impl_->blurred.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * kRgbChannels;
                for (int x = 0; x < w; ++x) {
                    dst[static_cast<size_t>(x) * 3 + 0] = static_cast<float>(src[static_cast<size_t>(x) * 4 + 0]);
                    dst[static_cast<size_t>(x) * 3 + 1] = static_cast<float>(src[static_cast<size_t>(x) * 4 + 1]);
                    dst[static_cast<size_t>(x) * 3 + 2] = static_cast<float>(src[static_cast<size_t>(x) * 4 + 2]);
                }
            }
            // Clamp before interpolation so opposite finite extremes cannot overflow.
            std::ranges::transform(refined_mask, impl_->clamped_mask.begin(), [](float m) {
                return std::clamp(m, 0.0F, 1.0F);
            });
            impl_->run_normalized_blur(impl_->blurred.data(), impl_->clamped_mask.data(), w, h, ops);
            impl_->small_blur_rgba.resize(pixels * 4);
            for (size_t i = 0; i < pixels; ++i) {
                impl_->small_blur_rgba[i * 4 + 0] = float_to_u8(impl_->blurred[i * 3 + 0]);
                impl_->small_blur_rgba[i * 4 + 1] = float_to_u8(impl_->blurred[i * 3 + 1]);
                impl_->small_blur_rgba[i * 4 + 2] = float_to_u8(impl_->blurred[i * 3 + 2]);
                impl_->small_blur_rgba[i * 4 + 3] = 255;
            }
            return std::span<const uint8_t>(impl_->small_blur_rgba);
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera effects blur buffers");
        } catch (const std::length_error&) {
            return std::unexpected("Camera effects blur image exceeds the supported buffer size");
        }
#endif
    }

    std::expected<GuidedCoeffsView, std::string>
    Compositor::compute_guided_coeffs(RgbaView guide, std::span<const float> mask, bool is_replace) {
        const auto size = validate(guide);
        if (!size)
            return std::unexpected(size.error());
        if (mask.size() != kMaskPixels)
            return std::unexpected("Camera effects require a 256x144 segmentation mask");
        const auto& ops = detail::get_effects_ops();
        if (!ops.all_finite(mask.data(), mask.size()))
            return std::unexpected("Camera effects segmentation mask contains non-finite values");
        impl_->refine_mask_internal(guide, mask, is_replace, ops);
        return GuidedCoeffsView{impl_->ema_a, impl_->ema_b, kMaskW, kMaskH};
    }

    GuidedCoeffsView Compositor::last_guided_coeffs() const noexcept {
        return GuidedCoeffsView{impl_->ema_a, impl_->ema_b, kMaskW, kMaskH};
    }

    std::expected<void, std::string> Compositor::pack_guided_coeffs_rg16f(GuidedCoeffsView coeffs,
                                                                          std::span<uint16_t> dst_rg16f) noexcept {
        if (coeffs.width != kMaskW || coeffs.height != kMaskH || coeffs.a.size() != kMaskPixels ||
            coeffs.b.size() != kMaskPixels) {
            return std::unexpected("Guided filter coefficients must be 256x144");
        }
        if (dst_rg16f.size() < kGuidedCoeffsRg16fElements)
            return std::unexpected("RG16F destination buffer is too small for 256x144 guided coefficients");
        for (size_t i = 0; i < kMaskPixels; ++i) {
            dst_rg16f[i * 2 + 0] = float_to_f16(coeffs.a[i]);
            dst_rg16f[i * 2 + 1] = float_to_f16(coeffs.b[i]);
        }
        return {};
    }

    std::expected<void, std::string> Compositor::pack_guided_coeffs_r16f_planes(GuidedCoeffsView coeffs,
                                                                                std::span<uint16_t> dst_a_r16f,
                                                                                std::span<uint16_t> dst_b_r16f) noexcept {
        if (coeffs.width != kMaskW || coeffs.height != kMaskH || coeffs.a.size() != kMaskPixels ||
            coeffs.b.size() != kMaskPixels) {
            return std::unexpected("Guided filter coefficients must be 256x144");
        }
        if (dst_a_r16f.size() < kGuidedCoeffPlaneElements || dst_b_r16f.size() < kGuidedCoeffPlaneElements)
            return std::unexpected("R16F destination planes are too small for 256x144 guided coefficients");
        for (size_t i = 0; i < kMaskPixels; ++i) {
            dst_a_r16f[i] = float_to_f16(coeffs.a[i]);
            dst_b_r16f[i] = float_to_f16(coeffs.b[i]);
        }
        return {};
    }

    std::expected<BlurBackgroundView, std::string> Compositor::blur_background_for_gpu(RgbaView foreground,
                                                                                       std::span<const float> mask) {
        const auto size = validate(foreground);
        if (!size)
            return std::unexpected(size.error());
        if (mask.size() != kMaskPixels)
            return std::unexpected("Camera effects require a 256x144 segmentation mask");
        const auto& ops = detail::get_effects_ops();
        if (!ops.all_finite(mask.data(), mask.size()))
            return std::unexpected("Camera effects segmentation mask contains non-finite values");

#if defined(__cpp_exceptions)
        try {
#endif
            impl_->refine_mask_internal(foreground, mask, false, ops);
            impl_->prepare_blur(foreground, impl_->ema_mask.data(), ops);
            const size_t pixels = static_cast<size_t>(impl_->blur_width) * static_cast<size_t>(impl_->blur_height);
            impl_->small_blur_rgba.resize(pixels * 4);
            for (size_t i = 0; i < pixels; ++i) {
                impl_->small_blur_rgba[i * 4 + 0] = float_to_u8(impl_->blurred[i * 3 + 0]);
                impl_->small_blur_rgba[i * 4 + 1] = float_to_u8(impl_->blurred[i * 3 + 1]);
                impl_->small_blur_rgba[i * 4 + 2] = float_to_u8(impl_->blurred[i * 3 + 2]);
                impl_->small_blur_rgba[i * 4 + 3] = 255;
            }
            return BlurBackgroundView{
                std::span<const uint8_t>(impl_->small_blur_rgba),
                impl_->blur_width,
                impl_->blur_height,
                impl_->blur_width * 4,
            };
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera effects blur buffers");
        } catch (const std::length_error&) {
            return std::unexpected("Camera effects blur image exceeds the supported buffer size");
        }
#endif
    }

    std::expected<std::span<const uint8_t>, std::string> Compositor::blur(RgbaView foreground,
                                                                          std::span<const float> mask) {
#if defined(__cpp_exceptions)
        try {
#endif
            return impl_->process(foreground, mask, std::nullopt);
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera effects image buffers");
        } catch (const std::length_error&) {
            return std::unexpected("Camera effects image exceeds the supported buffer size");
        }
#endif
    }

    std::expected<void, std::string>
    Compositor::blur_into(RgbaView foreground, std::span<const float> mask, RgbaMutView output) {
#if defined(__cpp_exceptions)
        try {
#endif
            return impl_->process_into(foreground, mask, std::nullopt, output);
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera effects image buffers");
        } catch (const std::length_error&) {
            return std::unexpected("Camera effects image exceeds the supported buffer size");
        }
#endif
    }

    std::expected<std::span<const uint8_t>, std::string>
    Compositor::replace(RgbaView foreground, std::span<const float> mask, RgbaView background) {
#if defined(__cpp_exceptions)
        try {
#endif
            return impl_->process(foreground, mask, background);
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera effects image buffers");
        } catch (const std::length_error&) {
            return std::unexpected("Camera effects image exceeds the supported buffer size");
        }
#endif
    }

    std::expected<void, std::string> Compositor::replace_into(RgbaView foreground,
                                                              std::span<const float> mask,
                                                              RgbaView background,
                                                              RgbaMutView output) {
#if defined(__cpp_exceptions)
        try {
#endif
            return impl_->process_into(foreground, mask, background, output);
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera effects image buffers");
        } catch (const std::length_error&) {
            return std::unexpected("Camera effects image exceeds the supported buffer size");
        }
#endif
    }

} // namespace dseg
