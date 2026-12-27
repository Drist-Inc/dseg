#include "kernels.hpp"
#include <barrier>
#include <cstring>
#include <thread>

using namespace test;

namespace {
    template<class T>
    using Vec = std::vector<T>;

    struct Results {
        std::vector<float> masks;
        std::vector<uint8_t> images;
        bool operator==(const Results&) const = default;
        void image(const std::expected<std::span<const uint8_t>, std::string>& out, int n) {
            CHECK(out);
            check_image(*out, n);
            images.insert(images.end(), out->begin(), out->end());
        }
        void mask(const std::expected<std::span<const float>, std::string>& out) {
            CHECK(out);
            check_mask(*out);
            masks.insert(masks.end(), out->begin(), out->end());
        }
    };

    float compare(const char* label, auto& ref, auto& got, float abs_tol, float rel_tol = 0) {
        CHECK(ref.size() == got.size() && !ref.empty());
        float peak = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            float a = ref[i], b = got[i], error = std::abs(a - b);
            if (!std::isfinite(error) || error > abs_tol + rel_tol * std::abs(a)) {
                std::fprintf(stderr, "%s[%zu] baseline %.9g, got %.9g, delta %.9g\n", label, i, a, b, error);
                std::abort();
            }
            peak = std::max(peak, error);
        }
        return peak;
    }

    void differential_kernels() {
        for (int w : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 18, 31, 32, 33, 63, 64, 65, 257}) {
            for (float scale : {0.F, 1.e-40F, 1.F, 64.F}) {
                std::vector<std::vector<float>> ref;
                for (auto backend : backends()) {
                    size_t index = 0;
                    set_simd_backend_override(backend);
                    CHECK(active_simd_backend() == backend);
                    kernels<Vec>(get_effects_ops(), w, w == 1 ? 1 : 9, scale, [&](const char* name, auto output) {
                        if (backend == SimdBackend::Baseline)
                            ref.emplace_back(output.begin(), output.end());
                        else {
                            CHECK(index < ref.size());
                            if (std::strcmp(name, "conv1x1_q8") == 0) {
                                CHECK(ref[index].size() == output.size());
                                CHECK(std::memcmp(ref[index].data(), output.data(), output.size_bytes()) == 0);
                            }
                            constexpr bool bytes = sizeof(output[0]) == 1;
                            compare(name, ref[index], output, bytes ? 1.F : 6.e-5F, bytes ? 0.F : 3.e-6F);
                        }
                        ++index;
                    });
                    CHECK(index == ref.size());
                }
            }
        }
        std::puts("29 kernels passed across 18 widths, zero, subnormal, noise and high-amplitude inputs");
    }

    void q8_extremes(int cin, int cout, int spatial) {
        Vec<float> input(cin * spatial), weights(cout * cin), scales(cout), output(cout * spatial);
        for (int i = 0; i < cin; ++i)
            for (int s = 0; s < spatial; ++s) input[i * spatial + s] = s == spatial - 1 ? 255 : s;
        for (int oc = 0; oc < cout; ++oc) std::fill_n(weights.data() + oc * cin, cin, oc % 2 ? -127.0F : 127.0F);
        Vec<int8_t> packed(conv1x1_q8_packed_weight_bytes(cin, cout));
        Vec<int32_t> sums(cout);
        Vec<uint8_t> scratch(conv1x1_q8_scratch_bytes(cin, spatial));
        pack_conv1x1_weights_q8(weights.data(), cin, cout, packed.data(), scales.data(), sums.data());
        for (auto backend : backends()) {
            set_simd_backend_override(backend);
            std::ranges::fill(output, nan_value);
            get_effects_ops().conv1x1_q8_nchw(input.data(),
                                              packed.data(),
                                              scales.data(),
                                              sums.data(),
                                              nullptr,
                                              scratch.data(),
                                              output.data(),
                                              cin,
                                              cout,
                                              spatial,
                                              FusedActivation::None);
            for (int oc = 0; oc < cout; ++oc) {
                for (int s = 0; s < spatial; ++s) {
                    const auto dot = static_cast<int64_t>(input[s] * weights[oc * cin]) * cin;
                    CHECK(output[oc * spatial + s] == static_cast<float>(static_cast<int32_t>(dot)));
                }
            }
        }
    }

    void q8_relu_overflow() {
        const float input[] = {0.F, std::numeric_limits<float>::max()};
        const float weight = 65504.F;
        int8_t packed[4];
        float scale;
        int32_t sum;
        pack_conv1x1_weights_q8(&weight, 1, 1, packed, &scale, &sum);
        Vec<uint8_t> scratch(conv1x1_q8_scratch_bytes(1, 2));
        for (auto backend : backends()) {
            set_simd_backend_override(backend);
            float output[] = {nan_value, nan_value};
            get_effects_ops().conv1x1_q8_nchw(
                input, packed, &scale, &sum, nullptr, scratch.data(), output, 1, 1, 2, FusedActivation::Relu);
            // The effective scale overflows, so the zero dot gives NaN before ReLU.
            CHECK(output[0] == 0.F);
            CHECK(output[1] == std::numeric_limits<float>::infinity());
        }
    }

    Results inference(std::span<const std::byte> bytes, int frames, Segmenter::Options opts = {}) {
        auto seg = Segmenter::create(bytes, opts);
        CHECK(seg);
        Results result;
        Compositor comp;
        for (int i = 0; i < frames; ++i) {
            int w = i == 1 ? 1 : 321, h = i == 1 ? 1 : 181, stride = 4 * w + 3;
            Vec<uint8_t> image(stride * h);
            pattern(image, i);
            if (i == 1 || i == 2)
                std::ranges::fill(image, i == 1 ? 0 : 255);
            if (i == 3)
                for (size_t j = 0; j < image.size(); ++j) image[j] = (j / 16) % 2 ? 0 : 255;
            RgbaView fg{image, w, h, stride};
            auto mask = (*seg)->process(image, w, h, stride);
            result.mask(mask);
            result.image(comp.blur(fg, *mask), w * h);
            result.image(comp.replace(fg, *mask, {image, 1, 1, 4}), w * h);
        }
        return result;
    }

    Results effects() {
        Results result;
        Compositor blur, replace, guide;
        for (auto [w, h] : {std::pair{1, 1}, {1, 17}, {31, 1}, {7, 15}, {53, 33}, {256, 144}, {641, 359}}) {
            int stride = 4 * w + 7;
            Vec<uint8_t> fg(stride * h), bg(103 * 31);
            pattern(fg, w);
            pattern(bg, h);
            RgbaView f{fg, w, h, stride}, b{bg, 25, 31, 103};
            Vec<float> mask(pixels);
            for (int frame = 0; frame < 7; ++frame) {
                for (size_t i = 0; i < pixels; ++i) {
                    switch (frame) {
                        case 0:
                            mask[i] = float(i % 256) / 255;
                            break;
                        case 1:
                            mask[i] += 0.04F;
                            break;
                        case 2:
                            mask[i] = i % 256 > 114 ? 1.F : 0.F;
                            break;
                        case 3:
                            mask[i] = (i % 2 ? 1.F : -1.F) * std::numeric_limits<float>::max();
                            break;
                        case 4:
                            mask[i] = 1.e-40F;
                            break;
                        case 5:
                            mask[i] = 1;
                            break;
                        case 6:
                            mask[i] = float((i * 97) % 113) / 112;
                            break;
                    }
                }
                if (frame == 4) {
                    blur.reset();
                    replace.reset();
                    guide.reset();
                }
                result.mask(guide.refine_mask(f, mask, frame >= 5));
                result.image(blur.blur(f, mask), w * h);
                result.image(replace.replace(f, mask, b), w * h);
                if (w <= 320 && h <= 320)
                    result.image(blur.blur_background_rgba(f, mask), w * h);
            }
        }
        return result;
    }

    void check_contracts() {
        Compositor comp;
        const uint8_t fg[] = {200, 100, 40, 0}, bg[] = {20, 60, 220, 128};
        RgbaView f{fg, 1, 1, 4}, b{bg, 1, 1, 4};
        Vec<float> mask(pixels);
        auto step = [&](float value, float want) {
            std::ranges::fill(mask, value);
            auto m = comp.refine_mask(f, mask);
            CHECK(m && std::abs((*m)[0] - want) < 1.e-4F);
        };
        step(.4F, .4F);
        step(.44F, .412F);
        step(.9F, .9F);
        comp.reset();
        step(.86F, .86F);
        for (float a : {0.F, 0.5F, 1.F}) {
            std::ranges::fill(mask, a);
            auto image = comp.replace(f, mask, b);
            CHECK(image && (*image)[3] == 255);
            for (int c = 0; c < 3; ++c) CHECK(std::abs((*image)[c] - (bg[c] + a * (fg[c] - bg[c]))) <= 1);
        }
        for (float bad : {nan_value, INFINITY, -INFINITY}) {
            mask.back() = bad;
            CHECK(!comp.blur(f, mask) && !comp.replace(f, mask, b) && !comp.refine_mask(f, mask) &&
                  !comp.blur_background_rgba(f, mask));
        }
        Vec<uint8_t> edge(pixels * 4);
        for (size_t i = 0; i < pixels; ++i) {
            mask[i] = i % 256 < 128;
            edge[4 * i + (mask[i] ? 0 : 2)] = 255;
        }
        auto image = comp.blur({edge, 256, 144, 1024}, mask);
        CHECK(image && (*image)[132 * 4] <= 5 && (*image)[132 * 4 + 2] >= 250);
        Vec<float> chw(3 * pixels, nan_value);
        CHECK(Segmenter::resize_input(fg, 1, 1, 4, chw));
        for (size_t i = 0; i < chw.size(); ++i) CHECK(std::abs(chw[i] - (fg[i / pixels] * 2.F / 255 - 1)) < 1.e-6F);
        auto seg = Segmenter::create(tiny_model());
        CHECK(seg);
        auto projected = (*seg)->process(fg, 1, 1, 4);
        CHECK(projected && std::abs((*projected)[0] - (chw[0] + .25F)) < 1.e-6F);

        // Zero-copy blur_into / replace_into bit-exact parity + stride padding preservation.
        {
            constexpr int w = 73, h = 41, fg_stride = 4 * w + 5, dst_stride = 4 * w + 17;
            Vec<uint8_t> src(static_cast<size_t>(fg_stride) * h);
            Vec<uint8_t> bg(static_cast<size_t>(fg_stride) * h);
            pattern(src, 11);
            pattern(bg, 29);
            Vec<float> m(pixels);
            for (size_t i = 0; i < pixels; ++i) m[i] = float((i * 37) % 101) / 100.F;
            RgbaView fg_view{src, w, h, fg_stride};
            RgbaView bg_view{bg, w, h, fg_stride};

            Compositor c_ref, c_into;
            auto ref_blur = c_ref.blur(fg_view, m);
            CHECK(ref_blur);
            Vec<uint8_t> dst(static_cast<size_t>(dst_stride) * h, 0xA5);
            RgbaMutView dst_view{dst, w, h, dst_stride};
            CHECK(c_into.blur_into(fg_view, m, dst_view));
            for (int y = 0; y < h; ++y) {
                const uint8_t* r = ref_blur->data() + static_cast<size_t>(y) * w * 4;
                const uint8_t* g = dst.data() + static_cast<size_t>(y) * dst_stride;
                CHECK(std::memcmp(r, g, static_cast<size_t>(w) * 4) == 0);
                for (int pad = w * 4; pad < dst_stride; ++pad) CHECK(g[pad] == 0xA5);
            }

            auto ref_rep = c_ref.replace(fg_view, m, bg_view);
            CHECK(ref_rep);
            std::ranges::fill(dst, 0x5A);
            CHECK(c_into.replace_into(fg_view, m, bg_view, dst_view));
            for (int y = 0; y < h; ++y) {
                const uint8_t* r = ref_rep->data() + static_cast<size_t>(y) * w * 4;
                const uint8_t* g = dst.data() + static_cast<size_t>(y) * dst_stride;
                CHECK(std::memcmp(r, g, static_cast<size_t>(w) * 4) == 0);
                for (int pad = w * 4; pad < dst_stride; ++pad) CHECK(g[pad] == 0x5A);
            }

            // Contract rejections for mismatched / undersized output views.
            CHECK(!c_into.blur_into(fg_view, m, {dst, w - 1, h, dst_stride}));
            CHECK(!c_into.blur_into(fg_view, m, {dst, w, h, w * 4 - 1}));
            CHECK(!c_into.replace_into(fg_view, m, bg_view, {std::span(dst).first(16), w, h, dst_stride}));

            // Guided coefficients + RG16F packing (147,456 bytes) + GPU blur background.
            Compositor c_gpu;
            auto coeffs = c_gpu.compute_guided_coeffs(fg_view, m, false);
            CHECK(coeffs && coeffs->width == Segmenter::kMaskWidth && coeffs->height == Segmenter::kMaskHeight);
            CHECK(coeffs->a.size() == pixels && coeffs->b.size() == pixels);
            auto last = c_gpu.last_guided_coeffs();
            CHECK(last.a.data() == coeffs->a.data() && last.b.data() == coeffs->b.data());

            Vec<uint16_t> rg16f(Compositor::kGuidedCoeffsRg16fElements);
            CHECK(Compositor::pack_guided_coeffs_rg16f(*coeffs, rg16f));
            CHECK(!Compositor::pack_guided_coeffs_rg16f(*coeffs, std::span(rg16f).first(10)));

            // Verify binary16 edge cases: 0, -0, 1.0, -2.5, subnormal rounding boundaries, overflow clamp, NaN/Inf -> 0.
            Vec<float> edge_a(pixels, 0.0F), edge_b(pixels, 1.0F);
            edge_a[0] = 0.0F;
            edge_b[0] = -0.0F;
            edge_a[1] = 1.0F;
            edge_b[1] = -2.5F;
            edge_a[2] = 1e6F;
            edge_b[2] = -1e6F;
            edge_a[3] = std::numeric_limits<float>::quiet_NaN();
            edge_b[3] = std::numeric_limits<float>::infinity();
            edge_a[4] = 3.0F * std::ldexp(1.0F, -26);  // > half of min subnormal -> rounds up to 0x0001
            edge_b[4] = -3.0F * std::ldexp(1.0F, -26); // -> rounds up in magnitude to 0x8001
            edge_a[5] = std::ldexp(1.0F, -25);         // exact tie to even 0 -> 0x0000
            edge_b[5] = std::ldexp(1.0F, -24);         // smallest positive subnormal -> 0x0001
            edge_a[6] = std::ldexp(1.0F, -14);         // smallest positive normal -> 0x0400
            edge_b[6] = -std::ldexp(1.0F, -14);        // smallest negative normal -> 0x8400
            const GuidedCoeffsView edge_view{edge_a, edge_b, Segmenter::kMaskWidth, Segmenter::kMaskHeight};
            CHECK(Compositor::pack_guided_coeffs_rg16f(edge_view, rg16f));
            CHECK(rg16f[0] == 0x0000u && rg16f[1] == 0x8000u);
            CHECK(rg16f[2] == 0x3C00u && rg16f[3] == 0xC100u);
            CHECK(rg16f[4] == 0x7BFFu && rg16f[5] == 0xFBFFu);
            CHECK(rg16f[6] == 0x0000u && rg16f[7] == 0x0000u);
            CHECK(rg16f[8] == 0x0001u && rg16f[9] == 0x8001u);
            CHECK(rg16f[10] == 0x0000u && rg16f[11] == 0x0001u);
            CHECK(rg16f[12] == 0x0400u && rg16f[13] == 0x8400u);

            // Verify split R16F planes (73,728 bytes each = 147,456 bytes total) match RG16F bit-for-bit.
            Vec<uint16_t> plane_a(Compositor::kGuidedCoeffPlaneElements);
            Vec<uint16_t> plane_b(Compositor::kGuidedCoeffPlaneElements);
            CHECK(Compositor::pack_guided_coeffs_r16f_planes(edge_view, plane_a, plane_b));
            CHECK(!Compositor::pack_guided_coeffs_r16f_planes(edge_view, std::span(plane_a).first(10), plane_b));
            CHECK(!Compositor::pack_guided_coeffs_r16f_planes(edge_view, plane_a, std::span(plane_b).first(10)));
            for (size_t i = 0; i < pixels; ++i) {
                CHECK(plane_a[i] == rg16f[i * 2 + 0]);
                CHECK(plane_b[i] == rg16f[i * 2 + 1]);
            }

            auto gpu_bg = c_gpu.blur_background_for_gpu(fg_view, m);
            CHECK(gpu_bg && gpu_bg->width > 0 && gpu_bg->width <= 320 && gpu_bg->height > 0 && gpu_bg->height <= 320);
            CHECK(gpu_bg->stride == gpu_bg->width * 4);
            check_image(gpu_bg->pixels, gpu_bg->width * gpu_bg->height);
        }
    }
} // namespace

int main() {
    q8_extremes(19, 11, 257); // All u8 values, both saturation directions and all three tails.
    q8_extremes(67000, 9, 9); // Wrap the int32 accumulator in both directions.
    q8_relu_overflow();
    differential_kernels();
    auto bytes = model();
    Results reference, reference_q8, reference_q8_avx512, filtered;
    for (auto backend : backends()) {
        set_simd_backend_override(backend);
        check_contracts();
        auto prediction = inference(bytes, 4);
        auto prediction_q8 = inference(bytes, 4, {.quantize_int8 = true});
        auto sequence = effects();
        if (backend == SimdBackend::Baseline) {
            reference = prediction;
            reference_q8 = prediction_q8;
            filtered = sequence;
        }
        if (backend == SimdBackend::Avx512)
            reference_q8_avx512 = prediction_q8;
        float model_delta = compare("inference", reference.masks, prediction.masks, 5.e-4F);
        // Discrete INT8 quantization across 36 layers amplifies 1-ULP FMA vs non-FMA rounding
        // in preceding FP32 ops on synthetic boundary inputs; verify tight MAE across all backends
        // and strict <= 5e-4 parity between AVX-512 and AVX-512-VNNI.
        double q8_sum = 0.0;
        float q8_max = 0.0F;
        CHECK(reference_q8.masks.size() == prediction_q8.masks.size() && !reference_q8.masks.empty());
        for (size_t i = 0; i < reference_q8.masks.size(); ++i) {
            const float d = std::abs(reference_q8.masks[i] - prediction_q8.masks[i]);
            CHECK(std::isfinite(d));
            q8_sum += d;
            q8_max = std::max(q8_max, d);
        }
        const float q8_mae = static_cast<float>(q8_sum / static_cast<double>(reference_q8.masks.size()));
        CHECK(q8_mae <= 2.e-2F);
        if (backend == SimdBackend::DotProd)
            CHECK(reference_q8.masks == prediction_q8.masks);
        if (backend == SimdBackend::Avx512Vnni && !reference_q8_avx512.masks.empty())
            compare("inference_q8_vnni_vs_avx512", reference_q8_avx512.masks, prediction_q8.masks, 5.e-4F);
        float filter_delta = compare("guidance", filtered.masks, sequence.masks, 5.e-4F);
        float byte_delta = std::max(compare("pipeline", reference.images, prediction.images, 1),
                                    compare("effects", filtered.images, sequence.images, 1));
        std::printf("Backend %d max abs delta, model %.8g, int8 mae %.6g (max %.6g), guided EMA %.8g, pixels %.0f\n",
                    int(backend),
                    model_delta,
                    q8_mae,
                    q8_max,
                    filter_delta,
                    byte_delta);
        auto expected = inference(bytes, 1);
        std::barrier gate(4);
        std::array<std::jthread, 4> threads;
        for (auto& thread : threads)
            thread = std::jthread([&] {
                gate.arrive_and_wait();
                CHECK(inference(bytes, 1) == expected);
            });
    }
    // Report INT8 vs FP32 mask quality across the 4 test frames.
    {
        std::vector<float> diffs(reference.masks.size());
        double sum_abs = 0.0;
        size_t inter = 0, uni = 0;
        for (size_t i = 0; i < reference.masks.size(); ++i) {
            const float a = reference.masks[i];
            const float b = reference_q8.masks[i];
            const float d = std::abs(a - b);
            diffs[i] = d;
            sum_abs += d;
            const bool fa = a >= 0.5F, fb = b >= 0.5F;
            inter += (fa && fb) ? 1u : 0u;
            uni += (fa || fb) ? 1u : 0u;
        }
        std::ranges::sort(diffs);
        const float mae = static_cast<float>(sum_abs / static_cast<double>(diffs.size()));
        const float p99 = diffs[diffs.size() * 99 / 100];
        const float mx = diffs.back();
        const float iou = uni > 0 ? static_cast<float>(inter) / static_cast<float>(uni) : 1.0F;
        std::printf("INT8 vs FP32 mask quality: MAE=%.6f p99=%.6f max=%.6f IoU@0.5=%.6f\n", mae, p99, mx, iou);
    }
    std::puts("Four concurrent independent pipelines matched serial results exactly on each backend");
}
