#include "test_support.hpp"
#include <ctime>
#include <string_view>

using namespace test;

namespace {
    double now_us() {
#ifdef CLOCK_PROCESS_CPUTIME_ID
        timespec t{};
        CHECK(clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) == 0);
        return t.tv_sec * 1.e6 + t.tv_nsec * 1.e-3;
#else
        return std::clock() * 1.e6 / CLOCKS_PER_SEC;
#endif
    }

    volatile double sink;
    bool failed = false;
    bool enforce = false;

    void measure(const char* label, int iterations, double minimum, auto run) {
        std::vector<SimdBackend> archs{SimdBackend::Baseline};
#if defined(__aarch64__) || defined(_M_ARM64)
        archs.insert(archs.begin(), SimdBackend::Scalar);
        if (cpu_supports_dotprod())
            archs.push_back(SimdBackend::DotProd);
#endif
        if (cpu_supports_avx2_fma())
            archs.push_back(SimdBackend::Avx2);
        if (cpu_supports_avx512())
            archs.push_back(SimdBackend::Avx512);
        if (cpu_supports_avx512_vnni())
            archs.push_back(SimdBackend::Avx512Vnni);
        const size_t count = archs.size();
        std::array<double, 3> samples[4]{};
        for (int round = 0; round < 3; ++round)
            for (size_t j = 0; j < count; ++j) {
                const size_t idx = (j + static_cast<size_t>(round)) % count;
                set_simd_backend_override(archs[idx]);
                const auto& ops = get_effects_ops();
                double sum = 0;
                for (int i = 0; i < 5; ++i) sum += run(ops, i);
                const double start = now_us();
                for (int i = 0; i < iterations; ++i) sum += run(ops, i);
                const double elapsed = now_us() - start;
                CHECK(elapsed > 0 && std::isfinite(elapsed) && std::isfinite(sum));
                samples[idx][round] = elapsed / iterations;
                sink = sum;
            }
        for (size_t i = 0; i < count; ++i) std::ranges::sort(samples[i]);
        std::printf("%-24s %12.2f", label, samples[0][1]);
        if (count >= 2) {
            const double speedup = samples[0][1] / samples[1][1];
            std::printf(" %12.2f %8.2fx", samples[1][1], speedup);
            if (enforce && archs[1] == SimdBackend::Avx2 && speedup < minimum) {
                std::fprintf(stderr, "[FAIL] %s AVX2 %.3fx below %.2fx\n", label, speedup, minimum);
                failed = true;
            }
        }
        if (count >= 3) {
            const double sp512 = samples[0][1] / samples[2][1];
            const double vs_avx2 = samples[1][1] / samples[2][1];
            std::printf(" %12.2f %8.2fx (%4.2fx)", samples[2][1], sp512, vs_avx2);
            if (enforce && archs[2] == SimdBackend::Avx512 && sp512 < minimum) {
                std::fprintf(stderr, "[FAIL] %s AVX-512 %.3fx below %.2fx\n", label, sp512, minimum);
                failed = true;
            }
        }
        if (count >= 4) {
            const double sp_vnni = samples[0][1] / samples[3][1];
            const double vs_512 = samples[2][1] / samples[3][1];
            std::printf(" %12.2f %8.2fx (%4.2fx)", samples[3][1], sp_vnni, vs_512);
            if (enforce && sp_vnni < minimum) {
                std::fprintf(stderr, "[FAIL] %s AVX-512-VNNI %.3fx below %.2fx\n", label, sp_vnni, minimum);
                failed = true;
            }
        }
        std::puts("");
    }
} // namespace

int main(int argc, char** argv) {
    enforce = argc == 2 && std::string_view(argv[1]) == "--assert-speedup";
    if (argc != 1 && !enforce) {
        std::fprintf(stderr, "Usage: %s [--assert-speedup]\n", argv[0]);
        return 2;
    }
    constexpr int w = 1920, h = 1080, stride = 4 * w;
    std::vector<uint8_t> fg(stride * h), bg(stride * h);
    pattern(fg, 42);
    pattern(bg, 100);
    RgbaView front{fg, w, h, stride}, back{bg, w, h, stride};
    std::mt19937 rng(456);
    std::vector<float> mask(pixels), input(32 * 64 * 36), weights(32 * 64), out(64 * 64 * 36);
    for (auto* buffer : {&mask, &input, &weights})
        for (float& x : *buffer) x = float(rng() % 1000) / 1000.F;
    Compositor comp;
    std::puts("1080p CPU microseconds/call, median of 3 interleaved rounds, 5 warmups per round");
#if defined(__aarch64__) || defined(_M_ARM64)
    std::printf("%-24s %12s %12s %9s", "Workload", "Scalar", "NEON", "vs Scalar");
    if (cpu_supports_dotprod())
        std::printf(" %12s %16s", "NEON+DotProd", "vs Scalar (NEON)");
    std::puts("");
#else
    if (cpu_supports_avx512_vnni())
        std::printf("%-24s %12s %12s %9s %12s %16s %12s %16s\n",
                    "Workload",
                    "Baseline",
                    "AVX2+FMA",
                    "vs Base",
                    "AVX-512",
                    "vs Base (vs2)",
                    "AVX512-VNNI",
                    "vs Base (vs512)");
    else if (cpu_supports_avx512())
        std::printf("%-24s %12s %12s %9s %12s %16s\n",
                    "Workload", "Baseline", "AVX2+FMA", "vs Base", "AVX-512", "vs Base (vs2)");
    else
        std::printf("%-24s %12s %12s %9s\n", "Workload", "Baseline", "AVX2+FMA", "Speedup");
#endif
    measure("1x1 conv 32 to 64", 100, 1.35, [&](const EffectsOps& ops, int i) {
        ops.conv1x1_nchw(input.data(), weights.data(), nullptr, out.data(), 32, 64, 64 * 36, FusedActivation::Relu);
        return out[i];
    });
    {
        constexpr int qcin = 112, qcout = 672, qsp = 144;
        std::vector<float> qin(qcin * qsp), qwf(qcout * qcin), qout(qcout * qsp), qws(qcout);
        std::vector<int8_t> qwp(conv1x1_q8_packed_weight_bytes(qcin, qcout));
        std::vector<int32_t> qcs(qcout);
        std::vector<uint8_t> qscr(conv1x1_q8_scratch_bytes(qcin, qsp));
        for (float& x : qin) x = float(rng() % 1000) / 1000.F;
        for (float& x : qwf) x = (float(rng() % 1000) - 500.F) / 500.F;
        pack_conv1x1_weights_q8(qwf.data(), qcin, qcout, qwp.data(), qws.data(), qcs.data());
        measure("1x1 Q8 112 to 672", 100, 1.35, [&](const EffectsOps& ops, int i) {
            ops.conv1x1_q8_nchw(qin.data(),
                                qwp.data(),
                                qws.data(),
                                qcs.data(),
                                nullptr,
                                qscr.data(),
                                qout.data(),
                                qcin,
                                qcout,
                                qsp,
                                FusedActivation::HardSwish);
            return qout[i];
        });
    }
    measure("3x3 depthwise", 300, 1.1, [&](const EffectsOps& ops, int i) {
        ops.depthwise_conv_nchw(input.data(),
                                weights.data(),
                                nullptr,
                                out.data(),
                                32,
                                36,
                                64,
                                36,
                                64,
                                3,
                                3,
                                1,
                                1,
                                1,
                                1,
                                FusedActivation::None);
        return out[i];
    });
    measure("Resize to CHW", 300, 0, [&](const EffectsOps&, int i) {
        CHECK(Segmenter::resize_input(fg, w, h, stride, std::span(out).first(3 * pixels)));
        return out[i];
    });
    std::vector<uint8_t> dst_zero_copy(static_cast<size_t>(stride) * h);
    RgbaMutView dst_view{dst_zero_copy, w, h, stride};
    std::vector<uint16_t> rg16f_buf(Compositor::kGuidedCoeffsRg16fElements);
    measure("Blur", 20, 0, [&](const EffectsOps&, int i) {
        auto image = comp.blur(front, mask);
        CHECK(image);
        return (*image)[4 * i];
    });
    measure("Blur (into)", 20, 0, [&](const EffectsOps&, int i) {
        CHECK(comp.blur_into(front, mask, dst_view));
        return dst_zero_copy[4 * i];
    });
    measure("Replace", 20, 0, [&](const EffectsOps&, int i) {
        auto image = comp.replace(front, mask, back);
        CHECK(image);
        return (*image)[4 * i];
    });
    measure("Replace (into)", 20, 0, [&](const EffectsOps&, int i) {
        CHECK(comp.replace_into(front, mask, back, dst_view));
        return dst_zero_copy[4 * i];
    });
    measure("GPU blur+RG16F(147KB)", 30, 0, [&](const EffectsOps&, int i) {
        auto bg_view = comp.blur_background_for_gpu(front, mask);
        CHECK(bg_view);
        CHECK(Compositor::pack_guided_coeffs_rg16f(comp.last_guided_coeffs(), rg16f_buf));
        return static_cast<double>(bg_view->pixels[4 * (i % bg_view->width)] + rg16f_buf[i]);
    });
#ifdef DSEG_MODEL_FILE
    auto model_bytes = model();
    auto seg = Segmenter::create(model_bytes);
    CHECK(seg);
    auto seg_q8 = Segmenter::create(model_bytes, {.quantize_int8 = true});
    CHECK(seg_q8);
    auto infer = [&]() {
        auto prediction = (*seg)->process(fg, w, h, stride);
        CHECK(prediction);
        return *prediction;
    };
    auto infer_q8 = [&]() {
        auto prediction = (*seg_q8)->process(fg, w, h, stride);
        CHECK(prediction);
        return *prediction;
    };
    measure("Inference (FP32)", 30, 1.35, [&](const EffectsOps&, int i) { return infer()[i]; });
    measure("Inference (INT8)", 30, 1.35, [&](const EffectsOps&, int i) { return infer_q8()[i]; });
    measure("Inference + blur", 20, 1.05, [&](const EffectsOps&, int i) {
        auto image = comp.blur(front, infer());
        CHECK(image);
        return (*image)[4 * i];
    });
    measure("Inference + blur (INT8)", 20, 1.05, [&](const EffectsOps&, int i) {
        auto image = comp.blur(front, infer_q8());
        CHECK(image);
        return (*image)[4 * i];
    });
    measure("Inference + replace", 20, 1.05, [&](const EffectsOps&, int i) {
        auto image = comp.replace(front, infer(), back);
        CHECK(image);
        return (*image)[4 * i];
    });
#else
    std::puts("[SKIP] Supply DSEG_MODEL_FILE or DSEG_MODEL_URL to measure inference");
#endif
    set_simd_backend_override(SimdBackend::Auto);
    if (enforce && !failed)
        std::puts(cpu_supports_avx2_fma() ? "[PASS] Speedup gates" : "[SKIP] AVX2+FMA unavailable");
    return failed ? 1 : 0;
}
