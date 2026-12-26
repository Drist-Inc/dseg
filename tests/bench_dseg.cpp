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
        if (cpu_supports_avx2_fma())
            archs.push_back(SimdBackend::Avx2);
        if (cpu_supports_avx512())
            archs.push_back(SimdBackend::Avx512);
        const size_t count = archs.size();
        std::array<double, 3> samples[3]{};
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
            if (enforce && speedup < minimum) {
                std::fprintf(stderr, "[FAIL] %s AVX2 %.3fx below %.2fx\n", label, speedup, minimum);
                failed = true;
            }
        }
        if (count >= 3) {
            const double sp512 = samples[0][1] / samples[2][1];
            const double vs_avx2 = samples[1][1] / samples[2][1];
            std::printf(" %12.2f %8.2fx (%4.2fx)", samples[2][1], sp512, vs_avx2);
            if (enforce && sp512 < minimum) {
                std::fprintf(stderr, "[FAIL] %s AVX-512 %.3fx below %.2fx\n", label, sp512, minimum);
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
    if (cpu_supports_avx512())
        std::printf("%-24s %12s %12s %9s %12s %16s\n",
                    "Workload", "Baseline", "AVX2+FMA", "vs Base", "AVX-512", "vs Base (vs2)");
    else
        std::printf("%-24s %12s %12s %9s\n", "Workload", "Baseline", "AVX2+FMA", "Speedup");
    measure("1x1 conv 32 to 64", 100, 1.35, [&](const EffectsOps& ops, int i) {
        ops.conv1x1_nchw(input.data(), weights.data(), nullptr, out.data(), 32, 64, 64 * 36, FusedActivation::Relu);
        return out[i];
    });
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
    measure("Blur", 20, 0, [&](const EffectsOps&, int i) {
        auto image = comp.blur(front, mask);
        CHECK(image);
        return (*image)[4 * i];
    });
    measure("Replace", 20, 0, [&](const EffectsOps&, int i) {
        auto image = comp.replace(front, mask, back);
        CHECK(image);
        return (*image)[4 * i];
    });
#ifdef DSEG_MODEL_FILE
    auto seg = Segmenter::create(model());
    CHECK(seg);
    auto infer = [&]() {
        auto prediction = (*seg)->process(fg, w, h, stride);
        CHECK(prediction);
        return *prediction;
    };
    measure("Inference", 30, 1.35, [&](const EffectsOps&, int i) { return infer()[i]; });
    measure("Inference + blur", 20, 1.05, [&](const EffectsOps&, int i) {
        auto image = comp.blur(front, infer());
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
