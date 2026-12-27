#include "test_support.hpp"

#include <barrier>
#include <sstream>
#include <thread>

using namespace test;

int main() {
    std::barrier gate(4);
    std::array<std::jthread, 4> workers;
    std::array<const EffectsOps*, 4> tables{};
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::jthread([&, i] {
            gate.arrive_and_wait();
            tables[i] = &get_effects_ops();
            const float values[] = {1, -2, 3, 4, 0, 1, 6, 9, 10};
            for (int j = 0; j < 10000; ++j) {
                CHECK(&get_effects_ops() == tables[i]);
                CHECK(tables[i]->all_finite(values, std::size(values)));
            }
        });
    }
    for (auto& worker : workers) worker.join();
    for (auto table : tables) CHECK(table == tables[0]);
    const bool avx = cpu_supports_avx2_fma();
    const bool avx512 = cpu_supports_avx512();
    const bool avx512_vnni = cpu_supports_avx512_vnni();
#if defined(__linux__) && defined(__x86_64__)
    std::ifstream cpu("/proc/cpuinfo");
    std::string line;
    while (std::getline(cpu, line) && !line.starts_with("flags")) {
    }
    CHECK(cpu && line.starts_with("flags"));
    std::istringstream flags(line);
    bool avx2 = false, fma = false, avx_state = false, xsave = false;
    bool avx512f = false, avx512vl = false, vnni = false;
    for (std::string flag; flags >> flag;) {
        avx2 |= flag == "avx2";
        avx_state |= flag == "avx";
        fma |= flag == "fma";
        xsave |= flag == "xsave";
        avx512f |= flag == "avx512f";
        avx512vl |= flag == "avx512vl";
        vnni |= flag == "avx512_vnni";
    }
    CHECK(avx == (avx2 && avx_state && fma && xsave));
    CHECK(avx512 == (avx && avx512f && avx512vl));
    CHECK(avx512_vnni == (avx512 && vnni));
    std::puts("CPUID and XCR0 agree with /proc/cpuinfo");
#endif
    const bool dotprod = cpu_supports_dotprod();
    const auto x86 = avx512_vnni ? SimdBackend::Avx512Vnni
                                 : (avx512 ? SimdBackend::Avx512 : (avx ? SimdBackend::Avx2 : SimdBackend::Baseline));
    const auto automatic = dotprod ? SimdBackend::DotProd : x86;
    CHECK(get_simd_backend_override() == SimdBackend::Auto);
    CHECK(active_simd_backend() == automatic);
    CHECK((&get_baseline_ops() != tables[0]) == (avx || dotprod));
    set_simd_backend_override(SimdBackend::Scalar);
    CHECK(&get_effects_ops() == &get_scalar_ops());
    set_simd_backend_override(SimdBackend::Baseline);
    CHECK(&get_effects_ops() == &get_baseline_ops());
    const auto scalar_q8 = get_scalar_ops().conv1x1_q8_nchw;
    CHECK(scalar_q8 && get_effects_ops().conv1x1_q8_nchw == scalar_q8);
    set_simd_backend_override(SimdBackend::Avx2);
    CHECK(active_simd_backend() == (avx ? SimdBackend::Avx2 : SimdBackend::Baseline));
    const auto avx2_q8 = get_effects_ops().conv1x1_q8_nchw;
    CHECK(avx2_q8 && (avx2_q8 != scalar_q8) == avx);
    set_simd_backend_override(SimdBackend::Avx512);
    CHECK(active_simd_backend() == (avx512 ? SimdBackend::Avx512 : (avx ? SimdBackend::Avx2 : SimdBackend::Baseline)));
    CHECK(get_effects_ops().conv1x1_q8_nchw == avx2_q8);
    set_simd_backend_override(SimdBackend::Avx512Vnni);
    CHECK(active_simd_backend() == x86);
    CHECK(dotprod || &get_effects_ops() == tables[0]);
    set_simd_backend_override(SimdBackend::DotProd);
    CHECK(active_simd_backend() == (dotprod ? SimdBackend::DotProd : SimdBackend::Baseline));
    CHECK(&get_effects_ops() == (dotprod ? tables[0] : &get_baseline_ops()));
    const auto auto_q8 = tables[0]->conv1x1_q8_nchw;
    CHECK(auto_q8 && (auto_q8 != avx2_q8) == (avx512_vnni || dotprod));
    CHECK((auto_q8 != scalar_q8) == (avx || dotprod));
    set_simd_backend_override(SimdBackend::Auto);
    CHECK(&get_effects_ops() == tables[0]);
    for (size_t i = 0; i < workers.size(); ++i) {
        workers[i] = std::jthread([&, i] {
            gate.arrive_and_wait();
            for (int j = 0; j < 10000; ++j) {
                if (i == 0)
                    set_simd_backend_override(j % 2 ? SimdBackend::Auto : SimdBackend::Scalar);
                const auto* ops = &get_effects_ops();
                CHECK(ops == tables[0] || ops == &get_scalar_ops());
            }
        });
    }
    for (auto& worker : workers) worker.join();
    CHECK(get_simd_backend_override() == SimdBackend::Auto);
    std::printf("4 cold-start workers passed, auto selected %s\n",
                dotprod       ? "NEON+DotProd"
                : avx512_vnni ? "AVX-512-VNNI"
                              : (avx512 ? "AVX-512F+VL" : (avx ? "AVX2+FMA" : "baseline")));
}
