#pragma once

#include <dseg/effects_simd.hpp>

#ifdef DSEG_ENABLE_TEST_HOOKS
namespace dseg::detail {
    // Process-wide. Unsupported AVX2 requests fall back to the baseline.
    void set_simd_backend_override(SimdBackend backend) noexcept;
    SimdBackend get_simd_backend_override() noexcept;
    const EffectsOps& get_scalar_ops() noexcept;
    const EffectsOps& get_baseline_ops() noexcept;
} // namespace dseg::detail
#endif
