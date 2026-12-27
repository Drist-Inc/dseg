#pragma once

#include <cstddef>
#include <cstdint>

namespace dseg::detail {

    enum class SimdBackend : int
    {
        Auto = -1,
        Scalar = 0,
        Baseline = 1, // SSE2 on x86_64, NEON on arm64, SIMD128 on wasm32, scalar elsewhere
        Avx2 = 2,       // x86_64 AVX2 + FMA
        Avx512 = 3,     // x86_64 AVX-512F + AVX-512VL + AVX2 + FMA
        Avx512Vnni = 4, // x86_64 AVX-512F + AVX-512VL + AVX-512VNNI + AVX2 + FMA
        DotProd = 5,    // ARM64 NEON + FEAT_DotProd
    };

    enum class FusedActivation : uint8_t
    {
        None = 0,
        Relu = 1,
        HardSwish = 2,
    };

    struct EffectsOps {
        bool (*all_finite)(const float* data, size_t count) = nullptr;
        void (*horizontal_blur_rgb)(const float* input, float* output, int width, int height, int radius) = nullptr;
        void (*vertical_blur_rgb)(const float* input,
                                  float* output,
                                  float* col_sum,
                                  int width,
                                  int height,
                                  int radius) = nullptr;
        void (*horizontal_blur_rgba)(const float* input, float* output, int width, int height, int radius) = nullptr;
        void (*vertical_blur_rgba)(const float* input,
                                   float* output,
                                   float* col_sum,
                                   int width,
                                   int height,
                                   int radius) = nullptr;
        void (*box_filter_1ch)(const float* input,
                               float* scratch,
                               float* output,
                               float* col_sum,
                               int width,
                               int height,
                               int radius) = nullptr;
        void (*downsample_rgba_to_rgb)(const uint8_t* rgba,
                                       int stride,
                                       const int* x0,
                                       const int* x1,
                                       const float* wx,
                                       int dst_w,
                                       const int* y0,
                                       const int* y1,
                                       const float* wy,
                                       int dst_h,
                                       float* dst_rgb) = nullptr;
        void (*downsample_rgba_to_luma)(const uint8_t* rgba,
                                        int stride,
                                        const int* x0,
                                        const int* x1,
                                        const float* wx,
                                        int dst_w,
                                        const int* y0,
                                        const int* y1,
                                        const float* wy,
                                        int dst_h,
                                        float* dst_luma) = nullptr;
        void (*composite_row_from_rgb)(const uint8_t* fg_row,
                                       uint8_t* out_row,
                                       int width,
                                       const float* mask_row0,
                                       const float* mask_row1,
                                       float mask_wy,
                                       int mask_w,
                                       const int* mask_x0,
                                       const int* mask_x1,
                                       const float* mask_wx,
                                       float* mask_vrow,
                                       const float* bg_row0,
                                       const float* bg_row1,
                                       float bg_wy,
                                       int bg_w,
                                       const int* bg_x0,
                                       const int* bg_x1,
                                       const float* bg_wx,
                                       float* bg_r,
                                       float* bg_g,
                                       float* bg_b) = nullptr;
        void (*composite_row_from_rgba)(const uint8_t* fg_row,
                                        uint8_t* out_row,
                                        int width,
                                        const float* mask_row0,
                                        const float* mask_row1,
                                        float mask_wy,
                                        int mask_w,
                                        const int* mask_x0,
                                        const int* mask_x1,
                                        const float* mask_wx,
                                        float* mask_vrow,
                                        const uint8_t* bg_row0,
                                        const uint8_t* bg_row1,
                                        float bg_wy,
                                        int bg_w,
                                        const int* bg_x0,
                                        const int* bg_x1,
                                        const float* bg_wx,
                                        float* bg_r,
                                        float* bg_g,
                                        float* bg_b) = nullptr;
        void (*resize_rgba_to_planar_chw)(const uint8_t* rgba,
                                          int stride,
                                          const int* x0,
                                          const int* x1,
                                          const float* wx,
                                          int dst_w,
                                          const int* y0,
                                          const int* y1,
                                          const float* wy,
                                          int dst_h,
                                          float* dst_chw) = nullptr;
        void (*conv1x1_nchw)(const float* input,
                             const float* weights,
                             const float* bias,
                             float* output,
                             int cin,
                             int cout,
                             int spatial,
                             FusedActivation act) = nullptr;
        void (*conv1x1_q8_nchw)(const float* input,
                                const int8_t* weights_packed,
                                const float* weight_scales,
                                const int32_t* weight_col_sums,
                                const float* bias,
                                uint8_t* q_scratch,
                                float* output,
                                int cin,
                                int cout,
                                int spatial,
                                FusedActivation act) = nullptr;
        void (*depthwise_conv_nchw)(const float* input,
                                    const float* weights,
                                    const float* bias,
                                    float* output,
                                    int channels,
                                    int in_h,
                                    int in_w,
                                    int out_h,
                                    int out_w,
                                    int kh,
                                    int kw,
                                    int sh,
                                    int sw,
                                    int pad_t,
                                    int pad_l,
                                    FusedActivation act) = nullptr;
        void (*conv3x3_s2_nchw)(const float* input,
                                const float* weights,
                                const float* bias,
                                float* output,
                                int cin,
                                int cout,
                                int in_h,
                                int in_w,
                                int out_h,
                                int out_w,
                                int pad_t,
                                int pad_l,
                                FusedActivation act) = nullptr;
        void (*resize_bilinear_nchw)(const float* input,
                                     float* output,
                                     int channels,
                                     int in_h,
                                     int in_w,
                                     int out_h,
                                     int out_w,
                                     const int* x0,
                                     const int* x1,
                                     const float* wx,
                                     const int* y0,
                                     const int* y1,
                                     const float* wy) = nullptr;
        void (*add_nchw)(const float* a, const float* b, float* out, size_t count, bool relu) = nullptr;
        void (*mul_channel_nchw)(const float* input,
                                 const float* scale,
                                 float* output,
                                 int channels,
                                 size_t plane) = nullptr;
        void (*global_avg_pool_nchw)(const float* input, float* output, int channels, size_t plane) = nullptr;
        void (*guided_filter_coeffs)(const float* mean_i,
                                     const float* mean_p,
                                     const float* mean_ip,
                                     const float* mean_ii,
                                     float* out_a,
                                     float* out_b,
                                     size_t count,
                                     float eps) = nullptr;
        void (*guided_filter_ema)(const float* mean_a,
                                  const float* mean_b,
                                  const float* guide,
                                  float* ema_mask,
                                  size_t count,
                                  bool has_ema,
                                  float delta_low,
                                  float inv_delta_span,
                                  float beta_min) = nullptr;
        void (*premul_blur_row)(const float* src_rgb,
                                const float* mask_row0,
                                const float* mask_row1,
                                float mask_wy,
                                int mask_w,
                                const int* mask_x0,
                                const int* mask_x1,
                                const float* mask_wx,
                                float* mask_vrow,
                                float* dst_premul_rgba,
                                int width,
                                float suppress) = nullptr;
        void (*normalize_blur_rgb)(const float* premul_rgba,
                                   float* blurred_rgb,
                                   size_t pixels,
                                   float weight_min,
                                   float inv_blend) = nullptr;
        void (*upsample_mask_row_q15)(const float* mask_row,
                                      int mask_w,
                                      const int* x0,
                                      const int* x1,
                                      const float* wx,
                                      int width,
                                      int16_t* dst_q15) = nullptr;
        void (*upsample_rgb_row_u8)(const float* rgb_row,
                                    int bg_w,
                                    const int* x0,
                                    const int* x1,
                                    const float* wx,
                                    int width,
                                    uint8_t* dst_rgba) = nullptr;
        void (*composite_cached_blur_row)(const uint8_t* fg_row,
                                          uint8_t* out_row,
                                          int width,
                                          const int16_t* mask_row0,
                                          const int16_t* mask_row1,
                                          float mask_wy,
                                          const uint8_t* bg_row0,
                                          const uint8_t* bg_row1,
                                          float bg_wy) = nullptr;
        void (*composite_cached_replace_row)(const uint8_t* fg_row,
                                             const uint8_t* bg_row,
                                             uint8_t* out_row,
                                             int width,
                                             const int16_t* mask_row0,
                                             const int16_t* mask_row1,
                                             float mask_wy) = nullptr;
        void (*upsample_f32_row)(const float* src_row,
                                 int src_w,
                                 const int* x0,
                                 const int* x1,
                                 const float* wx,
                                 int width,
                                 float* dst) = nullptr;
        void (*eval_guided_mask_row_q15)(const uint8_t* fg_row,
                                         const float* a0,
                                         const float* a1,
                                         const float* b0,
                                         const float* b1,
                                         float wy,
                                         int width,
                                         int16_t* dst_q15) = nullptr;
    };

    // Helpers for INT8 Conv1x1 weight packing and L1-tiled activation scratch sizing.
    inline size_t conv1x1_q8_tile_spatial(int cin, int spatial) noexcept {
        if (cin <= 0 || spatial <= 0)
            return 0;
        const size_t cin_pad = (static_cast<size_t>(cin) + 3u) & ~size_t{3u};
        const size_t spatial_pad = (static_cast<size_t>(spatial) + 31u) & ~size_t{31u};
        size_t tile = (16384u / cin_pad) & ~size_t{31u};
        if (tile < 32u)
            tile = 32u;
        if (tile > 256u)
            tile = 256u;
        return spatial_pad < tile ? spatial_pad : tile;
    }

    inline size_t conv1x1_q8_scratch_bytes(int cin, int spatial) noexcept {
        if (cin <= 0 || spatial <= 0)
            return 0;
        const size_t cin_pad = (static_cast<size_t>(cin) + 3u) & ~size_t{3u};
        return conv1x1_q8_tile_spatial(cin, spatial) * cin_pad;
    }

    inline size_t conv1x1_q8_packed_weight_bytes(int cin, int cout) noexcept {
        if (cin <= 0 || cout <= 0)
            return 0;
        const size_t cin_pad = (static_cast<size_t>(cin) + 3u) & ~size_t{3u};
        return static_cast<size_t>(cout) * cin_pad;
    }

    void pack_conv1x1_weights_q8(const float* weights,
                                 int cin,
                                 int cout,
                                 int8_t* weights_packed,
                                 float* weight_scales,
                                 int32_t* weight_col_sums) noexcept;

    // Runtime CPU detection (lock-free cached).
    bool cpu_supports_dotprod() noexcept;
    bool cpu_supports_avx2_fma() noexcept;
    bool cpu_supports_avx512() noexcept;
    bool cpu_supports_avx512_vnni() noexcept;

    // Active dispatch table (respects test override if set).
    const EffectsOps& get_effects_ops() noexcept;

    SimdBackend active_simd_backend() noexcept;
} // namespace dseg::detail
