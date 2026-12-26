#include "dseg/segmenter.hpp"

#include "dseg/effects_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace dseg {
    namespace {
        constexpr uint32_t kDsegVersion = 1;
        constexpr uint32_t kUnusedTensor = 0xFFFFFFFFu;
        constexpr size_t kHeaderBytes = 40;
        constexpr size_t kTensorRecordBytes = 16;
        constexpr size_t kOpRecordBytes = 52;
        constexpr uint32_t kMaxTensors = 4096;
        constexpr uint32_t kMaxSlots = 256;
        constexpr uint32_t kMaxOps = 4096;
        constexpr uint32_t kMaxF16Elems = 32'000'000u;
        constexpr uint32_t kMaxF32Elems = 4'000'000u;
        constexpr size_t kMaxTensorElems = 4'000'000u;
        constexpr size_t kMaxArenaElems = 8'000'000u;
        constexpr float kInvSix = 1.0F / 6.0F;

        enum class OpKind : uint8_t
        {
            Conv2d = 1,
            Relu = 2,
            HardSigmoid = 3,
            HardSwish = 4,
            Mul = 5,
            Add = 6,
            ResizeBilinear = 7,
            GlobalAvgPool = 8,
            AvgPool = 9,
            Concat = 10,
            Softmax2Ch = 11,
        };

        struct TensorDesc {
            uint32_t slot = 0;
            uint32_t c = 0;
            uint32_t h = 0;
            uint32_t w = 0;
            size_t elems = 0;
        };

        struct OpDesc {
            OpKind kind = OpKind::Conv2d;
            detail::FusedActivation fuse_act = detail::FusedActivation::None;
            uint8_t kh = 0;
            uint8_t kw = 0;
            uint8_t sh = 0;
            uint8_t sw = 0;
            uint8_t pad_t = 0;
            uint8_t pad_l = 0;
            uint8_t pad_b = 0;
            uint8_t pad_r = 0;
            uint16_t groups = 0;
            uint32_t in0 = kUnusedTensor;
            uint32_t in1 = kUnusedTensor;
            uint32_t in2 = kUnusedTensor;
            uint32_t out = kUnusedTensor;
            uint32_t w_offset = 0;
            uint32_t w_count = 0;
            uint32_t b_offset = 0;
            uint32_t b_count = 0;
            float param0 = 0.0F;
            float param1 = 0.0F;
        };

        uint16_t read_u16_le(const std::byte* p) noexcept {
            const auto b0 = static_cast<uint16_t>(std::to_integer<uint8_t>(p[0]));
            const auto b1 = static_cast<uint16_t>(std::to_integer<uint8_t>(p[1]));
            return static_cast<uint16_t>(b0 | (b1 << 8));
        }

        uint32_t read_u32_le(const std::byte* p) noexcept {
            const auto b0 = static_cast<uint32_t>(std::to_integer<uint8_t>(p[0]));
            const auto b1 = static_cast<uint32_t>(std::to_integer<uint8_t>(p[1]));
            const auto b2 = static_cast<uint32_t>(std::to_integer<uint8_t>(p[2]));
            const auto b3 = static_cast<uint32_t>(std::to_integer<uint8_t>(p[3]));
            return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }

        float read_f32_le(const std::byte* p) noexcept {
            const uint32_t bits = read_u32_le(p);
            float value = 0.0F;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }

        // Portable IEEE-754 binary16 -> binary32 decode (no F16C instruction required).
        float fp16_to_fp32(uint16_t h) noexcept {
            const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
            const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
            const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
            uint32_t bits = 0;
            if (exp == 0) {
                if (mant == 0) {
                    bits = sign;
                } else {
                    uint32_t m = mant;
                    uint32_t e = 127 - 14;
                    while ((m & 0x0400u) == 0) {
                        m <<= 1;
                        --e;
                    }
                    m &= 0x03FFu;
                    bits = sign | (e << 23) | (m << 13);
                }
            } else if (exp == 31) {
                bits = sign | 0x7F800000u | (mant << 13);
            } else {
                bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
            }
            float out = 0.0F;
            std::memcpy(&out, &bits, sizeof(out));
            return out;
        }

        inline float apply_act(float v, detail::FusedActivation act) noexcept {
            switch (act) {
                case detail::FusedActivation::None:
                    return v;
                case detail::FusedActivation::Relu:
                    return v > 0.0F ? v : 0.0F;
                case detail::FusedActivation::HardSwish: {
                    const float hs = std::clamp(v * kInvSix + 0.5F, 0.0F, 1.0F);
                    return v * hs;
                }
            }
            return v;
        }

        template<size_t Size>
        struct AxisTable {
            std::array<int, Size> first{};
            std::array<int, Size> second{};
            std::array<float, Size> fraction{};
        };

        template<size_t Size>
        void prepare_axis(AxisTable<Size>& output, int input_size) {
            const double scale = static_cast<double>(input_size) / static_cast<double>(Size);
            for (size_t i = 0; i < Size; ++i) {
                const double source =
                    std::clamp((static_cast<double>(i) + 0.5) * scale - 0.5, 0.0, static_cast<double>(input_size - 1));
                const int first = static_cast<int>(source);
                output.first[i] = first;
                output.second[i] = std::min(first + 1, input_size - 1);
                output.fraction[i] = static_cast<float>(source - first);
            }
        }

        bool valid_rgba(std::span<const uint8_t> rgba, int width, int height, int stride) {
            if (width <= 0 || height <= 0 || stride <= 0)
                return false;
            const auto row_bytes = static_cast<size_t>(width) * 4;
            const auto row_stride = static_cast<size_t>(stride);
            if (row_bytes / 4 != static_cast<size_t>(width) || row_bytes > row_stride)
                return false;
            const auto last_row = static_cast<size_t>(height - 1);
            if (last_row > (std::numeric_limits<size_t>::max() - row_bytes) / row_stride)
                return false;
            return rgba.size() >= last_row * row_stride + row_bytes;
        }

        void conv_general_nchw(const float* input,
                               const float* weights,
                               const float* bias,
                               float* output,
                               int cin,
                               int cout,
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
                               detail::FusedActivation act) {
            const size_t in_plane = static_cast<size_t>(in_h) * static_cast<size_t>(in_w);
            const size_t out_plane = static_cast<size_t>(out_h) * static_cast<size_t>(out_w);
            const size_t k_plane = static_cast<size_t>(kh) * static_cast<size_t>(kw);
            for (int oc = 0; oc < cout; ++oc) {
                const float b = bias ? bias[oc] : 0.0F;
                float* out_c = output + static_cast<size_t>(oc) * out_plane;
                const float* w_oc = weights + static_cast<size_t>(oc) * static_cast<size_t>(cin) * k_plane;
                for (int oy = 0; oy < out_h; ++oy) {
                    const int iy_base = oy * sh - pad_t;
                    float* out_row = out_c + static_cast<size_t>(oy) * static_cast<size_t>(out_w);
                    for (int ox = 0; ox < out_w; ++ox) {
                        const int ix_base = ox * sw - pad_l;
                        float acc = b;
                        for (int ic = 0; ic < cin; ++ic) {
                            const float* in_ic = input + static_cast<size_t>(ic) * in_plane;
                            const float* w_k = w_oc + static_cast<size_t>(ic) * k_plane;
                            for (int ky = 0; ky < kh; ++ky) {
                                const int iy = iy_base + ky;
                                if (iy < 0 || iy >= in_h)
                                    continue;
                                const float* in_row = in_ic + static_cast<size_t>(iy) * static_cast<size_t>(in_w);
                                const float* w_row = w_k + static_cast<size_t>(ky) * static_cast<size_t>(kw);
                                for (int kx = 0; kx < kw; ++kx) {
                                    const int ix = ix_base + kx;
                                    if (ix >= 0 && ix < in_w)
                                        acc += in_row[ix] * w_row[kx];
                                }
                            }
                        }
                        out_row[ox] = apply_act(acc, act);
                    }
                }
            }
        }
    } // namespace

    struct Segmenter::Impl {
        std::vector<TensorDesc> tensors;
        std::vector<OpDesc> ops;
        std::vector<float> weights;
        std::vector<float> biases;
        std::vector<float> arena;
        std::vector<size_t> slot_offsets;
        uint32_t output_tensor_id = 0;

        AxisTable<kMaskWidth> columns{};
        AxisTable<kMaskHeight> rows{};
        int input_width = 0;
        int input_height = 0;

        // Reusable scratch index tables for ResizeBilinear (no hot-path allocs).
        std::vector<int> rz_x0;
        std::vector<int> rz_x1;
        std::vector<float> rz_wx;
        std::vector<int> rz_y0;
        std::vector<int> rz_y1;
        std::vector<float> rz_wy;

        // Optional offline-quantized INT8 Conv1x1 buffers (64-byte aligned).
        struct QuantizedConv1x1 {
            size_t w_offset = 0;
            size_t scale_offset = 0;
            size_t col_sum_offset = 0;
        };
        std::vector<int32_t> op_q8_index;
        std::vector<QuantizedConv1x1> q8_ops;
        std::vector<int8_t> q8_weights;
        size_t q8_weights_base = 0;
        std::vector<float> q8_scales;
        std::vector<int32_t> q8_col_sums;
        std::vector<uint8_t> q8_scratch;
        size_t q8_scratch_base = 0;

        size_t arena_base_offset = 0;

        float* tensor_ptr(uint32_t tid) noexcept {
            return arena.data() + arena_base_offset + slot_offsets[tensors[tid].slot];
        }
        const float* tensor_ptr(uint32_t tid) const noexcept {
            return arena.data() + arena_base_offset + slot_offsets[tensors[tid].slot];
        }

        static std::expected<std::unique_ptr<Impl>, std::string> parse_dseg(std::span<const std::byte> data,
                                                                            Options options);

        void prepare_q8_conv1x1() {
            op_q8_index.assign(ops.size(), -1);
            size_t total_w_bytes = 0;
            size_t total_oc = 0;
            size_t max_scratch = 0;

            for (size_t i = 0; i < ops.size(); ++i) {
                const OpDesc& op = ops[i];
                if (op.kind != OpKind::Conv2d || op.groups != 1 || op.kh != 1 || op.kw != 1 || op.sh != 1 ||
                    op.sw != 1 || op.pad_t != 0 || op.pad_l != 0 || op.pad_b != 0 || op.pad_r != 0)
                    continue;
                const TensorDesc& td_in0 = tensors[op.in0];
                const TensorDesc& td_out = tensors[op.out];
                if (td_in0.h != td_out.h || td_in0.w != td_out.w)
                    continue;
                const int cin = static_cast<int>(td_in0.c);
                const int cout = static_cast<int>(td_out.c);
                const int spatial = static_cast<int>(td_out.h * td_out.w);
                if (spatial < 16 || cin < 16 || cout < 16)
                    continue;

                QuantizedConv1x1 q{};
                q.w_offset = total_w_bytes;
                q.scale_offset = total_oc;
                q.col_sum_offset = total_oc;
                op_q8_index[i] = static_cast<int32_t>(q8_ops.size());
                q8_ops.push_back(q);

                const size_t w_bytes = detail::conv1x1_q8_packed_weight_bytes(cin, cout);
                total_w_bytes += (w_bytes + 63u) & ~size_t{63u};
                total_oc += static_cast<size_t>(cout);
                max_scratch = std::max(max_scratch, detail::conv1x1_q8_scratch_bytes(cin, spatial));
            }

            if (q8_ops.empty())
                return;

            q8_weights.assign(total_w_bytes + 64u, 0);
            const auto w_addr = reinterpret_cast<uintptr_t>(q8_weights.data());
            const size_t w_mis = static_cast<size_t>(w_addr & 63u);
            q8_weights_base = w_mis == 0u ? 0u : (64u - w_mis);

            q8_scales.assign(total_oc, 0.0F);
            q8_col_sums.assign(total_oc, 0);

            q8_scratch.assign(max_scratch + 64u, 0);
            const auto s_addr = reinterpret_cast<uintptr_t>(q8_scratch.data());
            const size_t s_mis = static_cast<size_t>(s_addr & 63u);
            q8_scratch_base = s_mis == 0u ? 0u : (64u - s_mis);

            for (size_t i = 0; i < ops.size(); ++i) {
                const int32_t qi = op_q8_index[i];
                if (qi < 0)
                    continue;
                const OpDesc& op = ops[i];
                const TensorDesc& td_in0 = tensors[op.in0];
                const TensorDesc& td_out = tensors[op.out];
                const QuantizedConv1x1& q = q8_ops[static_cast<size_t>(qi)];
                detail::pack_conv1x1_weights_q8(weights.data() + op.w_offset,
                                                static_cast<int>(td_in0.c),
                                                static_cast<int>(td_out.c),
                                                q8_weights.data() + q8_weights_base + q.w_offset,
                                                q8_scales.data() + q.scale_offset,
                                                q8_col_sums.data() + q.col_sum_offset);
            }
        }

        void resize_input(std::span<const uint8_t> rgba, int width, int height, int stride) {
            if (width != input_width) {
                prepare_axis(columns, width);
                input_width = width;
            }
            if (height != input_height) {
                prepare_axis(rows, height);
                input_height = height;
            }
            detail::get_effects_ops().resize_rgba_to_planar_chw(rgba.data(),
                                                                stride,
                                                                columns.first.data(),
                                                                columns.second.data(),
                                                                columns.fraction.data(),
                                                                kMaskWidth,
                                                                rows.first.data(),
                                                                rows.second.data(),
                                                                rows.fraction.data(),
                                                                kMaskHeight,
                                                                tensor_ptr(0));
        }

        void run_graph() {
            const auto& kops = detail::get_effects_ops();
            for (size_t op_idx = 0; op_idx < ops.size(); ++op_idx) {
                const OpDesc& op = ops[op_idx];
                const TensorDesc& td_in0 = tensors[op.in0];
                const TensorDesc& td_out = tensors[op.out];
                const float* in0 = tensor_ptr(op.in0);
                float* out = tensor_ptr(op.out);

                switch (op.kind) {
                    case OpKind::Conv2d: {
                        const float* w = weights.data() + op.w_offset;
                        const float* b = op.b_count > 0 ? (biases.data() + op.b_offset) : nullptr;
                        if (op.groups == 1 && op.kh == 1 && op.kw == 1 && op.sh == 1 && op.sw == 1 && op.pad_t == 0 &&
                            op.pad_l == 0 && op.pad_b == 0 && op.pad_r == 0 && td_in0.h == td_out.h &&
                            td_in0.w == td_out.w) {
                            const int32_t qi = op_idx < op_q8_index.size() ? op_q8_index[op_idx] : -1;
                            if (qi >= 0) {
                                const QuantizedConv1x1& q = q8_ops[static_cast<size_t>(qi)];
                                kops.conv1x1_q8_nchw(in0,
                                                     q8_weights.data() + q8_weights_base + q.w_offset,
                                                     q8_scales.data() + q.scale_offset,
                                                     q8_col_sums.data() + q.col_sum_offset,
                                                     b,
                                                     q8_scratch.data() + q8_scratch_base,
                                                     out,
                                                     static_cast<int>(td_in0.c),
                                                     static_cast<int>(td_out.c),
                                                     static_cast<int>(td_out.h * td_out.w),
                                                     op.fuse_act);
                            } else {
                                kops.conv1x1_nchw(in0,
                                                  w,
                                                  b,
                                                  out,
                                                  static_cast<int>(td_in0.c),
                                                  static_cast<int>(td_out.c),
                                                  static_cast<int>(td_out.h * td_out.w),
                                                  op.fuse_act);
                            }
                        } else if (op.groups == td_in0.c && td_in0.c == td_out.c) {
                            kops.depthwise_conv_nchw(in0,
                                                     w,
                                                     b,
                                                     out,
                                                     static_cast<int>(td_in0.c),
                                                     static_cast<int>(td_in0.h),
                                                     static_cast<int>(td_in0.w),
                                                     static_cast<int>(td_out.h),
                                                     static_cast<int>(td_out.w),
                                                     op.kh,
                                                     op.kw,
                                                     op.sh,
                                                     op.sw,
                                                     op.pad_t,
                                                     op.pad_l,
                                                     op.fuse_act);
                        } else if (op.groups == 1 && op.kh == 3 && op.kw == 3 && op.sh == 2 && op.sw == 2) {
                            kops.conv3x3_s2_nchw(in0,
                                                 w,
                                                 b,
                                                 out,
                                                 static_cast<int>(td_in0.c),
                                                 static_cast<int>(td_out.c),
                                                 static_cast<int>(td_in0.h),
                                                 static_cast<int>(td_in0.w),
                                                 static_cast<int>(td_out.h),
                                                 static_cast<int>(td_out.w),
                                                 op.pad_t,
                                                 op.pad_l,
                                                 op.fuse_act);
                        } else {
                            conv_general_nchw(in0,
                                              w,
                                              b,
                                              out,
                                              static_cast<int>(td_in0.c),
                                              static_cast<int>(td_out.c),
                                              static_cast<int>(td_in0.h),
                                              static_cast<int>(td_in0.w),
                                              static_cast<int>(td_out.h),
                                              static_cast<int>(td_out.w),
                                              op.kh,
                                              op.kw,
                                              op.sh,
                                              op.sw,
                                              op.pad_t,
                                              op.pad_l,
                                              op.fuse_act);
                        }
                        break;
                    }
                    case OpKind::Relu: {
                        for (size_t i = 0; i < td_out.elems; ++i) out[i] = in0[i] > 0.0F ? in0[i] : 0.0F;
                        break;
                    }
                    case OpKind::HardSigmoid: {
                        for (size_t i = 0; i < td_out.elems; ++i)
                            out[i] = std::clamp(in0[i] * op.param0 + op.param1, 0.0F, 1.0F);
                        break;
                    }
                    case OpKind::HardSwish: {
                        for (size_t i = 0; i < td_out.elems; ++i) {
                            const float v = in0[i];
                            out[i] = v * std::clamp(v * kInvSix + 0.5F, 0.0F, 1.0F);
                        }
                        break;
                    }
                    case OpKind::Mul: {
                        const TensorDesc& td_in1 = tensors[op.in1];
                        const float* in1 = tensor_ptr(op.in1);
                        if (td_in1.h == 1 && td_in1.w == 1 && (td_in0.h > 1 || td_in0.w > 1)) {
                            const size_t plane = static_cast<size_t>(td_in0.h) * static_cast<size_t>(td_in0.w);
                            kops.mul_channel_nchw(in0, in1, out, static_cast<int>(td_in0.c), plane);
                        } else {
                            for (size_t i = 0; i < td_out.elems; ++i) out[i] = in0[i] * in1[i];
                        }
                        break;
                    }
                    case OpKind::Add: {
                        const float* in1 = tensor_ptr(op.in1);
                        kops.add_nchw(in0, in1, out, td_out.elems, op.fuse_act == detail::FusedActivation::Relu);
                        break;
                    }
                    case OpKind::ResizeBilinear: {
                        rz_x0.resize(td_out.w);
                        rz_x1.resize(td_out.w);
                        rz_wx.resize(td_out.w);
                        rz_y0.resize(td_out.h);
                        rz_y1.resize(td_out.h);
                        rz_wy.resize(td_out.h);
                        const float sx = static_cast<float>(td_in0.w) / static_cast<float>(td_out.w);
                        const float sy = static_cast<float>(td_in0.h) / static_cast<float>(td_out.h);
                        for (uint32_t x = 0; x < td_out.w; ++x) {
                            const float src = std::clamp((static_cast<float>(x) + 0.5F) * sx - 0.5F,
                                                         0.0F,
                                                         static_cast<float>(td_in0.w - 1));
                            const int f = static_cast<int>(src);
                            rz_x0[x] = f;
                            rz_x1[x] = std::min(f + 1, static_cast<int>(td_in0.w) - 1);
                            rz_wx[x] = src - static_cast<float>(f);
                        }
                        for (uint32_t y = 0; y < td_out.h; ++y) {
                            const float src = std::clamp((static_cast<float>(y) + 0.5F) * sy - 0.5F,
                                                         0.0F,
                                                         static_cast<float>(td_in0.h - 1));
                            const int f = static_cast<int>(src);
                            rz_y0[y] = f;
                            rz_y1[y] = std::min(f + 1, static_cast<int>(td_in0.h) - 1);
                            rz_wy[y] = src - static_cast<float>(f);
                        }
                        kops.resize_bilinear_nchw(in0,
                                                  out,
                                                  static_cast<int>(td_in0.c),
                                                  static_cast<int>(td_in0.h),
                                                  static_cast<int>(td_in0.w),
                                                  static_cast<int>(td_out.h),
                                                  static_cast<int>(td_out.w),
                                                  rz_x0.data(),
                                                  rz_x1.data(),
                                                  rz_wx.data(),
                                                  rz_y0.data(),
                                                  rz_y1.data(),
                                                  rz_wy.data());
                        break;
                    }
                    case OpKind::GlobalAvgPool: {
                        const size_t plane = static_cast<size_t>(td_in0.h) * static_cast<size_t>(td_in0.w);
                        kops.global_avg_pool_nchw(in0, out, static_cast<int>(td_in0.c), plane);
                        break;
                    }
                    case OpKind::AvgPool: {
                        const size_t in_plane = static_cast<size_t>(td_in0.h) * static_cast<size_t>(td_in0.w);
                        const size_t out_plane = static_cast<size_t>(td_out.h) * static_cast<size_t>(td_out.w);
                        const float inv = 1.0F / static_cast<float>(static_cast<int>(op.kh) * static_cast<int>(op.kw));
                        for (uint32_t c = 0; c < td_in0.c; ++c) {
                            const float* in_c = in0 + static_cast<size_t>(c) * in_plane;
                            float* out_c = out + static_cast<size_t>(c) * out_plane;
                            for (uint32_t oy = 0; oy < td_out.h; ++oy) {
                                const uint32_t iy0 = oy * op.sh;
                                for (uint32_t ox = 0; ox < td_out.w; ++ox) {
                                    const uint32_t ix0 = ox * op.sw;
                                    float sum = 0.0F;
                                    for (uint32_t ky = 0; ky < op.kh; ++ky) {
                                        const float* row = in_c + static_cast<size_t>(iy0 + ky) * td_in0.w;
                                        for (uint32_t kx = 0; kx < op.kw; ++kx) sum += row[ix0 + kx];
                                    }
                                    out_c[static_cast<size_t>(oy) * td_out.w + ox] = sum * inv;
                                }
                            }
                        }
                        break;
                    }
                    case OpKind::Concat: {
                        size_t offset = 0;
                        const std::array<uint32_t, 3> ins{op.in0, op.in1, op.in2};
                        for (uint32_t tid : ins) {
                            if (tid == kUnusedTensor)
                                continue;
                            const size_t n = tensors[tid].elems;
                            std::memcpy(out + offset, tensor_ptr(tid), n * sizeof(float));
                            offset += n;
                        }
                        break;
                    }
                    case OpKind::Softmax2Ch: {
                        const size_t plane = static_cast<size_t>(td_in0.h) * static_cast<size_t>(td_in0.w);
                        const float* bg = in0;
                        const float* fg = in0 + plane;
                        for (size_t i = 0; i < plane; ++i) {
                            const float diff = bg[i] - fg[i];
                            out[i] = 1.0F / (1.0F + std::exp(diff));
                        }
                        break;
                    }
                }
            }
        }
    };

    std::expected<std::unique_ptr<Segmenter::Impl>, std::string>
    Segmenter::Impl::parse_dseg(std::span<const std::byte> data, Options options) {
        if (data.size() < kHeaderBytes)
            return std::unexpected("Camera segmentation model header is truncated");
        if (std::to_integer<char>(data[0]) != 'D' || std::to_integer<char>(data[1]) != 'S' ||
            std::to_integer<char>(data[2]) != 'E' || std::to_integer<char>(data[3]) != 'G')
            return std::unexpected("Camera segmentation model magic is invalid");

        const uint32_t version = read_u32_le(data.data() + 4);
        const uint32_t in_w = read_u32_le(data.data() + 8);
        const uint32_t in_h = read_u32_le(data.data() + 12);
        const uint32_t num_tensors = read_u32_le(data.data() + 16);
        const uint32_t num_slots = read_u32_le(data.data() + 20);
        const uint32_t num_ops = read_u32_le(data.data() + 24);
        const uint32_t num_f16 = read_u32_le(data.data() + 28);
        const uint32_t num_f32 = read_u32_le(data.data() + 32);
        const uint32_t output_tid = read_u32_le(data.data() + 36);

        if (version != kDsegVersion)
            return std::unexpected("Camera segmentation model version is unsupported");
        if (in_w != static_cast<uint32_t>(Segmenter::kMaskWidth) ||
            in_h != static_cast<uint32_t>(Segmenter::kMaskHeight))
            return std::unexpected("Camera segmentation model input dimensions are unsupported");
        if (num_tensors < 2 || num_tensors > kMaxTensors || num_slots < 2 || num_slots > kMaxSlots || num_ops == 0 ||
            num_ops > kMaxOps || num_f16 > kMaxF16Elems || num_f32 > kMaxF32Elems || output_tid == 0 ||
            output_tid >= num_tensors)
            return std::unexpected("Camera segmentation model header limits are invalid");

        const uint64_t expected_bytes = static_cast<uint64_t>(kHeaderBytes) +
                                        static_cast<uint64_t>(num_tensors) * kTensorRecordBytes +
                                        static_cast<uint64_t>(num_ops) * kOpRecordBytes +
                                        static_cast<uint64_t>(num_f16) * 2u + static_cast<uint64_t>(num_f32) * 4u;
        if (expected_bytes != data.size())
            return std::unexpected("Camera segmentation model byte size does not match header");

        auto impl = std::make_unique<Segmenter::Impl>();
        impl->output_tensor_id = output_tid;
        impl->tensors.resize(num_tensors);
        std::vector<size_t> slot_sizes(num_slots, 0);

        size_t cursor = kHeaderBytes;
        for (uint32_t i = 0; i < num_tensors; ++i) {
            TensorDesc td{};
            td.slot = read_u32_le(data.data() + cursor + 0);
            td.c = read_u32_le(data.data() + cursor + 4);
            td.h = read_u32_le(data.data() + cursor + 8);
            td.w = read_u32_le(data.data() + cursor + 12);
            cursor += kTensorRecordBytes;

            if (td.slot >= num_slots || td.c == 0 || td.h == 0 || td.w == 0)
                return std::unexpected("Camera segmentation model tensor descriptor is invalid");
            if (td.c > kMaxTensorElems || td.h > kMaxTensorElems || td.w > kMaxTensorElems)
                return std::unexpected("Camera segmentation model tensor exceeds element limit");
            const uint64_t ch = static_cast<uint64_t>(td.c) * td.h;
            if (ch > kMaxTensorElems || ch > kMaxTensorElems / td.w)
                return std::unexpected("Camera segmentation model tensor exceeds element limit");
            const uint64_t elems = ch * td.w;
            td.elems = static_cast<size_t>(elems);
            slot_sizes[td.slot] = std::max(slot_sizes[td.slot], td.elems);
            impl->tensors[i] = td;
        }

        if (impl->tensors[0].slot != 0 || impl->tensors[0].c != 3 || impl->tensors[0].h != in_h ||
            impl->tensors[0].w != in_w)
            return std::unexpected("Camera segmentation model input tensor shape is invalid");
        const auto& out_td = impl->tensors[output_tid];
        if (out_td.slot != 1 || out_td.c != 1 || out_td.h != in_h || out_td.w != in_w)
            return std::unexpected("Camera segmentation model output tensor shape is invalid");

        impl->slot_offsets.resize(num_slots);
        size_t logical_arena = 0;
        size_t total_arena = 0;
        for (uint32_t s = 0; s < num_slots; ++s) {
            if (slot_sizes[s] > kMaxArenaElems - logical_arena)
                return std::unexpected("Camera segmentation model arena exceeds memory limit");
            logical_arena += slot_sizes[s];
            impl->slot_offsets[s] = total_arena;
            total_arena += (slot_sizes[s] + 15u) & ~size_t{15u};
        }

        // Each op produces a new tensor. Reusing its slot invalidates the previous occupant.
        std::vector<uint32_t> live(num_slots, kUnusedTensor);
        std::vector<bool> produced(num_tensors);
        live[0] = 0;
        produced[0] = true;
        impl->ops.resize(num_ops);
        for (uint32_t i = 0; i < num_ops; ++i) {
            const std::byte* p = data.data() + cursor;
            cursor += kOpRecordBytes;
            const uint8_t kind_raw = std::to_integer<uint8_t>(p[0]);
            const uint8_t act_raw = std::to_integer<uint8_t>(p[1]);
            if (kind_raw < static_cast<uint8_t>(OpKind::Conv2d) ||
                kind_raw > static_cast<uint8_t>(OpKind::Softmax2Ch) || act_raw > 2)
                return std::unexpected("Camera segmentation model operator kind or activation is invalid");

            OpDesc op{};
            op.kind = static_cast<OpKind>(kind_raw);
            op.fuse_act = static_cast<detail::FusedActivation>(act_raw);
            op.kh = std::to_integer<uint8_t>(p[2]);
            op.kw = std::to_integer<uint8_t>(p[3]);
            op.sh = std::to_integer<uint8_t>(p[4]);
            op.sw = std::to_integer<uint8_t>(p[5]);
            op.pad_t = std::to_integer<uint8_t>(p[6]);
            op.pad_l = std::to_integer<uint8_t>(p[7]);
            op.pad_b = std::to_integer<uint8_t>(p[8]);
            op.pad_r = std::to_integer<uint8_t>(p[9]);
            op.groups = read_u16_le(p + 10);
            op.in0 = read_u32_le(p + 12);
            op.in1 = read_u32_le(p + 16);
            op.in2 = read_u32_le(p + 20);
            op.out = read_u32_le(p + 24);
            op.w_offset = read_u32_le(p + 28);
            op.w_count = read_u32_le(p + 32);
            op.b_offset = read_u32_le(p + 36);
            op.b_count = read_u32_le(p + 40);
            op.param0 = read_f32_le(p + 44);
            op.param1 = read_f32_le(p + 48);

            if (!std::isfinite(op.param0) || !std::isfinite(op.param1))
                return std::unexpected("Non-finite operator parameter");
            if (op.out >= num_tensors || produced[op.out])
                return std::unexpected("Invalid or duplicate operator output");
            const auto& t_out = impl->tensors[op.out];
            const bool multi = op.kind == OpKind::Mul || op.kind == OpKind::Add || op.kind == OpKind::Concat;
            if (op.in0 == kUnusedTensor || multi != (op.in1 != kUnusedTensor) ||
                (op.kind != OpKind::Concat && op.in2 != kUnusedTensor))
                return std::unexpected("Invalid operator input count");
            for (const auto tid : {op.in0, op.in1, op.in2}) {
                if (tid == kUnusedTensor)
                    continue;
                if (tid >= num_tensors)
                    return std::unexpected("Operator input index out of bounds");
                const auto slot = impl->tensors[tid].slot;
                if (live[slot] != tid || slot == t_out.slot)
                    return std::unexpected("Undefined, overwritten or aliased operator input");
            }
            const auto& t_in0 = impl->tensors[op.in0];
            const bool add_relu = op.kind == OpKind::Add && op.fuse_act == detail::FusedActivation::Relu;
            if (op.kind != OpKind::Conv2d &&
                ((act_raw && !add_relu) || op.w_offset || op.b_offset || op.w_count || op.b_count))
                return std::unexpected("Unexpected weights or activation");
            if (op.kind != OpKind::Conv2d && (op.pad_t || op.pad_l || op.pad_b || op.pad_r || op.groups))
                return std::unexpected("Unexpected padding or groups");
            if (op.kind != OpKind::Conv2d && op.kind != OpKind::AvgPool && (op.kh || op.kw || op.sh || op.sw))
                return std::unexpected("Unexpected kernel size or stride");

            switch (op.kind) {
                case OpKind::Conv2d: {
                    if (op.kh == 0 || op.kw == 0 || op.sh == 0 || op.sw == 0 || op.groups == 0)
                        return std::unexpected("Camera segmentation Conv2d parameters are invalid");
                    const bool is_standard = op.groups == 1;
                    const bool is_depthwise = op.groups == t_in0.c && t_in0.c == t_out.c;
                    if (!is_standard && !is_depthwise)
                        return std::unexpected("Camera segmentation Conv2d group count is unsupported");
                    const uint64_t padded_h = uint64_t{t_in0.h} + op.pad_t + op.pad_b;
                    const uint64_t padded_w = uint64_t{t_in0.w} + op.pad_l + op.pad_r;
                    if (padded_h < op.kh || padded_w < op.kw || (padded_h - op.kh) / op.sh + 1 != t_out.h ||
                        (padded_w - op.kw) / op.sw + 1 != t_out.w)
                        return std::unexpected("Camera segmentation Conv2d spatial dimensions mismatch");
                    const uint64_t expected_w = static_cast<uint64_t>(t_out.c) * (t_in0.c / op.groups) * op.kh * op.kw;
                    if (expected_w != op.w_count || static_cast<uint64_t>(op.w_offset) + op.w_count > num_f16)
                        return std::unexpected("Camera segmentation Conv2d weights bounds mismatch");
                    if ((op.b_count && op.b_count != t_out.c) || uint64_t{op.b_offset} + op.b_count > num_f32)
                        return std::unexpected("Camera segmentation Conv2d bias bounds mismatch");
                    break;
                }
                case OpKind::Relu:
                case OpKind::HardSigmoid:
                case OpKind::HardSwish: {
                    if (t_in0.c != t_out.c || t_in0.h != t_out.h || t_in0.w != t_out.w)
                        return std::unexpected("Camera segmentation activation tensor shapes mismatch");
                    break;
                }
                case OpKind::Mul: {
                    const auto& t_in1 = impl->tensors[op.in1];
                    const bool same = t_in0.c == t_in1.c && t_in0.h == t_in1.h && t_in0.w == t_in1.w;
                    const bool channel_bc = t_in0.c == t_in1.c && t_in1.h == 1 && t_in1.w == 1;
                    if ((!same && !channel_bc) || t_in0.c != t_out.c || t_in0.h != t_out.h || t_in0.w != t_out.w)
                        return std::unexpected("Camera segmentation Mul tensor shapes mismatch");
                    break;
                }
                case OpKind::Add: {
                    const auto& t_in1 = impl->tensors[op.in1];
                    if (t_in0.c != t_in1.c || t_in0.h != t_in1.h || t_in0.w != t_in1.w || t_in0.c != t_out.c ||
                        t_in0.h != t_out.h || t_in0.w != t_out.w)
                        return std::unexpected("Camera segmentation Add tensor shapes mismatch");
                    break;
                }
                case OpKind::ResizeBilinear: {
                    if (t_in0.c != t_out.c)
                        return std::unexpected("Camera segmentation ResizeBilinear channels mismatch");
                    break;
                }
                case OpKind::GlobalAvgPool: {
                    if (t_in0.c != t_out.c || t_out.h != 1 || t_out.w != 1)
                        return std::unexpected("Camera segmentation GlobalAvgPool output shape is invalid");
                    break;
                }
                case OpKind::AvgPool: {
                    if (op.kh == 0 || op.kw == 0 || op.sh == 0 || op.sw == 0 || t_in0.c != t_out.c)
                        return std::unexpected("Camera segmentation AvgPool parameters are invalid");
                    const uint64_t req_h = static_cast<uint64_t>(t_out.h - 1) * op.sh + op.kh;
                    const uint64_t req_w = static_cast<uint64_t>(t_out.w - 1) * op.sw + op.kw;
                    if (req_h > t_in0.h || req_w > t_in0.w)
                        return std::unexpected("Camera segmentation AvgPool exceeds input spatial bounds");
                    break;
                }
                case OpKind::Concat: {
                    uint64_t total_c = t_in0.c;
                    const std::array<uint32_t, 2> extras{op.in1, op.in2};
                    for (uint32_t tid : extras) {
                        if (tid == kUnusedTensor)
                            continue;
                        const auto& t = impl->tensors[tid];
                        if (t.h != t_in0.h || t.w != t_in0.w)
                            return std::unexpected("Camera segmentation Concat input geometry or slot is invalid");
                        total_c += t.c;
                    }
                    if (total_c != t_out.c || t_out.h != t_in0.h || t_out.w != t_in0.w)
                        return std::unexpected("Camera segmentation Concat output shape mismatch");
                    break;
                }
                case OpKind::Softmax2Ch: {
                    if (t_in0.c != 2 || t_out.c != 1 || t_in0.h != t_out.h || t_in0.w != t_out.w)
                        return std::unexpected("Camera segmentation Softmax2Ch tensor shapes mismatch");
                    break;
                }
            }
            live[t_out.slot] = op.out;
            produced[op.out] = true;
            impl->ops[i] = op;
        }
        if (live[out_td.slot] != output_tid)
            return std::unexpected("Missing or overwritten output tensor");

        impl->weights.resize(num_f16);
        for (uint32_t i = 0; i < num_f16; ++i) {
            const float v = fp16_to_fp32(read_u16_le(data.data() + cursor));
            cursor += 2;
            if (!std::isfinite(v))
                return std::unexpected("Camera segmentation model contains non-finite weights");
            impl->weights[i] = v;
        }

        impl->biases.resize(num_f32);
        for (uint32_t i = 0; i < num_f32; ++i) {
            const float v = read_f32_le(data.data() + cursor);
            cursor += 4;
            if (!std::isfinite(v))
                return std::unexpected("Camera segmentation model contains non-finite biases");
            impl->biases[i] = v;
        }

        impl->arena.assign(total_arena + 16u, 0.0F);
        const auto addr = reinterpret_cast<uintptr_t>(impl->arena.data());
        const size_t misalign = static_cast<size_t>(addr & 63u);
        impl->arena_base_offset = misalign == 0 ? 0u : (64u - misalign) / sizeof(float);
        if (options.quantize_int8)
            impl->prepare_q8_conv1x1();
        return impl;
    }

    std::expected<void, std::string> Segmenter::resize_input(std::span<const uint8_t> rgba,
                                                             int width,
                                                             int height,
                                                             int stride,
                                                             std::span<float> rgb_chw) {
        if (!valid_rgba(rgba, width, height, stride))
            return std::unexpected("Camera segmentation RGBA geometry or buffer size is invalid");
        if (rgb_chw.size() != 3 * kMaskPixels)
            return std::unexpected("Camera segmentation input tensor buffer size is invalid");
        AxisTable<kMaskWidth> columns{};
        AxisTable<kMaskHeight> rows{};
        prepare_axis(columns, width);
        prepare_axis(rows, height);
        detail::get_effects_ops().resize_rgba_to_planar_chw(rgba.data(),
                                                            stride,
                                                            columns.first.data(),
                                                            columns.second.data(),
                                                            columns.fraction.data(),
                                                            kMaskWidth,
                                                            rows.first.data(),
                                                            rows.second.data(),
                                                            rows.fraction.data(),
                                                            kMaskHeight,
                                                            rgb_chw.data());
        return {};
    }

    Segmenter::Segmenter(std::unique_ptr<Impl> impl)
        : impl_(std::move(impl)) {}

    Segmenter::~Segmenter() = default;

    std::expected<std::unique_ptr<Segmenter>, std::string> Segmenter::create(std::span<const std::byte> model) {
        return create(model, Options{});
    }

    std::expected<std::unique_ptr<Segmenter>, std::string> Segmenter::create(std::span<const std::byte> model,
                                                                             Options options) {
        if (model.empty())
            return std::unexpected("Camera segmentation model is empty");
#if defined(__cpp_exceptions)
        try {
#endif
            auto parsed = Impl::parse_dseg(model, options);
            if (!parsed)
                return std::unexpected(std::move(parsed.error()));
            return std::unique_ptr<Segmenter>(new Segmenter(std::move(*parsed)));
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera segmentation buffers");
        } catch (const std::exception& error) {
            return std::unexpected(std::string("Cannot initialize camera segmentation: ") + error.what());
        }
#endif
    }

    std::expected<std::span<const float>, std::string>
    Segmenter::process(std::span<const uint8_t> rgba, int width, int height, int stride) {
        if (!valid_rgba(rgba, width, height, stride))
            return std::unexpected("Camera segmentation RGBA geometry or buffer size is invalid");
#if defined(__cpp_exceptions)
        try {
#endif
            impl_->resize_input(rgba, width, height, stride);
            impl_->run_graph();
            float* out = impl_->tensor_ptr(impl_->output_tensor_id);
            if (!detail::get_effects_ops().all_finite(out, kMaskPixels))
                return std::unexpected("Camera segmentation produced a non-finite mask");
            for (size_t i = 0; i < kMaskPixels; ++i) out[i] = std::clamp(out[i], 0.0F, 1.0F);
            return std::span<const float>(out, kMaskPixels);
#if defined(__cpp_exceptions)
        } catch (const std::bad_alloc&) {
            return std::unexpected("Cannot allocate camera segmentation scratch buffers");
        } catch (const std::exception& error) {
            return std::unexpected(std::string("Cannot segment camera frame: ") + error.what());
        }
#endif
    }

} // namespace dseg
