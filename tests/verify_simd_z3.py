#!/usr/bin/env python3
"""Bit-vector and SMT obligations for pixel, lane, bounds, and RTCD #UD-freedom in dseg."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

z = None

OBJECT_HEADER_RE = re.compile(r"^(?:[^\s:(]+\()?([^\s:()]+\.o)\)?:\s+file format")
SYMBOL_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
COMMENT_RE = re.compile(r"\s*#.*$")
HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")


def prove(label, reference, actual, mutant, *assumptions):
    for candidate, required in ((actual, z.unsat), (mutant, z.sat)):
        solver = z.Solver()
        solver.add(*assumptions, reference != candidate)
        status = solver.check()
        if status != required:
            raise SystemExit(f"{label} expected {required}, got {status}")
        if status == z.sat:
            print(label, "UNSAT, mutant SAT", solver.model())


def pixels():
    # The same 32-bit lane is repeated independently four or eight times.
    p = z.BitVec("pixel", 32)
    for shift in (0, 8, 16):
        byte = z.Extract(shift + 7, shift, p)
        lane = z.LShR(p, shift)
        prove(f"extract byte {shift // 8}", z.ZeroExt(24, byte), lane & 255, lane & 127)
    r, g, b = z.BitVecs("c0 c1 c2", 8)
    x, y, w = (z.ZeroExt(24, v) for v in (r, g, b))
    ref = z.Concat(z.BitVecVal(255, 8), b, g, r)
    packed = x | (y << 8) | (w << 16) | 0xff000000
    prove("pack opaque pixel", ref, packed, x | (y << 8) | (w << 15) | 0xff000000)

    # Exact IEEE binary32 conversion of each unpacked byte and back.
    fp = z.fpSignedToFP(z.RNE(), x, z.Float32())
    roundtrip = z.fpToSBV(z.RTZ(), fp, z.BitVecSort(32))
    prove("byte to float and back", x, roundtrip, roundtrip & 0x7f)

    bits = z.BitVec("bits", 32)
    finite = z.ULT(bits & 0x7fffffff, 0x7f800000)
    prove("all_finite exponent", finite, bits & 0x7f800000 != 0x7f800000,
          bits & 0x7f000000 != 0x7f000000)


def blend():
    # For byte colors and alpha=a/256 all products and sums are exact in
    # binary32 (at most 17 significant bits). Arbitrary floats use differential tests.
    f, b = z.BitVecs("fg bg", 8)
    a = z.BitVec("coverage", 9)
    fg, bg, alpha = z.ZeroExt(24, f), z.ZeroExt(24, b), z.ZeroExt(23, a)
    weighted = fg * alpha + bg * (256 - alpha)
    simd = (bg << 8) + (fg - bg) * alpha
    prove("alpha interpolation Q8", weighted, simd, simd + bg, z.ULE(a, 256))

    # Signed Q8 values, including underflow, overflow and ties at exactly 0.5.
    value = z.SignExt(12, z.BitVec("value", 20))
    rounded = (value >> 8) + z.ZeroExt(31, z.Extract(7, 7, value))
    ref = z.If(rounded > 255, 255, z.If(rounded < 0, 0, rounded))
    clamped = z.If(value < 0, 0, z.If(value > 255 * 256, 255 * 256, value))
    prove("clamp and round Q8", ref, z.LShR(clamped + 128, 8), z.LShR(clamped + 127, 8))


def stride2():
    # load_stride2_avx2 shuffles two 128-bit halves independently, then permutes qwords.
    data = z.BitVec("lanes", 512)
    lanes = [z.Extract(32*i+31, 32*i, data) for i in range(16)]
    shuffled = []
    for base in (0, 4):
        for i in range(4):
            source = base + (8 if i >= 2 else 0)
            shuffled.append(lanes[source + ((0x88 >> (2*i)) & 3)])
    pairs = [z.Concat(shuffled[i+1], shuffled[i]) for i in range(0, 8, 2)]

    def permute(imm):
        return z.Concat(*[pairs[(imm >> (2*i)) & 3] for i in reversed(range(4))])

    prove("stride-2 lane order", z.Concat(*reversed(lanes[::2])), permute(0xd8), permute(0xe4))


def fp16_decode():
    # Portable fp16_to_fp32 in src/segmenter.cpp vs IEEE-754 binary16 -> binary32
    # across all 2^16 bit patterns (normals, subnormals, +-0, +-Inf, NaN).
    h = z.BitVec("h", 16)
    h32 = z.ZeroExt(16, h)
    sign = (h32 & 0x8000) << 16
    exp = z.LShR(h32, 10) & 0x1F
    mant = h32 & 0x03FF

    def decode_bits(subnormal_bias):
        m = mant
        e = z.BitVecVal(subnormal_bias, 32)
        for _ in range(10):
            need = (m & 0x0400) == 0
            m = z.If(need, m << 1, m)
            e = z.If(need, e - 1, e)
        sub = sign | (e << 23) | ((m & 0x03FF) << 13)
        zero_or_sub = z.If(mant == 0, sign, sub)
        inf_or_nan = sign | 0x7F800000 | (mant << 13)
        normal = sign | ((exp + (127 - 15)) << 23) | (mant << 13)
        return z.If(exp == 0, zero_or_sub, z.If(exp == 31, inf_or_nan, normal))

    ref_fp = z.fpFPToFP(z.RNE(), z.fpBVToFP(h, z.Float16()), z.Float32())
    ref_bits = z.fpToIEEEBV(ref_fp)
    is_nan = z.And(exp == 31, mant != 0)

    actual_bits = decode_bits(127 - 14)
    mutant_bits = decode_bits(127 - 15)
    # Non-NaN inputs match IEEE binary32 bit-for-bit; NaN inputs decode to NaN.
    actual_eq = z.If(is_nan, z.fpIsNaN(z.fpBVToFP(actual_bits, z.Float32())), actual_bits == ref_bits)
    mutant_eq = z.If(is_nan, z.fpIsNaN(z.fpBVToFP(mutant_bits, z.Float32())), mutant_bits == ref_bits)
    prove("fp16_to_fp32 exact IEEE-754", z.BoolVal(True), actual_eq, mutant_eq)


def stride2_bounds():
    # Safe loop bounds for 16-float load_stride2_avx2 in conv3x3_s2_nchw_avx2 and
    # stride-2 depthwise_conv_nchw_avx2 (src/effects_simd_avx2.cpp).
    in_w, out_w, kw, pad_l, ox, kx, lane = z.BitVecs("in_w out_w kw pad_l ox kx lane", 32)

    def bv_min(a, b):
        return z.If(a <= b, a, b)

    def bv_max(a, b):
        return z.If(a >= b, a, b)

    def bv_clamp(v, lo, hi):
        return bv_max(lo, bv_min(hi, v))

    def safe_check(extra_slack):
        x_beg = bv_clamp((pad_l + 1) / 2, z.BitVecVal(0, 32), out_w)
        x_end = bv_max(x_beg, bv_min(out_w, (in_w + 1 + extra_slack - kw + pad_l) / 2))
        ix = (ox * 2 - pad_l) + kx + lane
        in_loop = z.And(ox >= x_beg, ox <= x_end - 8)
        in_bounds = z.And(ix >= 0, ix < in_w, ox >= 0, ox + 7 < out_w)
        return z.Implies(in_loop, in_bounds)

    assumptions = (
        in_w >= 1, in_w <= 65536,
        out_w >= 1, out_w <= 65536,
        kw >= 1, kw <= 15,
        pad_l >= 0, pad_l <= 15,
        kx >= 0, kx < kw,
        lane >= 0, lane <= 15,
    )
    prove("stride-2 AVX2 load bounds", z.BoolVal(True), safe_check(0), safe_check(1), *assumptions)


def horizontal_blur_bounds():
    # Bounds proof for all 3 split segments + short-row fallback in horizontal_blur_impl
    # (src/effects_simd_common.hpp:20-58).
    width, radius, x = z.Ints("hb_w hb_r hb_x")

    def bv_clamp(v, lo, hi):
        return z.If(v < lo, lo, z.If(v > hi, hi, v))

    def split_safe(mid_end_slack):
        # Branch: width > 2*radius + 1
        # Seg 1: 0 <= x < radius -> writes x, reads enter = x + radius + 1 and 0
        seg1 = z.Implies(
            z.And(x >= 0, x < radius),
            z.And(x >= 0, x < width, x + radius + 1 >= 0, x + radius + 1 < width),
        )
        # Seg 2: radius <= x < mid_end -> writes x, reads leave = x - radius, enter = x + radius + 1
        mid_end = width - radius - 1 + mid_end_slack
        seg2 = z.Implies(
            z.And(x >= radius, x < mid_end),
            z.And(
                x >= 0, x < width,
                x - radius >= 0, x - radius < width,
                x + radius + 1 >= 0, x + radius + 1 < width,
            ),
        )
        # Seg 3: mid_end <= x < width -> writes x, reads leave = x - radius, last = width - 1
        seg3 = z.Implies(
            z.And(x >= mid_end, x < width),
            z.And(x >= 0, x < width, x - radius >= 0, x - radius < width, width - 1 >= 0),
        )
        # Fallback branch: width <= 2*radius + 1
        leave_fb = z.If(x - radius > 0, x - radius, 0)
        enter_fb = z.If(x + radius + 1 < width - 1, x + radius + 1, width - 1)
        fb = z.Implies(
            z.And(x >= 0, x < width),
            z.And(leave_fb >= 0, leave_fb < width, enter_fb >= 0, enter_fb < width),
        )
        # Initial window clamp: -radius <= x <= radius
        init_idx = bv_clamp(x, 0, width - 1)
        init_ok = z.Implies(z.And(x >= -radius, x <= radius), z.And(init_idx >= 0, init_idx < width))
        return z.And(init_ok, z.If(width > 2 * radius + 1, z.And(seg1, seg2, seg3), fb))

    prove(
        "horizontal_blur_impl bounds",
        z.BoolVal(True),
        split_safe(0),
        split_safe(1),
        width >= 1, width <= 16384,
        radius >= 1, radius <= 64,
    )


def rgba_validate_overflow():
    # Exact 64-bit overflow & bounds proof for validate(RgbaView) (src/compositor.cpp:58-75).
    w, h, stride, buf_size, x, y, c = z.Ints("v_w v_h v_s v_sz v_x v_y v_c")
    q_row, q_h = z.Ints("v_qrow v_qh")
    smax = (1 << 64) - 1

    # Unsigned floor quotients q_row = SIZE_MAX / 4, q_h = (SIZE_MAX - row) / stride
    row = 4 * w
    div_defs = (
        w >= 1, h >= 1, stride >= 1, buf_size >= 0,
        w <= smax, h <= smax, stride <= smax, buf_size <= smax,
        q_row == smax // 4,
        z.Implies(row <= smax, z.And(q_h >= 0, stride * q_h <= smax - row, stride * (q_h + 1) > smax - row)),
        x >= 0, x < w,
        y >= 0, y < h,
        c >= 0, c <= 3,
    )

    def check(include_height_guard):
        passed = z.And(
            w <= q_row,
            row <= stride,
            (h - 1 <= q_h) if include_height_guard else z.BoolVal(True),
            ((h - 1) * stride + row) % (1 << 64) <= buf_size,
        )
        exact_addr = y * stride + 4 * x + c
        return z.Implies(passed, z.And(exact_addr <= smax, exact_addr < buf_size))

    prove("validate(RgbaView) 64-bit bounds", z.BoolVal(True), check(True), check(False), *div_defs)


def coordinate_bounds():
    # Exact IEEE-754 double -> (first, second, weight) bounds for coordinate()
    # in src/compositor.cpp:77-81 across all finite doubles and lengths 1..16384.
    pos = z.FP("coord_pos", z.Float64())
    length = z.BitVec("coord_len", 32)
    zero_d = z.FPVal(0.0, z.Float64())
    len_m1_d = z.fpSignedToFP(z.RNE(), length - 1, z.Float64())

    clamped = z.If(z.fpLT(pos, zero_d), zero_d, z.If(z.fpGT(pos, len_m1_d), len_m1_d, pos))
    first = z.fpToSBV(z.RTZ(), clamped, z.BitVecSort(32))
    first_d = z.fpSignedToFP(z.RNE(), first, z.Float64())
    weight = z.fpFPToFP(z.RNE(), z.fpSub(z.RNE(), clamped, first_d), z.Float32())

    second_ok = z.If(first + 1 <= length - 1, first + 1, length - 1)
    second_mut = first + 1

    def invariant(second):
        return z.And(
            first >= 0, first <= length - 1,
            second >= 0, second <= length - 1,
            first <= second, second <= first + 1,
            z.Not(z.fpIsNaN(weight)), z.Not(z.fpIsInf(weight)),
            z.fpGEQ(weight, z.FPVal(0.0, z.Float32())),
            z.fpLEQ(weight, z.FPVal(1.0, z.Float32())),
        )

    prove(
        "coordinate() IEEE-754 bounds",
        z.BoolVal(True),
        invariant(second_ok),
        invariant(second_mut),
        z.Not(z.fpIsNaN(pos)),
        z.Not(z.fpIsInf(pos)),
        length >= 1, length <= 16384,
    )


def segmenter_slot_liveness_and_arena():
    # 1. Inductive slot liveness & non-aliasing invariant for Segmenter::create()
    # (src/segmenter.cpp:614-765): models an arbitrary validated op step with up to 3 inputs.
    num_tensors, num_slots = z.Ints("st_nt st_ns")
    live = z.Array("st_live", z.IntSort(), z.IntSort())
    produced = z.Array("st_prod", z.IntSort(), z.BoolSort())
    slot_of = z.Array("st_slot", z.IntSort(), z.IntSort())
    in0, in1, in2, out_tid = z.Ints("st_in0 st_in1 st_in2 st_out")
    use1, use2 = z.Bools("st_use1 st_use2")
    unused = -1

    # Inductive hypothesis before op: every live slot s holds a produced tensor whose slot is s.
    s_any = z.Int("st_s_any")
    t_in_slot = live[s_any]
    inv_before = z.ForAll(
        [s_any],
        z.Implies(
            z.And(s_any >= 0, s_any < num_slots, t_in_slot != unused),
            z.And(t_in_slot >= 0, t_in_slot < num_tensors, produced[t_in_slot], slot_of[t_in_slot] == s_any),
        ),
    )

    def op_step_safe(check_alias):
        out_slot = slot_of[out_tid]

        def input_valid(tid, used):
            sl = slot_of[tid]
            alias_ok = (sl != out_slot) if check_alias else z.BoolVal(True)
            return z.Implies(
                used,
                z.And(tid >= 0, tid < num_tensors, sl >= 0, sl < num_slots, live[sl] == tid, alias_ok),
            )

        parser_accepts = z.And(
            out_tid >= 0, out_tid < num_tensors,
            z.Not(produced[out_tid]),
            out_slot >= 0, out_slot < num_slots,
            input_valid(in0, z.BoolVal(True)),
            input_valid(in1, use1),
            input_valid(in2, use2),
        )

        # Post-state after writing out_tid into out_slot
        live_next = z.Store(live, out_slot, out_tid)
        prod_next = z.Store(produced, out_tid, z.BoolVal(True))

        # Safety obligations: every used input is already produced (no uninit read),
        # no input aliases out_slot (no corrupt in-place overwrite), and invariant holds after step.
        s2 = z.Int("st_s2")
        t2 = live_next[s2]
        inv_after = z.ForAll(
            [s2],
            z.Implies(
                z.And(s2 >= 0, s2 < num_slots, t2 != unused),
                z.And(t2 >= 0, t2 < num_tensors, prod_next[t2], slot_of[t2] == s2),
            ),
        )
        no_uninit_or_alias = z.And(
            produced[in0], slot_of[in0] != out_slot,
            z.Implies(use1, z.And(produced[in1], slot_of[in1] != out_slot)),
            z.Implies(use2, z.And(produced[in2], slot_of[in2] != out_slot)),
            inv_after,
        )
        return z.Implies(parser_accepts, no_uninit_or_alias)

    prove(
        "Segmenter slot liveness & non-aliasing",
        z.BoolVal(True),
        op_step_safe(True),
        op_step_safe(False),
        num_tensors >= 2, num_slots >= 2, inv_before,
    )

    # 2. Tensor element multiplication overflow guard (src/segmenter.cpp:586-592)
    c, h, w = z.Ints("td_c td_h td_w")
    max_e = 4_000_000
    q_w = z.Int("td_qw")

    def tensor_guard(use_div_check):
        ch = c * h
        if use_div_check:
            accepted = z.And(c >= 1, h >= 1, w >= 1, c <= max_e, h <= max_e, w <= max_e, ch <= max_e, ch <= q_w)
        else:
            # Mutant: naive 32-bit wrapped check (c * h * w) mod 2^32 <= max_e
            accepted = z.And(c >= 1, h >= 1, w >= 1, c <= max_e, h <= max_e, w <= max_e, (c * h * w) % (1 << 32) <= max_e)
        return z.Implies(accepted, c * h * w <= max_e)

    prove(
        "Segmenter tensor elems overflow guard",
        z.BoolVal(True),
        tensor_guard(True),
        tensor_guard(False),
        c >= 1, h >= 1, w >= 1,
        q_w >= 0, w * q_w <= max_e, w * (q_w + 1) > max_e,
    )


def q8_dot():
    # XOR sets the sign bit for inputs below 128. PABSB returns an unsigned magnitude.
    x = z.BitVec("q8_x", 8)
    centered = x ^ 128
    mag = z.If(centered < 0, -centered, centered)
    prove("Q8 centered magnitude", z.ZeroExt(1, x) - 128,
          z.If(centered < 0, -z.ZeroExt(1, mag), z.ZeroExt(1, mag)),
          z.If(centered < 0, -z.SignExt(1, mag), z.SignExt(1, mag)))

    # One SDOT term with a wrapping accumulator. The correction distributes over all terms.
    w = z.BitVec("sdot_weight", 8)
    acc = z.BitVec("sdot_acc", 32)
    weight = z.SignExt(24, w)
    product = z.SignExt(24, centered) * weight
    prove("SDOT centering modulo 2^32", acc + z.ZeroExt(24, x) * weight,
          acc + product + (weight << 7), acc + product)

    # Each maddubs pair is widened by maddwd with ones. Restoring 128 times
    # the weight sum commutes with adding the pairs in int32.
    xs = z.Ints("x0 x1")
    ws = z.Ints("w0 w1")
    bounds = [z.And(0 <= v, v <= 255) for v in xs] + [z.And(-127 <= w, w <= 127) for w in ws]

    def sat16(v):
        return z.If(v < -32768, -32768, z.If(v > 32767, 32767, v))

    ref = sum(v * w for v, w in zip(xs, ws))
    pair = sum(z.Abs(v - 128) * z.If(v < 128, -w, z.If(v == 128, 0, w)) for v, w in zip(xs, ws))
    prove("Q8 AVX2 pair vs VNNI", ref, sat16(pair) + 128 * sum(ws), sat16(ref), *bounds)


def rtcd_ud_freedom():
    # Formal SMT proof of x86_64 RTCD #UD-freedom for detect_avx2_fma(), detect_avx512(),
    # detect_avx512_vnni(), and active_simd_backend() in src/effects_simd.cpp over
    # unconstrained symbolic CPUID/XCR0 BitVecs and all SimdBackend overrides.
    max_leaf = z.BitVec("cpuid_max_leaf", 32)
    c1_ecx = z.BitVec("cpuid_1_ecx", 32)
    c7_ebx = z.BitVec("cpuid_7_ebx", 32)
    c7_ecx = z.BitVec("cpuid_7_ecx", 32)
    xcr0 = z.BitVec("xcr0", 32)
    override = z.BitVec("backend_override", 3)

    def bit(v, n):
        return (v & z.BitVecVal(1 << n, 32)) != 0

    def mask_all(v, m):
        return (v & z.BitVecVal(m, 32)) == z.BitVecVal(m, 32)

    # Intel SDM architectural preconditions for #UD-free execution of each TU's ISA set:
    # - Baseline TU: x86-64 SSE2 only (always present on x86_64)
    # - AVX2+FMA TU: CPUID leaf >= 7, OSXSAVE, XCR0[2:1]=11b (0x06), AVX, FMA, AVX2
    # - AVX-512F+VL TU: AVX2+FMA + XCR0[7:5,2:1]=11100110b (0xE6) + AVX512F + AVX512VL
    # - AVX-512-VNNI TU: AVX-512F+VL + AVX512_VNNI
    hw_osxsave = bit(c1_ecx, 27)
    hw_avx2_fma = z.And(
        z.UGE(max_leaf, 7),
        hw_osxsave,
        mask_all(xcr0, 0x06),
        bit(c1_ecx, 28),
        bit(c1_ecx, 12),
        bit(c7_ebx, 5),
    )
    hw_avx512 = z.And(
        hw_avx2_fma,
        mask_all(xcr0, 0xE6),
        bit(c7_ebx, 16),
        bit(c7_ebx, 31),
    )
    hw_avx512_vnni = z.And(hw_avx512, bit(c7_ecx, 11))

    # Encode SimdBackend + 1: 0=Auto, 1=Scalar, 2=Baseline, 3=Avx2, 4=Avx512, 5=Avx512Vnni
    def model_ud_free(*, check_osxsave=True, check_xcr0_avx=True, check_avx2=True, check_fma=True,
                      check_xcr0_avx512=True, check_vl=True, check_vnni=True):
        det_avx2 = z.And(
            z.UGE(max_leaf, 7),
            bit(c1_ecx, 27) if check_osxsave else z.BoolVal(True),
            bit(c1_ecx, 28),
            bit(c1_ecx, 12) if check_fma else z.BoolVal(True),
            mask_all(xcr0, 0x06) if check_xcr0_avx else z.BoolVal(True),
            bit(c7_ebx, 5) if check_avx2 else z.BoolVal(True),
        )
        det_avx512 = z.And(
            det_avx2,
            mask_all(xcr0, 0xE6) if check_xcr0_avx512 else z.BoolVal(True),
            bit(c7_ebx, 16),
            bit(c7_ebx, 31) if check_vl else z.BoolVal(True),
        )
        det_vnni = z.And(
            det_avx512,
            bit(c7_ecx, 11) if check_vnni else z.BoolVal(True),
        )

        auto_b = z.If(
            det_vnni, z.BitVecVal(5, 3),
            z.If(det_avx512, z.BitVecVal(4, 3),
                 z.If(det_avx2, z.BitVecVal(3, 3), z.BitVecVal(2, 3))),
        )
        dispatched = z.If(
            z.Or(override == 1, override == 2), override,
            z.If(
                override == 3, z.If(det_avx2, z.BitVecVal(3, 3), z.BitVecVal(2, 3)),
                z.If(
                    override == 4,
                    z.If(det_avx512, z.BitVecVal(4, 3),
                         z.If(det_avx2, z.BitVecVal(3, 3), z.BitVecVal(2, 3))),
                    auto_b,
                ),
            ),
        )
        return z.And(
            # Both non-VNNI SIMD tables use the AVX2 Q8 entry.
            z.Implies(z.Or(dispatched == 3, dispatched == 4), hw_avx2_fma),
            z.Implies(dispatched == 4, hw_avx512),
            z.Implies(dispatched == 5, hw_avx512_vnni),
        )

    valid_override = z.ULE(override, 5)
    actual = model_ud_free()
    prove("RTCD #UD-freedom (mutant: drop AVX2)", z.BoolVal(True), actual,
          model_ud_free(check_avx2=False), valid_override)
    prove("RTCD #UD-freedom (mutant: drop FMA)", z.BoolVal(True), actual,
          model_ud_free(check_fma=False), valid_override)
    prove("RTCD #UD-freedom (mutant: drop OSXSAVE)", z.BoolVal(True), actual,
          model_ud_free(check_osxsave=False), valid_override)
    prove("RTCD #UD-freedom (mutant: drop XCR0 0x06)", z.BoolVal(True), actual,
          model_ud_free(check_xcr0_avx=False), valid_override)
    prove("RTCD #UD-freedom (mutant: drop XCR0 0xE6)", z.BoolVal(True), actual,
          model_ud_free(check_xcr0_avx512=False), valid_override)
    prove("RTCD #UD-freedom (mutant: drop AVX512VL)", z.BoolVal(True), actual,
          model_ud_free(check_vl=False), valid_override)
    prove("RTCD #UD-freedom (mutant: drop AVX512_VNNI)", z.BoolVal(True), actual,
          model_ud_free(check_vnni=False), valid_override)


def compute_khash(archive: str, objdump: str) -> str:
    """Compute K-hash from normalized ASM of archive members (or sources) + script SHA-256."""
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(b"\x00")
    if archive:
        try:
            asm = subprocess.check_output([objdump, "-d", archive], text=True)
            member_hashes = defaultdict(hashlib.sha256)
            cur_hash = None
            comment_sub = COMMENT_RE.sub
            hex_sub = HEX_ADDR_RE.sub
            for line in asm.splitlines():
                if match := OBJECT_HEADER_RE.match(line):
                    cur_hash = member_hashes[match[1]]
                    continue
                if "\t" in line:
                    if cur_hash is None:
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 3:
                        raw_hex = " ".join(parts[1].split())
                        insn = parts[2]
                        if "#" in insn:
                            insn = comment_sub("", insn)
                        insn = insn.strip()
                        if "0x" in insn or "0X" in insn:
                            insn = hex_sub("0x?", insn)
                        cur_hash.update(f"{raw_hex}|{insn.lower()}\n".encode())
                    continue
                if cur_hash is not None and (match := SYMBOL_HEADER_RE.match(line)):
                    cur_hash.update(f"@{match[1]}\n".encode())
            for name in sorted(member_hashes.keys()):
                h.update(f"{name}:{member_hashes[name].hexdigest()}\n".encode())
        except (OSError, subprocess.CalledProcessError):
            h.update(Path(archive).read_bytes())
    else:
        src_dir = Path(__file__).resolve().parent.parent / "src"
        for name in ("effects_simd.cpp", "effects_simd_common.hpp", "effects_simd_avx2.cpp",
                     "effects_simd_avx512.cpp", "effects_simd_avx512_vnni.cpp", "effects_simd_dotprod.cpp",
                     "compositor.cpp", "segmenter.cpp"):
            p = src_dir / name
            if p.is_file():
                h.update(f"{name}:".encode())
                h.update(p.read_bytes())
                h.update(b"\x00")
    return h.hexdigest()


def write_cache_atomic(cache_path: Path, payload: dict):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(cache_path.parent), prefix=".tmp_cache_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, sort_keys=True)
        os.replace(tmp_name, cache_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--archive", default="")
    parser.add_argument("--objdump", default="objdump")
    args = parser.parse_args()

    cache_dir = args.cache_dir or os.environ.get("DSEG_PROOF_CACHE", "")
    khash = None
    cache_path = None
    if cache_dir:
        khash = compute_khash(args.archive, args.objdump)
        cache_path = Path(cache_dir) / f"z3_{khash}.json"
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("status") == "PASS" and cached.get("khash") == khash:
                    print(f"[CACHE HIT] K-hash={khash[:16]} (dseg_z3_simd)")
                    return
            except (OSError, json.JSONDecodeError):
                pass
        print(f"[CACHE MISS] K-hash={khash[:16]} (dseg_z3_simd)")

    global z
    import z3 as z3_mod
    z = z3_mod

    pixels()
    blend()
    stride2()
    fp16_decode()
    stride2_bounds()
    horizontal_blur_bounds()
    rgba_validate_overflow()
    coordinate_bounds()
    segmenter_slot_liveness_and_arena()
    q8_dot()
    rtcd_ud_freedom()

    if cache_path and khash:
        write_cache_atomic(cache_path, {
            "status": "PASS",
            "tool": "verify_simd_z3",
            "khash": khash,
        })


if __name__ == "__main__":
    main()
