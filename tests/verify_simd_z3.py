#!/usr/bin/env python3
"""Bit-vector obligations for the pixel and lane operations in effects_simd*.cpp."""
import z3 as z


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


if __name__ == "__main__":
    pixels()
    blend()
    stride2()
    fp16_decode()
    stride2_bounds()
