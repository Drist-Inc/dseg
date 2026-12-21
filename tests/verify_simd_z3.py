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


if __name__ == "__main__":
    pixels()
    blend()
    stride2()
