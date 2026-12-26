#!/usr/bin/env python3
"""Check raw x86 instruction prefixes, SIMD boundaries and symbols in libdseg.a.

The GNU/LLVM objdump classifier and mutation tests are adapted from RNNoise.
"""

import argparse
import hashlib
import re
import subprocess
import sys
from collections import defaultdict

# Matches both GNU ("obj.o: file format ...") and LLVM ("lib.a(obj.o): file format ...")
OBJECT_HEADER_RE = re.compile(r"^(?:[^\s:(]+\()?([^\s:()]+\.o)\)?:\s+file format")

# Matches function symbol headers in GNU & LLVM objdump:
#   "0000000000000000 <get_avx2_ops>:"
SYMBOL_HEADER_RE = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")

# Matches x86_64 disassembly lines with raw hex bytes:
#   "  12a:  62 f2 75 28 51 01   vpdpbusds (%rcx),%ymm1,%ymm0"
#   "  12a:  c4 e2 75 51 01      {vex} vpdpbusds (%rcx),%ymm1,%ymm0"
#   "  12a:  ff ff               (bad)" / "<unknown>"
RAW_INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}\s+)+)\s*"
    r"(?:(\{(?:vex|vex2|vex3|evex|rex|rex2)\})\s+)?"
    r"(\(bad\)|<unknown>|[a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)

# Matches AArch64 disassembly lines with 32-bit hex instruction words (GNU & LLVM):
#   "  12a:  4e22cc20   fmla v0.4s, v1.4s, v2.4s"
AARCH64_INSN_LINE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+((?:[0-9a-fA-F]{2}\s*){4})\s+"
    r"(\(bad\)|<unknown>|[a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)

XMM_RE = re.compile(r"\bxmm\d+\b")
YMM_RE = re.compile(r"\bymm\d+\b")
ZMM_RE = re.compile(r"\bzmm\d+\b")
EVEX_OP_RE = re.compile(r"(?:\{k[1-7]\}|\{z\}|\{1to\d+\}|\{r[nduz]-sae\}|\{sae\}|%k[0-7]\b|\bk[0-7]\b)")
COMMENT_RE = re.compile(r"\s*#.*$")
HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")

VNNI_MNEMONICS = {
    "vpdpbusd", "vpdpbusds", "vpdpwssd", "vpdpwssds",
    "vpdpbssd", "vpdpbssds", "vpdpbsud", "vpdpbsuds",
    "vpdpbuud", "vpdpbuuds",
}

AVX512_ONLY_PREFIXES = (
    "kmov", "kand", "kor", "kxor", "kxnor", "knot", "kshift", "kortest",
    "ktest", "kadd", "kunpck", "vpternlog", "vpermt2", "vpermi2", "vcompress",
    "vexpand", "vscatter", "vpmovm2", "vpmovb2m", "vpmovw2m", "vpmovd2m",
    "vpmovq2m", "vrcp14", "vrsqrt14", "vscalef", "vrndscale", "valign",
    "vdbpsadbw", "vmovdqu8", "vmovdqu16", "vmovdqu32", "vmovdqu64",
    "vmovdqa32", "vmovdqa64",
)

SSE3_MNEMONICS = {
    "addsubpd", "addsubps",
    "haddpd", "haddps", "hsubpd", "hsubps",
    "lddqu", "movddup", "movshdup", "movsldup",
    "fisttp", "fisttpl", "fisttpq",
}

SSSE3_MNEMONICS = {
    "pabsb", "pabsd", "pabsw",
    "palignr",
    "phaddd", "phaddsw", "phaddw",
    "phsubd", "phsubsw", "phsubw",
    "pmaddubsw", "pmulhrsw",
    "pshufb",
    "psignb", "psignd", "psignw",
}

SSE41_MNEMONICS = {
    "blendpd", "blendps", "blendvpd", "blendvps",
    "dppd", "dpps",
    "extractps", "insertps",
    "movntdqa", "mpsadbw",
    "packusdw", "pblendvb", "pblendw", "pcmpeqq",
    "pextrb", "pextrd", "pextrq", "phminposuw",
    "pinsrb", "pinsrd", "pinsrq",
    "pmaxsb", "pmaxsd", "pmaxud", "pmaxuw",
    "pminsb", "pminsd", "pminud", "pminuw",
    "pmovsxbd", "pmovsxbq", "pmovsxbw", "pmovsxdq", "pmovsxwd", "pmovsxwq",
    "pmovzxbd", "pmovzxbq", "pmovzxbw", "pmovzxdq", "pmovzxwd", "pmovzxwq",
    "pmuldq", "pmulld", "ptest",
    "roundpd", "roundps", "roundsd", "roundss",
}

SSE42_MNEMONICS = {
    "crc32", "crc32b", "crc32w", "crc32l", "crc32q",
    "pcmpestri", "pcmpestrm", "pcmpistri", "pcmpistrm", "pcmpgtq",
    "popcnt", "popcntw", "popcntl", "popcntq",
}

AES_PCLMUL_MNEMONICS = {
    "aesenc", "aesenclast", "aesdec", "aesdeclast", "aesimc", "aeskeygenassist",
    "pclmulqdq",
}

BMI_MNEMONICS = {
    "andn", "andnl", "andnq",
    "bextr", "bextrl", "bextrq",
    "blsi", "blsil", "blsiq",
    "blsmsk", "blsmskl", "blsmskq",
    "blsr", "blsrl", "blsrq",
    "tzcnt", "tzcntw", "tzcntl", "tzcntq",
    "lzcnt", "lzcntw", "lzcntl", "lzcntq",
    "bzhi", "bzhil", "bzhiq",
    "mulx", "mulxl", "mulxq",
    "pdep", "pdepl", "pdepq",
    "pext", "pextl", "pextq",
    "rorx", "rorxl", "rorxq",
    "sarx", "sarxl", "sarxq",
    "shlx", "shlxl", "shlxq",
    "shrx", "shrxl", "shrxq",
}

LEGACY_PREFIX_BYTES = {
    0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3,
}

AARCH64_NEON_OP_RE = re.compile(r"\bv\d+\.(?:16b|8b|8h|4h|4s|2s|2d)\b")

def decode_encoding_prefix(raw_bytes):
    """Return ('evex'|'vex'|'legacy') from raw x86_64 instruction bytes."""
    i = 0
    n = len(raw_bytes)
    while i < n and raw_bytes[i] in LEGACY_PREFIX_BYTES:
        i += 1
    if i >= n:
        return "legacy"
    b = raw_bytes[i]
    if b == 0x62:
        return "evex"
    if b in (0xC4, 0xC5):
        return "vex"
    return "legacy"


def is_compat_bsf_tzcnt(raw_bytes):
    """F3 [REX] 0F BC executes as BSF on pre-BMI1 CPUs (valid on baseline x86-64)."""
    if len(raw_bytes) >= 3 and raw_bytes[0] == 0xF3:
        if raw_bytes[1] == 0x0F and raw_bytes[2] == 0xBC:
            return True
        if len(raw_bytes) >= 4 and (0x40 <= raw_bytes[1] <= 0x4F) and raw_bytes[2] == 0x0F and raw_bytes[3] == 0xBC:
            return True
    return False


def classify_x86(raw_bytes, mnemonic: str, operands: str, prefix: str = ""):
    mn = mnemonic.lower()
    ops = operands.lower()
    pfx = prefix.lower()
    enc = decode_encoding_prefix(raw_bytes)

    is_bad = mn in ("(bad)", "<unknown>")
    is_evex = (
        enc == "evex"
        or pfx == "{evex}"
        or bool(ZMM_RE.search(ops))
        or bool(EVEX_OP_RE.search(ops))
        or mn.startswith(AVX512_ONLY_PREFIXES)
    )
    is_vex = (enc == "vex")
    is_vnni = (mn in VNNI_MNEMONICS)
    is_vnni_vex = is_vnni and is_vex and not is_evex
    is_vnni_evex = is_vnni and is_evex
    is_fma = mn.startswith(("vfmadd", "vfnmadd", "vfmsub", "vfnmsub"))
    # BMI instructions (andn/bextr/shlx/etc.) also use VEX encoding; exclude them from AVX SIMD count.
    is_bmi = (mn in BMI_MNEMONICS) and not is_compat_bsf_tzcnt(raw_bytes)
    is_avx = (not is_bmi) and (is_vex or is_evex or bool(YMM_RE.search(ops)))
    is_legacy_sse = (enc == "legacy") and (not is_avx) and bool(XMM_RE.search(ops))
    is_vzeroupper = mn == "vzeroupper"
    is_sse3 = (not is_avx) and (mn in SSE3_MNEMONICS)
    is_ssse3 = (not is_avx) and (mn in SSSE3_MNEMONICS)
    is_sse41 = (not is_avx) and (mn in SSE41_MNEMONICS)
    is_sse42 = (not is_avx) and (mn in SSE42_MNEMONICS)
    is_aes = (not is_avx) and (mn in AES_PCLMUL_MNEMONICS)

    return {
        "bad": is_bad,
        "sse3": is_sse3,
        "ssse3": is_ssse3,
        "sse41": is_sse41,
        "sse42": is_sse42,
        "aes": is_aes,
        "bmi": is_bmi,
        "avx": is_avx,
        "avx2": bool(is_vex and YMM_RE.search(ops) and mn.startswith(
            ("vpand", "vpor", "vpsrl", "vpsll", "vpcmpeq", "vpbroadcast", "vpermpd", "vpermq", "vpmovzx"))),
        "fma": is_fma,
        "vnni_vex": is_vnni_vex,
        "vnni_evex": is_vnni_evex,
        "avx512": is_evex,
        "legacy_sse": is_legacy_sse,
        "vzeroupper": is_vzeroupper,
    }


def normalize_insn_for_sig(mnemonic: str, operands: str) -> str:
    """Normalize an instruction for deterministic ASM SHA-256 fingerprinting."""
    clean_ops = COMMENT_RE.sub("", operands).strip()
    clean_ops = HEX_ADDR_RE.sub("0x?", clean_ops)
    return f"{mnemonic.lower()} {clean_ops}".strip()


def run_self_test() -> int:
    """Verify classify_x86 on synthetic raw-byte mutants (fail-closed checker sanity)."""
    cases = [
        ("avx2", [0xc5, 0xfd, 0xdb, 0xc1], "vpand", "%ymm1,%ymm0,%ymm0", "", {"avx2": True}),
        ("prefix_evex", [0x67, 0x62, 0xf1, 0x7c, 0x28, 0x10, 0x00], "vmovups", "(%eax),%ymm0", "",
         {"avx512": True, "avx2": False}),
        ("evex_vnni", [0x62, 0xF2, 0x75, 0x28, 0x51, 0x01], "vpdpbusds", "(%rcx),%ymm1,%ymm0", "",
         {"vnni_evex": True, "avx512": True, "vnni_vex": False, "avx": True, "legacy_sse": False}),
        ("vex_vnni", [0xC4, 0xE2, 0x75, 0x51, 0x01], "vpdpbusds", "(%rcx),%ymm1,%ymm0", "{vex}",
         {"vnni_vex": True, "vnni_evex": False, "avx512": False, "avx": True, "legacy_sse": False}),
        ("avx2_fma", [0xC4, 0xE2, 0x7D, 0xB8, 0xC1], "vfmadd231ps", "%ymm1,%ymm0,%ymm0", "",
         {"avx": True, "fma": True, "avx512": False, "legacy_sse": False}),
        ("vzeroupper", [0xC5, 0xF8, 0x77], "vzeroupper", "", "",
         {"vzeroupper": True, "avx": True, "legacy_sse": False}),
        ("legacy_sse2", [0x0F, 0x58, 0xC1], "addps", "%xmm1,%xmm0", "",
         {"legacy_sse": True, "avx": False, "ssse3": False, "sse41": False}),
        ("ssse3_pmaddubsw", [0x66, 0x0F, 0x38, 0x04, 0xC1], "pmaddubsw", "%xmm1,%xmm0", "",
         {"ssse3": True, "legacy_sse": True, "avx": False}),
        ("sse41_roundps", [0x66, 0x0F, 0x3A, 0x08, 0xC0, 0x01], "roundps", "$0x1,%xmm0,%xmm0", "",
         {"sse41": True, "legacy_sse": True, "avx": False}),
        ("sse42_popcnt", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "%eax,%eax", "",
         {"sse42": True, "avx": False}),
        ("bmi2_shrx", [0xC4, 0xE2, 0x7B, 0xF7, 0xC1], "shrx", "%eax,%ecx,%eax", "",
         {"bmi": True, "avx": False}),
        ("compat_bsf_tzcnt", [0xF3, 0x0F, 0xBC, 0xC1], "tzcnt", "%ecx,%eax", "",
         {"bmi": False, "avx": False}),
        ("bad_insn", [0xFF, 0xFF], "(bad)", "", "",
         {"bad": True}),
    ]
    for name, raw_bytes, mn, ops, pfx, expected in cases:
        got = classify_x86(raw_bytes, mn, ops, pfx)
        for key, exp_val in expected.items():
            if got[key] != exp_val:
                sys.stderr.write(
                    f"[FAIL] check_isa self-test '{name}': expected {key}={exp_val}, got {got[key]}\n"
                )
                return 1
    return 0


def check(args):
    arm = args.arch == "aarch64"
    required = {
        "segmenter.cpp.o": ("Segmenter",),
        "compositor.cpp.o": ("Compositor",),
        "effects_simd.cpp.o": ("cpu_supports_avx2_fma", "get_effects_ops", "active_simd_backend",
                               "set_simd_backend_override", "get_simd_backend_override",
                               "get_baseline_ops", "get_scalar_ops"),
    }
    avx = "effects_simd_avx2.cpp.o"
    avx512 = "effects_simd_avx512.cpp.o"
    avx512_vnni = "effects_simd_avx512_vnni.cpp.o"
    if not arm:
        required[avx] = ("get_avx2_ops",)
        if args.expect_avx512:
            required[avx512] = ("get_avx512_ops",)
        if args.expect_avx512_vnni:
            required[avx512_vnni] = ("get_avx512_vnni_ops",)
    asm = subprocess.check_output([args.objdump, "-d", args.archive], text=True)
    symbols = defaultdict(set)
    counts = defaultdict(lambda: defaultdict(int))
    samples = defaultdict(dict)
    hashes = defaultdict(hashlib.sha256)
    obj = None
    for line in asm.splitlines():
        if match := OBJECT_HEADER_RE.match(line):
            obj = match[1]
            continue
        if not obj:
            continue
        if match := SYMBOL_HEADER_RE.match(line):
            symbols[obj].add(match[1])
            hashes[obj].update(("@"+match[1]+"\n").encode())
            continue
        match = (AARCH64_INSN_LINE_RE if arm else RAW_INSN_LINE_RE).match(line)
        if not match:
            continue
        if arm:
            _, mn, operands = match.groups("")
            flags = {"neon": AARCH64_NEON_OP_RE.search(operands), "bad": mn in ("(bad)", "<unknown>")}
        else:
            raw, prefix, mn, operands = match.groups("")
            flags = classify_x86(bytes.fromhex(raw), mn, operands, prefix)
        counts[obj]["total"] += 1
        hashes[obj].update((normalize_insn_for_sig(mn, operands)+"\n").encode())
        for key, present in flags.items():
            if present:
                counts[obj][key] += 1
                samples[obj].setdefault(key, line.strip())

    errors = []
    for obj in sorted(required.keys() | counts.keys()):
        c = counts[obj]
        for name in required.get(obj, ()):
            if not any(name in symbol for symbol in symbols[obj]):
                errors.append(f"{obj} missing symbol {name}")
        need = ["total"]
        forbidden = ["bad"]
        if arm:
            if obj == "effects_simd.cpp.o":
                need.append("neon")
        else:
            forbidden += ["bmi", "aes", "vnni_vex", "sse42"]
            if obj == avx512_vnni:
                need += ["avx512", "vnni_evex", "vzeroupper"]
                forbidden.append("legacy_sse")
            elif obj == avx512:
                need += ["avx512", "fma", "vzeroupper"]
                forbidden += ["vnni_evex", "legacy_sse"]
            elif obj == avx:
                need += ["avx2", "fma", "vzeroupper"]
                forbidden += ["avx512", "vnni_evex", "legacy_sse"]
            else:
                forbidden += ["sse3", "ssse3", "sse41", "avx", "avx2", "fma", "avx512", "vnni_evex", "vzeroupper"]
        for key in need:
            if not c[key]:
                errors.append(f"{obj} missing {key} instructions")
        for key in forbidden:
            if c[key]:
                errors.append(f"{obj} contains {c[key]} forbidden {key} ops including {samples[obj][key]}")
        print(obj, " ".join(f"{key}={value}" for key, value in sorted(c.items()) if value),
              "ASM SHA256", hashes[obj].hexdigest())
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("[PASS] ISA isolation and dispatch symbols verified")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--archive")
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--expect-avx512", action="store_true")
    parser.add_argument("--expect-avx512-vnni", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if run_self_test():
        sys.exit(1)
    print("[PASS] Raw-byte decoder self-test")
    if not args.self_test:
        if not args.archive:
            parser.error("--archive is required")
        sys.exit(check(args))
