#!/usr/bin/env python3
"""Check raw x86 instruction prefixes, SIMD boundaries, dispatch contract, and symbols in libdseg.a.

The GNU/LLVM objdump classifier and mutation tests are adapted from RNNoise.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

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
    r"(\(bad\)|<unknown>|\.inst|[a-zA-Z][a-zA-Z0-9_.]*)(?:\s+(.*))?$"
)
AARCH64_UNDECODED = {"(bad)", "<unknown>", ".inst"}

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
    "vmovdqa32", "vmovdqa64", "vfpclass", "vrange", "vreduce",
)

# Instructions introduced exclusively by AVX-512BW (never in AVX-512F+VL).
AVX512BW_ONLY_MNEMONICS = {
    "vmovdqu8", "vmovdqu16", "vdbpsadbw",
    "vpmovm2b", "vpmovm2w", "vpmovb2m", "vpmovw2m",
    "vpmovwb", "vpmovswb", "vpmovuswb",
    "vpermw", "vpermt2w", "vpermi2w",
    "vpsllvw", "vpsrlvw", "vpsravw",
    "vptestmb", "vptestmw", "vptestnmb", "vptestnmw",
    "vpcmpb", "vpcmpub", "vpcmpw", "vpcmpuw",
    "vpblendmb", "vpblendmw",
    # 32/64-bit opmask operations (AVX-512F only defines 16-bit k*w)
    "kandd", "kandq", "kandnd", "kandnq",
    "kord", "korq", "kxord", "kxorq", "kxnord", "kxnorq",
    "knotd", "knotq", "kmovd", "kmovq",
    "kshiftld", "kshiftlq", "kshiftrd", "kshiftrq",
    "kortestd", "kortestq", "ktestd", "ktestq",
    "kaddd", "kaddq", "kunpckwd", "kunpckdq",
}

# Byte/word SIMD mnemonics that are VEX in AVX2 but require AVX-512BW when EVEX-encoded.
AVX512BW_EVEX_MNEMONICS = {
    "vpshufb", "vpmaddubsw", "vpmaddwd",
    "vpmullw", "vpmulhw", "vpmulhuw", "vpmulhrsw",
    "vpaddb", "vpaddw", "vpaddsb", "vpaddsw", "vpaddusb", "vpaddusw",
    "vpsubb", "vpsubw", "vpsubsb", "vpsubsw", "vpsubusb", "vpsubusw",
    "vpavgb", "vpavgw", "vpabsb", "vpabsw", "vpsadbw",
    "vpmaxsb", "vpmaxsw", "vpmaxub", "vpmaxuw",
    "vpminsb", "vpminsw", "vpminub", "vpminuw",
    "vpacksswb", "vpackuswb", "vpackssdw", "vpackusdw",
    "vpunpcklbw", "vpunpckhbw", "vpunpcklwd", "vpunpckhwd",
    "vpcmpeqb", "vpcmpeqw", "vpcmpgtb", "vpcmpgtw",
    "vpshufhw", "vpshuflw", "vpalignr",
    "vpsllw", "vpsrlw", "vpsraw", "vpslldq", "vpsrldq",
    "vpbroadcastb", "vpbroadcastw",
    "vpmovsxbw", "vpmovzxbw",
}

# Instructions introduced exclusively by AVX-512DQ (never in AVX-512F+VL).
AVX512DQ_ONLY_MNEMONICS = {
    "vpmullq",
    "vfpclassps", "vfpclasspd", "vfpclassss", "vfpclasssd",
    "vrangeps", "vrangepd", "vrangess", "vrangesd",
    "vreduceps", "vreducepd", "vreducess", "vreducesd",
    "vcvtqq2ps", "vcvtqq2pd", "vcvtuqq2ps", "vcvtuqq2pd",
    "vcvtps2qq", "vcvtpd2qq", "vcvtps2uqq", "vcvtpd2uqq",
    "vcvttps2qq", "vcvttpd2qq", "vcvttps2uqq", "vcvttpd2uqq",
    "vpmovm2d", "vpmovm2q", "vpmovd2m", "vpmovq2m",
    "vbroadcastf32x2", "vbroadcastf32x8", "vbroadcastf64x2",
    "vbroadcasti32x2", "vbroadcasti32x8", "vbroadcasti64x2",
    "vextractf32x8", "vextractf64x2", "vextracti32x8", "vextracti64x2",
    "vinsertf32x8", "vinsertf64x2", "vinserti32x8", "vinserti64x2",
    # 8-bit opmask operations plus kaddw/ktestw
    "kandb", "kandnb", "korb", "kxorb", "kxnorb", "knotb", "kmovb",
    "kshiftlb", "kshiftrb", "kortestb", "ktestb", "ktestw", "kaddb", "kaddw",
}

# Float bitwise mnemonics that are VEX in AVX but require AVX-512DQ when EVEX-encoded
# (AVX-512F uses integer vpandd/vpord/vpxord instead).
AVX512DQ_EVEX_MNEMONICS = {
    "vandps", "vandpd", "vandnps", "vandnpd",
    "vorps", "vorpd", "vxorps", "vxorpd",
}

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

AARCH64_NEON_OP_RE = re.compile(r"\bv\d+\b")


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
        or mn in AVX512BW_ONLY_MNEMONICS
        or mn in AVX512DQ_ONLY_MNEMONICS
    )
    is_avx512bw = (mn in AVX512BW_ONLY_MNEMONICS) or (is_evex and mn in AVX512BW_EVEX_MNEMONICS)
    is_avx512dq = (mn in AVX512DQ_ONLY_MNEMONICS) or (is_evex and mn in AVX512DQ_EVEX_MNEMONICS)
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
        "vpmaddubsw": is_vex and mn == "vpmaddubsw" and bool(YMM_RE.search(ops)),
        "vpmaddwd": is_vex and mn == "vpmaddwd" and bool(YMM_RE.search(ops)),
        "vnni_vex": is_vnni_vex,
        "vnni_evex": is_vnni_evex,
        "avx512": is_evex,
        "avx512bw": is_avx512bw,
        "avx512dq": is_avx512dq,
        "legacy_sse": is_legacy_sse,
        "vzeroupper": is_vzeroupper,
    }


def normalize_insn_for_sig(mnemonic: str, operands: str) -> str:
    """Normalize an instruction for deterministic ASM SHA-256 fingerprinting."""
    clean_ops = COMMENT_RE.sub("", operands).strip()
    clean_ops = HEX_ADDR_RE.sub("0x?", clean_ops)
    return f"{mnemonic.lower()} {clean_ops}".strip()


def extract_cpp_function(source: str, func_name: str):
    """Extract the brace-delimited body of a C++ function from source text."""
    m = re.search(rf"\bbool\s+{re.escape(func_name)}\s*\([^)]*\)[^{{]*\{{", source)
    if not m:
        return None
    depth = 0
    start = m.end() - 1
    for i in range(start, len(source)):
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start:i + 1]
    return None


def check_dispatch_contract(source: str, expect_avx512: bool, expect_avx512_vnni: bool):
    """Verify src/effects_simd.cpp CPUID/XCR0 checks match the compiled TU ISA sets."""
    errors = []

    avx2_body = extract_cpp_function(source, "detect_avx2_fma")
    if not avx2_body:
        return ["dispatch source missing detect_avx2_fma()"]
    avx2_reqs = [
        ("max_leaf < 7", r"max_leaf\s*<\s*7"),
        ("OSXSAVE (CPUID.1:ECX[27])", r"1u\s*<<\s*27"),
        ("AVX (CPUID.1:ECX[28])", r"1u\s*<<\s*28"),
        ("FMA (CPUID.1:ECX[12])", r"1u\s*<<\s*12"),
        ("XCR0 0x06 (XMM+YMM)", r"0x0?6u"),
        ("AVX2 (CPUID.7.0:EBX[5])", r"1u\s*<<\s*5"),
    ]
    for label, pat in avx2_reqs:
        if not re.search(pat, avx2_body, re.IGNORECASE):
            errors.append(f"detect_avx2_fma() missing required check: {label}")

    if expect_avx512:
        avx512_body = extract_cpp_function(source, "detect_avx512")
        if not avx512_body:
            errors.append("dispatch source missing detect_avx512()")
        else:
            avx512_reqs = [
                ("detect_avx2_fma() chain", r"detect_avx2_fma\s*\(\s*\)"),
                ("XCR0 0xE6 (XMM+YMM+opmask+ZMM)", r"0x[eE]6u"),
                ("AVX512F (CPUID.7.0:EBX[16])", r"1u\s*<<\s*16"),
                ("AVX512VL (CPUID.7.0:EBX[31])", r"1u\s*<<\s*31"),
            ]
            for label, pat in avx512_reqs:
                if not re.search(pat, avx512_body):
                    errors.append(f"detect_avx512() missing required check: {label}")

    if expect_avx512_vnni:
        vnni_body = extract_cpp_function(source, "detect_avx512_vnni")
        if not vnni_body:
            errors.append("dispatch source missing detect_avx512_vnni()")
        else:
            vnni_reqs = [
                ("detect_avx512() chain", r"detect_avx512\s*\(\s*\)"),
                ("AVX512_VNNI (CPUID.7.0:ECX[11])", r"1u\s*<<\s*11"),
            ]
            for label, pat in vnni_reqs:
                if not re.search(pat, vnni_body):
                    errors.append(f"detect_avx512_vnni() missing required check: {label}")

    return errors


def compute_asm_khash(asm_text: str, extra_chunks):
    """Compute a deterministic K-hash over normalized ASM of archive members and inputs."""
    member_hashes = defaultdict(hashlib.sha256)
    obj = None
    cur_hash = None
    comment_sub = COMMENT_RE.sub
    hex_sub = HEX_ADDR_RE.sub
    for line in asm_text.splitlines():
        if match := OBJECT_HEADER_RE.match(line):
            obj = match[1]
            cur_hash = member_hashes[obj]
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

    h = hashlib.sha256()
    for chunk in extra_chunks:
        h.update(chunk)
        h.update(b"\x00")
    for name in sorted(member_hashes.keys()):
        h.update(f"{name}:{member_hashes[name].hexdigest()}\n".encode())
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


def run_self_test() -> int:
    """Verify instruction and dispatch checks on synthetic mutants."""
    match = AARCH64_INSN_LINE_RE.match("  10: 4e82a420   .inst 0x4e82a420 // undefined")
    if not match or match[2] not in AARCH64_UNDECODED:
        sys.stderr.write("[FAIL] check_isa self-test: missed undecoded ARM instruction\n")
        return 1

    cases = [
        ("avx2", [0xc5, 0xfd, 0xdb, 0xc1], "vpand", "%ymm1,%ymm0,%ymm0", "",
         {"avx2": True, "avx512": False, "avx512bw": False, "avx512dq": False}),
        ("avx2_vpshufb_vex", [0xc4, 0xe2, 0x7d, 0x00, 0xc1], "vpshufb", "%ymm1,%ymm0,%ymm0", "",
         {"avx": True, "avx512": False, "avx512bw": False, "avx512dq": False}),
        ("avx2_maddubs", [0xc4, 0xe2, 0x7d, 0x04, 0xc1], "vpmaddubsw", "%ymm1,%ymm0,%ymm0", "",
         {"vpmaddubsw": True, "avx512": False, "avx512bw": False}),
        ("avx2_madd", [0xc5, 0xfd, 0xf5, 0xc1], "vpmaddwd", "%ymm1,%ymm0,%ymm0", "",
         {"vpmaddwd": True, "avx512": False, "avx512bw": False}),
        ("prefix_evex", [0x67, 0x62, 0xf1, 0x7c, 0x28, 0x10, 0x00], "vmovups", "(%eax),%ymm0", "",
         {"avx512": True, "avx2": False, "avx512bw": False, "avx512dq": False}),
        ("avx512f_vfmadd231ps", [0x62, 0xf2, 0x7d, 0x48, 0xb8, 0xc1], "vfmadd231ps", "%zmm1,%zmm0,%zmm0", "",
         {"avx512": True, "fma": True, "avx512bw": False, "avx512dq": False, "vnni_evex": False}),
        ("avx512f_vpxord", [0x62, 0xf1, 0x7d, 0x48, 0xef, 0xc1], "vpxord", "%zmm1,%zmm0,%zmm0", "",
         {"avx512": True, "avx512bw": False, "avx512dq": False}),
        ("avx512f_kmovw", [0xc5, 0xf8, 0x92, 0xc0], "kmovw", "%eax,%k0", "",
         {"avx512": True, "avx512bw": False, "avx512dq": False}),
        ("avx512bw_vpshufb", [0x62, 0xf2, 0x7d, 0x48, 0x00, 0xc1], "vpshufb", "%zmm1,%zmm0,%zmm0", "",
         {"avx512": True, "avx512bw": True, "avx512dq": False, "vnni_evex": False}),
        ("avx512bw_vpmaddubsw", [0x62, 0xf2, 0x7d, 0x48, 0x04, 0xc1], "vpmaddubsw", "%zmm1,%zmm0,%zmm0", "",
         {"avx512": True, "avx512bw": True, "avx512dq": False}),
        ("avx512bw_vmovdqu8", [0x62, 0xf1, 0x7f, 0x48, 0x6f, 0x00], "vmovdqu8", "(%rax),%zmm0", "",
         {"avx512": True, "avx512bw": True, "avx512dq": False}),
        ("avx512bw_kmovd", [0xc5, 0xfb, 0x92, 0xc0], "kmovd", "%eax,%k0", "",
         {"avx512": True, "avx512bw": True, "avx512dq": False}),
        ("avx512dq_vpmullq", [0x62, 0xf2, 0xfd, 0x48, 0x40, 0xc1], "vpmullq", "%zmm1,%zmm0,%zmm0", "",
         {"avx512": True, "avx512dq": True, "avx512bw": False, "vnni_evex": False}),
        ("avx512dq_vxorps", [0x62, 0xf1, 0x7c, 0x48, 0x57, 0xc1], "vxorps", "%zmm1,%zmm0,%zmm0", "",
         {"avx512": True, "avx512dq": True, "avx512bw": False}),
        ("avx512dq_kmovb", [0xc5, 0xf9, 0x92, 0xc0], "kmovb", "%eax,%k0", "",
         {"avx512": True, "avx512dq": True, "avx512bw": False}),
        ("evex_vnni_ymm", [0x62, 0xF2, 0x75, 0x28, 0x51, 0x01], "vpdpbusds", "(%rcx),%ymm1,%ymm0", "",
         {"vnni_evex": True, "avx512": True, "avx512bw": False, "avx512dq": False,
          "vnni_vex": False, "avx": True, "legacy_sse": False}),
        ("evex_vnni_zmm", [0x62, 0xF2, 0x7D, 0x48, 0x50, 0xC1], "vpdpbusd", "%zmm1,%zmm0,%zmm0", "",
         {"vnni_evex": True, "avx512": True, "avx512bw": False, "avx512dq": False, "vnni_vex": False}),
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

    # Dispatch contract checker fail-closed sanity test
    broken_dispatch = """
    bool detect_avx2_fma() noexcept { return max_leaf < 7 && (ecx & (1u << 27)) && (ecx & (1u << 28)) && (ecx & (1u << 12)) && (xcr0 & 0x6u) && (ebx & (1u << 5)); }
    bool detect_avx512() noexcept { return detect_avx2_fma() && (ebx & (1u << 16)); }
    """
    errs = check_dispatch_contract(broken_dispatch, expect_avx512=True, expect_avx512_vnni=False)
    if len(errs) < 2:
        sys.stderr.write("[FAIL] check_isa self-test: dispatch contract checker missed missing XCR0 0xE6 / AVX512VL\n")
        return 1
    return 0


def check(args):
    arm = args.arch == "aarch64"
    dispatch_source_path = args.dispatch_source
    if not dispatch_source_path and not arm:
        default_src = Path(__file__).resolve().parent.parent / "src" / "effects_simd.cpp"
        if default_src.is_file():
            dispatch_source_path = str(default_src)

    dispatch_text = ""
    if dispatch_source_path and not arm:
        dispatch_text = Path(dispatch_source_path).read_text(encoding="utf-8")

    asm = subprocess.check_output([args.objdump, "-d", args.archive], text=True)

    cache_dir = args.cache_dir or os.environ.get("DSEG_PROOF_CACHE", "")
    khash = None
    cache_path = None
    if cache_dir:
        script_bytes = Path(__file__).read_bytes()
        extra = [
            script_bytes,
            f"arch={args.arch};dotprod={args.expect_dotprod};512={args.expect_avx512};vnni={args.expect_avx512_vnni}".encode(),
            dispatch_text.encode("utf-8"),
        ]
        khash = compute_asm_khash(asm, extra)
        cache_path = Path(cache_dir) / f"isa_{khash}.json"
        if cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("status") == "PASS" and cached.get("khash") == khash:
                    print(f"[CACHE HIT] K-hash={khash[:16]} (dseg_isa_check)")
                    return 0
            except (OSError, json.JSONDecodeError):
                pass
        print(f"[CACHE MISS] K-hash={khash[:16]} (dseg_isa_check)")

    if run_self_test():
        return 1
    print("[PASS] Raw-byte decoder self-test")

    if not arm and dispatch_text:
        dispatch_errors = check_dispatch_contract(
            dispatch_text, args.expect_avx512, args.expect_avx512_vnni
        )
        if dispatch_errors:
            print("\n".join(dispatch_errors), file=sys.stderr)
            return 1
        print("[PASS] Dispatch contract CPUID/XCR0 check")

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
    dotprod = "effects_simd_dotprod.cpp.o"
    if arm and args.expect_dotprod:
        required[dotprod] = ("conv1x1_q8_nchw_dotprod",)
        required["effects_simd.cpp.o"] += ("cpu_supports_dotprod",)
    if not arm:
        required[avx] = ("get_avx2_ops", "conv1x1_q8_nchw_avx2")
        if args.expect_avx512:
            required[avx512] = ("get_avx512_ops",)
        if args.expect_avx512_vnni:
            required[avx512_vnni] = ("get_avx512_vnni_ops",)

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
            hashes[obj].update(("@" + match[1] + "\n").encode())
            continue
        match = (AARCH64_INSN_LINE_RE if arm else RAW_INSN_LINE_RE).match(line)
        if not match:
            continue
        if arm:
            _, mn, operands = match.groups("")
            # Apple attaches vector shapes to mnemonics (sdot.4s), GNU to operands (v0.4s).
            op = mn.split(".")[0]
            flags = {
                "neon": AARCH64_NEON_OP_RE.search(operands),
                "dotprod": op in ("sdot", "udot"),
                "i8mm": op in ("usdot", "sudot", "smmla", "ummla", "usmmla"),
                "bad": mn in AARCH64_UNDECODED,
            }
        else:
            raw, prefix, mn, operands = match.groups("")
            flags = classify_x86(bytes.fromhex(raw), mn, operands, prefix)
        counts[obj]["total"] += 1
        hashes[obj].update((normalize_insn_for_sig(mn, operands) + "\n").encode())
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
            forbidden.append("i8mm")
            if obj == dotprod and args.expect_dotprod:
                need.append("dotprod")
            else:
                forbidden.append("dotprod")
            if obj == "effects_simd.cpp.o":
                need.append("neon")
        else:
            forbidden += ["bmi", "aes", "vnni_vex", "sse42"]
            if obj == avx512_vnni:
                need += ["avx512", "vnni_evex", "vzeroupper"]
                forbidden += ["avx512bw", "avx512dq", "legacy_sse"]
            elif obj == avx512:
                need += ["avx512", "fma", "vzeroupper"]
                forbidden += ["avx512bw", "avx512dq", "vnni_evex", "legacy_sse"]
            elif obj == avx:
                need += ["avx2", "fma", "vzeroupper", "vpmaddubsw", "vpmaddwd"]
                forbidden += ["avx512", "avx512bw", "avx512dq", "vnni_evex", "legacy_sse"]
            else:
                forbidden += [
                    "sse3", "ssse3", "sse41", "avx", "avx2", "fma",
                    "avx512", "avx512bw", "avx512dq", "vnni_evex", "vzeroupper",
                ]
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
    if cache_path and khash:
        write_cache_atomic(cache_path, {
            "status": "PASS",
            "tool": "check_isa",
            "khash": khash,
            "arch": args.arch,
        })
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--archive")
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--expect-dotprod", action="store_true")
    parser.add_argument("--expect-avx512", action="store_true")
    parser.add_argument("--expect-avx512-vnni", action="store_true")
    parser.add_argument("--dispatch-source", default="")
    parser.add_argument("--cache-dir", default="")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if run_self_test():
            sys.exit(1)
        print("[PASS] Raw-byte decoder self-test")
        sys.exit(0)
    if not args.archive:
        parser.error("--archive is required")
    sys.exit(check(args))
