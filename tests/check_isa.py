#!/usr/bin/env python3
"""Check raw x86/AArch64 instruction prefixes, SIMD boundaries, dispatch contract, and symbols in libdseg.a.

Thin project adapter over the unified `simd_verify` package (auto-falls back to
`tests/_vendor/simd-verify/src/simd_verify`).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
VENDOR_DIR = TESTS_DIR / "_vendor" / "simd-verify" / "src"
if str(VENDOR_DIR) not in sys.path:
    sys.path.append(str(VENDOR_DIR))

from simd_verify.cache import file_sha256  # noqa: E402
from simd_verify.isa import (  # noqa: E402
    PolicyError,
    audit_archive,
    check_dispatch_contract,
    load_policy_toml,
    run_decoder_self_test,
)

POLICY_PATH = TESTS_DIR / "verify.toml"

AVX2_DISPATCH_REQS = (
    ("max_leaf < 7", r"max_leaf\s*<\s*7"),
    ("OSXSAVE (CPUID.1:ECX[27])", r"1u\s*<<\s*27"),
    ("AVX (CPUID.1:ECX[28])", r"1u\s*<<\s*28"),
    ("FMA (CPUID.1:ECX[12])", r"1u\s*<<\s*12"),
    ("XCR0 0x06 (XMM+YMM)", r"0x0?6u"),
    ("AVX2 (CPUID.7.0:EBX[5])", r"1u\s*<<\s*5"),
)

AVX512_DISPATCH_REQS = (
    ("detect_avx2_fma() chain", r"detect_avx2_fma\s*\(\s*\)"),
    ("XCR0 0xE6 (XMM+YMM+opmask+ZMM)", r"0x[eE]6u"),
    ("AVX512F (CPUID.7.0:EBX[16])", r"1u\s*<<\s*16"),
    ("AVX512VL (CPUID.7.0:EBX[31])", r"1u\s*<<\s*31"),
)

AVX512_VNNI_DISPATCH_REQS = (
    ("detect_avx512() chain", r"detect_avx512\s*\(\s*\)"),
    ("AVX512_VNNI (CPUID.7.0:ECX[11])", r"1u\s*<<\s*11"),
)


def audit_dseg_dispatch(source_text: str, expect_avx512: bool, expect_avx512_vnni: bool) -> list[str]:
    errors = check_dispatch_contract(
        source_text, required_patterns=AVX2_DISPATCH_REQS, function_name="detect_avx2_fma"
    )
    if expect_avx512:
        errors.extend(
            check_dispatch_contract(
                source_text, required_patterns=AVX512_DISPATCH_REQS, function_name="detect_avx512"
            )
        )
    if expect_avx512_vnni:
        errors.extend(
            check_dispatch_contract(
                source_text,
                required_patterns=AVX512_VNNI_DISPATCH_REQS,
                function_name="detect_avx512_vnni",
            )
        )
    return errors


def run_self_test() -> int:
    errs = run_decoder_self_test()
    if errs:
        for e in errs:
            sys.stderr.write(f"[FAIL] {e}\n")
        return 1
    broken = (
        "bool detect_avx2_fma() noexcept { return max_leaf < 7 && (ecx & (1u << 27)) "
        "&& (ecx & (1u << 28)) && (ecx & (1u << 12)) && (xcr0 & 0x6u) && (ebx & (1u << 5)); }\n"
        "bool detect_avx512() noexcept { return detect_avx2_fma() && (ebx & (1u << 16)); }\n"
    )
    if len(audit_dseg_dispatch(broken, expect_avx512=True, expect_avx512_vnni=False)) < 2:
        sys.stderr.write("[FAIL] self-test: dispatch contract checker missed missing XCR0 0xE6 / AVX512VL\n")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objdump", default="objdump")
    parser.add_argument("--archive")
    parser.add_argument("--arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--expect-dotprod", action="store_true")
    parser.add_argument("--expect-avx512", action="store_true")
    parser.add_argument("--expect-avx512-vnni", action="store_true")
    parser.add_argument("--dispatch-source", default="")
    parser.add_argument("--cache-dir", default=os.environ.get("DSEG_PROOF_CACHE", ""))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        if run_self_test():
            return 1
        print("[PASS] Raw-byte decoder & dispatch contract self-test")
        return 0

    if not args.archive:
        parser.error("--archive is required")

    if run_self_test():
        return 1

    dispatch_text = ""
    if args.arch != "aarch64":
        src_path = Path(args.dispatch_source) if args.dispatch_source else (TESTS_DIR.parent / "src" / "effects_simd.cpp")
        if src_path.is_file():
            dispatch_text = src_path.read_text(encoding="utf-8")
            d_errs = audit_dseg_dispatch(dispatch_text, args.expect_avx512, args.expect_avx512_vnni)
            if d_errs:
                sys.stderr.write("\n".join(d_errs) + "\n")
                return 1

    flags: list[str] = []
    if args.expect_dotprod:
        flags.append("expect_dotprod")
    if args.expect_avx512:
        flags.append("expect_avx512")
    if args.expect_avx512_vnni:
        flags.append("expect_avx512_vnni")

    try:
        policy = load_policy_toml(POLICY_PATH)
        res = audit_archive(
            args.archive,
            policy=policy,
            objdump=args.objdump,
            arch=args.arch,
            active_flags=flags,
            cache_dir=args.cache_dir,
            cache_prefix="dseg_isa",
            extra_cache_parts=(
                file_sha256(POLICY_PATH),
                hashlib.sha256(dispatch_text.encode("utf-8")).hexdigest(),
            ),
            run_self_test=False,
        )
    except (OSError, ValueError, PolicyError) as exc:
        sys.stderr.write(f"[FAIL] {exc}\n")
        return 1

    if res.cache_hit:
        print(f"[CACHE HIT] K-hash={res.khash[:16]} (dseg_isa_check)")
        return 0

    if not res.ok:
        sys.stderr.write("\n".join(res.errors) + "\n")
        return 1

    print(f"[PASS] ISA isolation and dispatch symbols verified ({len(res.objects)} objects, K-hash={res.khash[:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
