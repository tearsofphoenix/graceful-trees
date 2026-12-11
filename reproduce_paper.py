#!/usr/bin/env python3
"""
One-command reproducibility checker for:
  "Spine-Folding Algebra, Parity Obstructions, and Defect-Tolerant Inductive
   Closure for Rosa's Graceful Tree Conjecture" (Isaac Liu, 2026).

Default mode (~2s):
  1. Ensures the C shared library (c_engine/libgraceful.{dylib,so}) is built.
  2. Runs all 13 theorem & soundness test suites in tests/test_graceful.py
     (independent C + Python double verification).
  3. Cross-checks the archived JSON certificates in results/ against every
     headline metric reported in the manuscript.

Full mode (`python3 reproduce_paper.py --full`, ~55s):
  Also re-runs the two headline exhaustive audits from scratch:
    - experiments/exp_n_bermond_lobster_scale_and_theorems.py  (all 13,188 trees n<=15)
    - experiments/exp_o_even_n14_closure_and_f1_theorems.py    (all 38,585 even rooted trees n<=14)
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
C_DIR = ROOT / "c_engine"
RESULTS_DIR = ROOT / "results"


def ensure_c_library() -> None:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    lib_path = C_DIR / f"libgraceful.{ext}"
    if lib_path.exists():
        print(f"[OK] C verifier library found: {lib_path.relative_to(ROOT)}")
        return
    print(f"[BUILD] Compiling {lib_path.relative_to(ROOT)} ...")
    cc = "clang" if platform.system() == "Darwin" else "gcc"
    subprocess.run(
        [cc, "-O3", "-shared", "-fPIC", "-o", str(lib_path), "graceful_engine.c", "-lm"],
        cwd=C_DIR,
        check=True,
    )
    print(f"[OK] Compiled {lib_path.relative_to(ROOT)}")


def run_script(rel_path: str) -> None:
    print(f"\n[RUN] python3 {rel_path}")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, str(ROOT / rel_path)], cwd=ROOT, check=True)
    print(f"[OK] {rel_path} finished in {time.perf_counter() - t0:.2f}s")


def audit_certificates() -> None:
    print("\n[AUDIT] Cross-checking archived JSON certificates against manuscript headline claims ...")

    # 1. Universal MDG (Exp A): 10,018 / 10,018 for n=3..12
    exp_a = json.loads((RESULTS_DIR / "exp_a_missing_value_graceful.json").read_text())
    a1_pairs = sum(v["total_T_d0_pairs"] for v in exp_a["a1_universal_mdg"]["by_n"].values())
    a1_fails = sum(v["mdg_fail_pairs"] for v in exp_a["a1_universal_mdg"]["by_n"].values())
    assert a1_pairs == 10018 and a1_fails == 0, f"MDG mismatch: {a1_pairs}, fails={a1_fails}"
    print(f"  [PASS] Universal MDG (n=3..12): {a1_pairs:,}/{a1_pairs:,} pairs (0 failures)")

    # 2. Exhaustive E-Even at n=14 (Exp I): 32,973 rooted trees, 0 non-star failures
    exp_i = json.loads((RESULTS_DIR / "exp_i_even_n_f1_inductive_proof.json").read_text())
    i1 = exp_i["i1_even_n14_exhaustive"]
    assert i1["rooted_total"] == 32973 and i1["total_fails"] == 1 and i1["nonstar_fails"] == 0, i1
    print(
        f"  [PASS] Exhaustive E-Even at n=14: {i1['rooted_total']:,} rooted trees, "
        f"{i1['nonstar_fails']} non-star failures (sole fail = star center)"
    )

    # 3. Zero-search free-tree & Bermond lobster audit n<=15 (Exp N)
    exp_n = json.loads((RESULTS_DIR / "exp_n_bermond_lobster_scale_and_theorems.json").read_text())
    ns = exp_n["n4_exhaustive_scale_audit_n7_n15"]["summary"]
    assert ns["all_trees_n1_to_max"]["covered"] == 13174 and ns["all_trees_n1_to_max"]["total"] == 13188, ns
    assert ns["diam_ge_6_lobsters"]["FULL_zero_search"]["covered"] == 6446, ns
    assert ns["diam_ge_6_lobsters"]["total"] == 6446, ns
    assert ns["nonlobsters_all_n7_to_max"]["covered_by_L1_L2_k2_plus_1HH"] == 1390, ns
    assert ns["total_remaining_misses"] == 14, ns
    assert ns["remaining_misses_by_diameter"] == {"4": 10, "5": 4}, ns
    print(
        f"  [PASS] Zero-search audit (n<=15): {ns['all_trees_n1_to_max']['covered']:,}/"
        f"{ns['all_trees_n1_to_max']['total']:,} ({ns['all_trees_n1_to_max']['pct']}%), "
        f"diam>=6 lobsters 6,446/6,446 (100.000%), non-lobsters 1,390/1,390 (100.000%)"
    )

    # 4. Zero-circularity bottom-up E-Even closure n=4..14 (Exp O)
    exp_o = json.loads((RESULTS_DIR / "exp_o_even_n14_closure_and_f1_theorems.json").read_text())
    oc = exp_o["bottom_up_even_closure_n4_14"]
    assert oc["grand_proved"] == 38585 and oc["grand_total_nonstar_rooted"] == 38585, oc
    assert oc["grand_open"] == 0, oc
    assert oc["grand_diam_ge_6_proved"] == 33911 and oc["grand_diam_ge_6_total"] == 33911, oc
    print(
        f"  [PASS] Zero-circularity bottom-up E-Even closure (n=4..14): "
        f"{oc['grand_proved']:,}/{oc['grand_total_nonstar_rooted']:,} (100.000%, 0 open)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce and verify manuscript results.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also re-run headline exhaustive audits (Exp N and Exp O, ~55s total).",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    ensure_c_library()
    run_script("tests/test_graceful.py")

    if args.full:
        run_script("experiments/exp_n_bermond_lobster_scale_and_theorems.py")
        run_script("experiments/exp_o_even_n14_closure_and_f1_theorems.py")

    audit_certificates()
    print(f"\nALL MANUSCRIPT CHECKS PASSED in {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
