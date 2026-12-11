# Spine-Folding Algebra, Parity Obstructions, and Defect-Tolerant Inductive Closure for Rosa's Graceful Tree Conjecture

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25089490.svg)](https://doi.org/10.5281/zenodo.25089490)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0003--7255--9217-A6CE39.svg)](https://orcid.org/0009-0003-7255-9217)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)

Companion code, independent C/Python verifiers, exhaustive JSON certificates, and camera-ready LaTeX manuscript for:

> **Isaac Liu** (Panda Intelligence Software LTD · `i@pandacat.ai` · ORCID [`0009-0003-7255-9217`](https://orcid.org/0009-0003-7255-9217))  
> *Spine-Folding Algebra, Parity Obstructions, and Defect-Tolerant Inductive Closure for Rosa's Graceful Tree Conjecture*  
> 📄 **Manuscript**: [`paper/graceful_trees_constructive_algebra.pdf`](paper/graceful_trees_constructive_algebra.pdf) (21 pages) · [`graceful_trees_constructive_algebra.tex`](paper/graceful_trees_constructive_algebra.tex) · **DOI**: [`10.5281/zenodo.25089490`](https://doi.org/10.5281/zenodo.25089490)

---

## Key Results

1. **Closed-Form $O(n)$ Spine-Folding Algebra & Modular Lobster Theorems (`L1`–`L3`, `N1`–`N4`)**
   - **Exact Spine-Edge & Rosa Locality Identities**: Under Rosa's $O(n)$ $\alpha$-labeling of $C(c_0,\dots,c_L)$, $|f(v_q)-f(v_{q+1})| = |V(C_{>q})|$, and for opposite-parity cuts $a < q < c$ the entire right tail $|V(C_{>c})|$ cancels identically.
   - **Unbounded-Spine Modular Lobsters (Theorem L3)**: Arbitrary chains of $k \ge 1$ local twin-star, single-star, and depth-3 modules interleaved with arbitrary caterpillar segments are graceful in $O(n)$ time (verified up to $k = 25$ modules, $n = 462$).
   - **Generalized Modular Parity Reflection & Bridged Double Subdivided Stars (Theorems N1, N2, N4)**: Closed-form $O(n)$ labelings for all $T(k,s;c)$, $T(k,s)^{+t}$, $S(2^{k_0}, 1^a) - S(2^{k_1})$, and parity-unrestricted $S(2^{k_0}, 1^a) - P_d - S(2^{k_1})$ ($d \in \{2, 3\}$).
   - **Zero-Search Coverage Audit ($n \le 15$, all $13{,}188$ free trees)**: **$13{,}174 / 13{,}188$ (`99.894%`)**, including **`100.000%` ($6{,}446 / 6{,}446$)** of all $\mathrm{diam} \ge 6$ lobsters and **`100.000%` ($1{,}390 / 1{,}390$)** of all non-lobster trees; all $14$ remaining trees have $\mathrm{diam} \in \{4, 5\}$ (already covered by Hrnčiar–Haviar 2001).

2. **Rooted $f(r)=1$ Obstruction Classification & Even-Order Universal $f(r)=1$ Conjecture ($\mathsf{E\text{-}Even}$)**
   - **100% Classification of Non-Star Failures ($n \le 12$)**: A 3-line *Unique-Even-Degree Parity Theorem* ($48/49$) and a *Double-Broom Impossibility Theorem* for $K_{1,s} - r - K_{1,s}$ ($1/49$) classify every non-star rooted tree failing $f(r)=1$.
   - **Closed-Form Even-Order $f(r)=1$ Theorems**: Even-order double-stars $D(a,b)$, Universal $0 \to 1$ Two-Leg Lift Lemma (`O1`), and Complete 5-Orbit $f(r)=1$ Theorem for $S(2^k)^+$ (`O2`, verified through $k=200$, $n=402$).
   - **Exhaustive Verification ($n \le 14$)**: All **$38{,}598$** even-order rooted trees verified with **0 non-star-center counterexamples** ($38{,}591 / 38{,}591$).

3. **Defect-Tolerant Rule D1 & 100% Zero-Circularity Bottom-Up Closure ($n \le 14$)**
   - **Two Defect-Tolerant Rule D1 Gluing Theorems**: Break the $\alpha$-host bottleneck for $\delta_\alpha(A)=1$ hosts via Matched-Size Bridge Dilation ($k = d_0$) and Missing-Difference Graceful (MDG) + Hole-Vertex Dilation ($k \ge d_0$).
   - **Zero-Circularity Bottom-Up $\mathsf{E\text{-}Even}$ Closure**: **$38{,}585 / 38{,}585$ (`100.000%`, `0` open)** across all non-star even-order rooted trees for $n \in \{4, 6, 8, 10, 12, 14\}$ (no backtracking on any target tree; every witness double-verified in C and Python).
   - **Exhaustive Universal MDG & Reconfiguration Dynamics**: Universal MDG verified on **$10{,}018 / 10{,}018$** $(T, d_0)$ pairs ($n \le 12$, 0 counterexamples); $100\%$ zero-trap sequential 2-SER descent to caterpillars ($n \le 9$).

---

## One-Command Verification & Reproduction

```bash
# 1. Quick verification (~2s): compiles C verifier if needed, runs all 13 theorem test suites,
#    and audits archived JSON certificates against every headline claim in the paper.
python3 reproduce_paper.py

# 2. Full reproduction (~55s): additionally re-runs the n<=15 free-tree audit (Exp N)
#    and the n<=14 zero-circularity E-Even closure (Exp O) from scratch.
python3 reproduce_paper.py --full

# 3. Rebuild the 20-page PDF manuscript (requires pdflatex) or package an arXiv tarball:
make -C paper pdf
make -C paper arxiv
```

---

## Repository Structure

```text
graceful-trees/
├── paper/
│   ├── graceful_trees_constructive_algebra.tex   # 20-page AMS LaTeX manuscript (incl. Appendix A)
│   ├── graceful_trees_constructive_algebra.pdf   # Compiled camera-ready PDF
│   ├── Makefile                                  # `make pdf` and `make arxiv`
│   └── SUBMISSION_GUIDE.md                       # Publishing roadmap, journal list & email templates
├── src/
│   ├── core.py                                   # ctypes C bridge, independent Python verifier, invariants
│   ├── constructive.py                           # All O(n) closed-form theorems (Rosa, KRT, L1–L3, N1–N4, O1–O2, D1)
│   ├── unified_laws.py                           # Unified gap-dilation & SER algebra library
│   ├── conjecture_discovery.py                   # Automated rooted hypothesis tester & HH transfer BFS
│   ├── gnn_rl.py                                 # Tree-GNN + RL heuristic exploration module
│   ├── adversarial_hunter.py                     # Large-n stress test & counterexample hunter
│   └── build_report.py                           # Generates reports/GRACEFUL_TREE_RESEARCH_REPORT.md
├── c_engine/
│   └── graceful_engine.c                         # Exact OEIS A000055 tree generator & independent C verifier
├── experiments/
│   ├── exp_a_missing_value_graceful.py           # Universal MDG (n<=12) & Defect-Tolerant Rule D1
│   ├── ...                                       # Full experimental progression (Exp A through Exp O)
│   ├── exp_n_bermond_lobster_scale_and_theorems.py   # n<=15 zero-search audit (13,188 trees) & N1–N4
│   └── exp_o_even_n14_closure_and_f1_theorems.py     # n<=14 zero-circularity E-Even closure (38,585 trees)
├── tests/
│   └── test_graceful.py                          # 13 independent C + Python soundness & theorem test suites
├── results/                                      # Machine-readable JSON verification certificates
├── reports/
│   └── GRACEFUL_TREE_RESEARCH_REPORT.md          # Complete 13-section technical research log
├── reproduce_paper.py                            # One-command verifier & headline audit runner
├── CITATION.cff                                  # Standardized GitHub / Zenodo citation metadata
└── LICENSE                                       # MIT License (code); CC BY 4.0 (manuscript)
```

---

## Citation

Machine-readable metadata is provided in [`CITATION.cff`](CITATION.cff). BibTeX:

```bibtex
@misc{Liu2026GracefulTrees,
  author       = {Isaac Liu},
  title        = {Spine-Folding Algebra, Parity Obstructions, and Defect-Tolerant Inductive Closure for Rosa's Graceful Tree Conjecture},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25089490},
  note         = {ORCID: 0009-0003-7255-9217},
  url          = {https://doi.org/10.5281/zenodo.25089490}
}
```

## License

- **Code, verifiers, and scripts**: [MIT License](LICENSE).
- **Manuscript (`paper/`) and research report (`reports/`)**: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
