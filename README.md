# Graceful Tree Conjecture (Rosa 1967) — AI + Constructive + High-Performance Verification Platform

An end-to-end mathematical research and AI-assisted discovery codebase attacking **Rosa's Graceful Tree Conjecture (1967)**: *every finite tree $T$ on $m$ edges admits a bijective vertex labeling $f: V(T) \to \{0, 1, \dots, m\}$ such that $\{|f(u) - f(v)| : (u,v) \in E(T)\} = \{1, 2, \dots, m\}$.*

## Project Architecture

```text
graceful-trees/
├── c_engine/
│   ├── graceful_engine.c          # Exact Jordan-centroid free-tree generator (OEIS A000055),
│   │                              # independent exact verifier, O(n) caterpillar alpha-labeler,
│   │                              # 64-bit bitmask difference-first backtracking,
│   │                              # incremental O(deg(u)+deg(v)) Tabu/SA solver, 14-thread CLI
│   ├── graceful_engine            # Compiled macOS ARM64 binary (-O3 -pthread)
│   └── libgraceful.dylib          # Shared library bridged to Python via ctypes
├── src/
│   ├── core.py                    # ctypes C bridge, independent pure-Python verifier,
│   │                              # structural invariants, alpha-defect, diverse tree generators
│   ├── constructive.py            # Rosa (1967) caterpillar alpha-labeling, Koh-Rogers-Tan (1979)
│   │                              # rooted-product theorem + automatic decomposition detector,
│   │                              # Hrnčiar-Haviar (2001) exact reflection transfer operations
│   ├── conjecture_discovery.py    # Automated inductive hypothesis tester (H1–H7),
│   │                              # Hrnčiar-Haviar constructive transfer-proof BFS,
│   │                              # AlphaCode-style constructive program synthesizer
│   ├── gnn_rl.py                  # Size-invariant 3-layer Tree-GNN (GIN) + Imitation Warm-Start
│   │                              # + Advantage Actor-Critic RL + Beam Search + Attribution
│   └── adversarial_hunter.py      # n <= 100 & n = 150 structured family stress test +
│                                  # Prune-and-Regraft evolutionary adversarial counterexample hunter
├── experiments/
│   ├── probe_alpha_defect_n13.py  # Exact alpha-defect at n=13 & transfer-proof BFS at n=12
│   └── eval_gnn_guided_search.py  # AlphaZero-style GNN-guided backtracking benchmark
├── tests/
│   └── test_graceful.py           # Automated verification & soundness tests
├── results/                       # Machine-readable JSON logs & trained GNN weights
└── reports/
    └── GRACEFUL_TREE_RESEARCH_REPORT.md
```

## Quick Start

```bash
# 1. Compile C engine + shared library (macOS ARM64 / Linux)
cd c_engine
clang -O3 -pthread -DGRACEFUL_MAIN -o graceful_engine graceful_engine.c -lm
clang -O3 -shared -fPIC -o libgraceful.dylib graceful_engine.c -lm

# 2. Verify exact OEIS A000055 counts & exhaustively verify all trees n=2..21 (3.49M trees)
./graceful_engine count 20
./graceful_engine verify 2 21 14

# 3. Run unit & theorem verification tests
cd ..
python3 tests/test_graceful.py

# 4. Run automated conjecture discovery & constructive transfer-proof BFS
python3 src/conjecture_discovery.py
python3 experiments/probe_alpha_defect_n13.py

# 5. Train & benchmark Tree-GNN + RL agent and neural-guided search
python3 src/gnn_rl.py
python3 experiments/eval_gnn_guided_search.py

# 6. Run n <= 100 / n = 150 stress test & evolutionary adversarial counterexample hunter
python3 src/adversarial_hunter.py
```
