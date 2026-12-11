"""
experiments/probe_alpha_defect_n13.py — Exact investigation of two newly sharpened
inductive conjectures discovered by our engine:
  1. Alpha-Defect Bound: Does every tree on n <= 13 vertices have delta_alpha(T) <= 1?
     If not, what is the exact minimal tree with delta_alpha(T) >= 2?
  2. Universal Transfer-Reducibility at n = 12 (551 trees):
     What percentage of all 551 trees on n = 12 vertices are constructively proved
     graceful via Hrnčiar-Haviar reflection transfers from Rosa caterpillars?
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from conjecture_discovery import (
    find_graceful_with_constraint,
    run_transfer_proof_coverage,
)
from core import build_adj, enumerate_free_trees_c, is_caterpillar


def main():
    t0 = time.time()
    # 1. Exact alpha-defect distribution at n = 13 (1,301 trees)
    n = 13
    trees = enumerate_free_trees_c(n)
    dist = Counter()
    defect_ge2 = []
    for tid, edges in enumerate(trees):
        adj = build_adj(n, edges)
        if is_caterpillar(n, adj):
            dist[0] += 1
            continue
        if find_graceful_with_constraint(n, edges, require_alpha=True, max_nodes=300000) is not None:
            dist[0] += 1
        elif find_graceful_with_constraint(n, edges, max_defect=1, max_nodes=400000) is not None:
            dist[1] += 1
        else:
            # Verify defect 2
            if find_graceful_with_constraint(n, edges, max_defect=2, max_nodes=500000) is not None:
                dist[2] += 1
            else:
                dist["3+"] += 1
            defect_ge2.append({"tree_id": tid, "edges": edges})

    print(f"[n=13 Alpha-Defect] total={len(trees)}, dist={dict(dist)}, "
          f"alpha_pct={100.0*dist[0]/len(trees):.2f}%, defect_ge2={len(defect_ge2)}")
    if defect_ge2:
        print(f"  First defect>=2 tree at n=13: {defect_ge2[0]}")

    # 2. Hrnčiar-Haviar Transfer-Proof coverage at n = 12 (all 551 trees)
    tr12 = run_transfer_proof_coverage((12,))
    d12 = tr12[12]
    print(f"[n=12 Transfer-Proof BFS] {d12['total_constructively_proved']}/{d12['total_trees']} "
          f"({d12['coverage_pct']}%) proved! depths={d12['by_transfer_depth']}")

    out_path = ROOT / "results" / "probe_n12_n13.json"
    out_path.write_text(json.dumps({
        "n13_alpha_defect": {
            "total": len(trees),
            "distribution": {str(k): v for k, v in dist.items()},
            "alpha_pct": round(100.0 * dist[0] / len(trees), 2),
            "defect_ge2_examples": defect_ge2[:5],
        },
        "n12_transfer_proof": d12,
        "elapsed_sec": round(time.time() - t0, 2),
    }, indent=2))
    print(f"Saved to {out_path} in {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
