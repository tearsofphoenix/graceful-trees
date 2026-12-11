# Publication & Submission Guide (Without an arXiv Endorser)

**Manuscript**: *Spine-Folding Algebra, Parity Obstructions, and Defect-Tolerant Inductive Closure for Rosa's Graceful Tree Conjecture*  
**Author**: Isaac Liu (Panda Intelligence Software LTD, `i@pandacat.ai`, ORCID `0009-0003-7255-9217`)  
**Zenodo DOI**: `10.5281/zenodo.25089490` (Concept DOI: `10.5281/zenodo.25089489`)  
**Files**: `paper/graceful_trees_constructive_algebra.tex` and `paper/graceful_trees_constructive_algebra.pdf` (AMS `amsart`, MSC 2020: Primary `05C78`; Secondary `05C05, 05B35, 05C85`).

---

## 1. Recommended 3-Step Publication Roadmap

Because arXiv `math.CO` requires an endorser for first-time submitters without an institutional `.edu` affiliation, the cleanest, zero-friction path is:

### Step 1 — Immediate Public Timestamp & Permanent DOI (Today, ~5 minutes, No Endorser Needed)
1. **Make the GitHub repository public and cut release `v1.0.0`**:
   ```bash
   gh repo edit tearsofphoenix/graceful-trees --visibility public --accept-visibility-change-consequences
   gh release create v1.0.0 \
     paper/graceful_trees_constructive_algebra.pdf \
     paper/graceful_trees_constructive_algebra.tex \
     --title "v1.0.0 — Preprint & Exact Verification Suite" \
     --notes "Camera-ready 20-page manuscript, O(n) constructive algorithms, C/Python independent verifiers, and exhaustive JSON certificates (n<=15 free trees, n<=14 even-order rooted trees)."
   ```
2. **Mint a permanent DOI on Zenodo** (free, CERN-hosted, universally accepted by journals and ORCID, does **not** conflict with arXiv or peer-reviewed submission):
   - Sign in at https://zenodo.org with GitHub + link ORCID `0009-0003-7255-9217`.
   - Enable `tearsofphoenix/graceful-trees` in Zenodo's GitHub integration (or upload the `v1.0.0` PDF + source directly as a *Preprint* with license `CC BY 4.0`).
   - Result: instant citable DOI (`10.5281/zenodo.xxxxxxx`) synced automatically to your ORCID profile.
   - *(Optional alternative/mirror: **OSF Preprints** at https://osf.io/preprints — also free, instant DOI, no endorser needed. Avoid viXra if you plan to submit to top combinatorics journals, as some referees view viXra unfavorably whereas Zenodo/GitHub/OSF are standard.)*

### Step 2 — Direct Peer-Reviewed Journal Submission (No arXiv Required!)
No math journal requires an arXiv preprint before submission. Recommended venues ranked by fit, prestige, and turnaround:

| Priority | Journal | APC / Open Access | Why It Fits This Paper |
|---:|---|---|---|
| **1 (Top Pick)** | **The Electronic Journal of Combinatorics (E-JC)** (`combinatorics.org`) | **$0 (Diamond OA)** | Top-tier combinatorics journal; home of Gallian's Dynamic Survey DS6 on graph labelings; welcomes constructive + verified computational results; double-blind/standard refereeing, no paywall. |
| **2 (Classic Home)** | **Discrete Mathematics** (Elsevier) | $0 (subscription option) | Classic venue of Koh–Rogers–Tan (1980) and Hrnčiar–Haviar (2001), both directly extended by our theorems. |
| **3 (Fast & Friendly)** | **Australasian Journal of Combinatorics (AJC)** (`ajc.maths.uq.edu.au`) | **$0 (Diamond OA)** | Very welcoming to graph labeling & tree decomposition theorems; historically strong referee pool in graceful labelings; fair and reasonably fast review. |
| **4 (Comp + Theory)** | **Experimental Mathematics** (Taylor & Francis) | $0 (subscription option) | Excellent fit if emphasizing the discovery pipeline (exhaustive audits, MDG & $\EEven$ conjectures, reconfiguration dynamics) alongside the proved theorems. |
| **5 (Broad Graph Theory)** | **Graphs and Combinatorics** (Springer) | $0 (subscription option) | Strong international graph theory journal; good fit for constructive tree labeling and Bermond lobster progress. |

> **Submission tip**: Submit to **one journal at a time** (start with **E-JC** or **Discrete Mathematics**). Upload `graceful_trees_constructive_algebra.pdf` and mention the public GitHub/Zenodo reproducibility archive in the cover letter.

### Step 3 — Obtain an arXiv `math.CO` Endorser (In Parallel with Step 2)
Once Step 1 gives you a clean public PDF + GitHub/Zenodo link:
1. Start a draft submission on https://arxiv.org under **`math.CO` (Combinatorics)** — arXiv will give you a 6-character **endorsement code**.
2. Email 2–3 active researchers in graceful labelings / `math.CO` (one at a time or spaced politely) with your public PDF link, 3-bullet summary, and endorsement code. Good candidates who actively work on graceful trees / graph labelings and are eligible `math.CO` endorsers:
   - **Wenjie Fang** (author of `arXiv:1003.3045`, exhaustive verification of GTC to $n \le 35$; directly cited in our paper)
   - **Joseph A. Gallian** (University of Minnesota Duluth; author of the *Dynamic Survey of Graph Labeling* DS6 in E-JC — also consider emailing him the paper once published/preprinted so your new theorems are indexed in DS6!)
   - Recent `math.CO` authors on arXiv publishing on graceful trees / $\alpha$-labelings / lobster trees (search `arXiv math.CO "graceful" OR "alpha-labeling"` for papers from the last 12–24 months).
3. Once endorsed, run `make -C paper arxiv` to generate `paper/graceful_trees_constructive_algebra_arxiv.tar.gz` and upload it directly to arXiv.

---

## 2. Ready-to-Send Email Templates

### A. arXiv `math.CO` Endorsement Request Email

**Subject**: `Request for arXiv math.CO endorsement: Constructive theorems on Rosa's Graceful Tree Conjecture`

```text
Dear Professor [Last Name],

I hope this message finds you well. I am an independent researcher (Isaac Liu, Panda Intelligence Software LTD; ORCID: 0009-0003-7255-9217) preparing to submit a manuscript to arXiv (math.CO) on constructive methods for Rosa's Graceful Tree Conjecture and Bermond's Lobster Conjecture, and I am writing to kindly ask whether you would consider endorsing my submission.

Title: Spine-Folding Algebra, Parity Obstructions, and Defect-Tolerant Inductive Closure for Rosa's Graceful Tree Conjecture
Zenodo Archive (DOI): https://doi.org/10.5281/zenodo.25089490
PDF: https://github.com/tearsofphoenix/graceful-trees/blob/main/paper/graceful_trees_constructive_algebra.pdf
Code & exact C/Python verifiers: https://github.com/tearsofphoenix/graceful-trees

Briefly, the paper proves:
1. A closed-form O(n) Spine-Folding Algebra (Exact Rosa Locality Identity + Theorems L1–L3) giving graceful labelings for unbounded-spine modular lobsters and depth-3 trees, together with modular parity-reflection and bridged double subdivided-star theorems (yielding zero-search proofs for 100% of all 6,446 diameter>=6 lobsters and 1,390 non-lobster trees for n<=15).
2. Exact parity and double-broom impossibility theorems classifying 100% (49/49) of non-star rooted trees failing f(r)=1 for n<=12, contrasted with closed-form f(r)=1 theorems (even double-stars, Universal 0->1 Two-Leg Lift, all 5 root orbits of S(2^k)^+) and an exhaustive zero-counterexample audit of the Even-Order f(r)=1 Conjecture through n<=14 (38,598 rooted trees).
3. Two defect-tolerant Rule D1 gluing theorems for hosts of alpha-defect 1 (via matched-size and Missing-Difference Graceful labelings), closing all 38,585 non-star even-order rooted trees for n<=14 bottom-up without circularity.

If you feel this work is appropriate for math.CO, my arXiv endorsement link / code is:
[PASTE ARXIV ENDORSEMENT URL / CODE HERE]

Thank you very much for your time and consideration.

Best regards,
Isaac Liu
Panda Intelligence Software LTD
i@pandacat.ai
https://orcid.org/0009-0003-7255-9217
```

---

### B. Journal Cover Letter Template (e.g., E-JC / Discrete Mathematics / AJC)

**Subject / Cover Letter**:

```text
Dear Editors,

Please consider our manuscript titled "Spine-Folding Algebra, Parity Obstructions, and Defect-Tolerant Inductive Closure for Rosa's Graceful Tree Conjecture" for publication in [Journal Name].

The paper addresses two classical bottlenecks in Rosa's Graceful Tree Conjecture (1967) and Bermond's Lobster Conjecture (1978): non-alpha host obstructions in cut-dilation constructions, and parity interference in rooted inductive labelings. Our main contributions include:

- Closed-form O(n) constructive families derived from a new Exact Rosa Locality Identity (Theorems L1–L3 for unbounded-spine modular lobsters and depth-3 trees), generalized modular parity-reflection theorems for uniform and heavy-leg stars-of-stars T(k,s;c) and T(k,s)^{+t}, and parity-unrestricted bridged double subdivided-star theorems S(2^{k_0},1^a) - P_d - S(2^{k_1}) (d in {1,2,3}). Combined with one Hrnčiar–Haviar leaf transfer and alpha-caterpillar bridge attachment, these zero-search theorems cover 13,174/13,188 (99.894%) of all free trees for n<=15, including 100% of all diameter>=6 lobsters and 100% of all non-lobster trees.
- Complete obstruction classification for rooted f(r)=1 labelings through n<=12 (49/49 non-star failures explained by a 3-line Unique-Even-Degree Parity Theorem and a Double-Broom Impossibility Theorem), contrasted with closed-form even-order f(r)=1 theorems and an exhaustive verification of all 38,598 even-order rooted trees through n<=14 with zero non-star counterexamples.
- Two defect-tolerant Rule D1 gluing theorems for hosts of alpha-defect 1 (including a Missing-Difference Graceful + hole-vertex construction), achieving 100% (38,585/38,585) zero-circularity bottom-up closure of the Even-Order f(r)=1 Conjecture through n<=14.

All constructive algorithms, independent C and Python verifiers, unit tests, and JSON certificates are publicly archived at https://github.com/tearsofphoenix/graceful-trees and Zenodo (DOI: 10.5281/zenodo.25089490), reproducible in under one minute via `python3 reproduce_paper.py`.

This manuscript is original, has not been published previously, and is not under consideration elsewhere.

Sincerely,
Isaac Liu
Panda Intelligence Software LTD
Email: i@pandacat.ai
ORCID: https://orcid.org/0009-0003-7255-9217
```
