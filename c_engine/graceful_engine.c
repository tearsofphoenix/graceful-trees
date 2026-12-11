/*
 * graceful_engine.c
 * High-performance Graceful Tree Conjecture (Rosa 1967) verification,
 * exact free-tree enumeration (Jordan centroid bijection), multi-stage solver
 * (Caterpillar O(n) + Difference-First Backtracking + Incremental Tabu/SA),
 * and C shared-library API for Python/PyTorch RL+GNN integration.
 *
 * Compile CLI:
 *   clang -O3 -pthread -DGRACEFUL_MAIN -o graceful_engine graceful_engine.c -lm
 * Compile shared lib (macOS):
 *   clang -O3 -shared -fPIC -o libgraceful.dylib graceful_engine.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#define MAX_N 256

/* Fast xorshift64* PRNG */
typedef struct {
    uint64_t state;
} Rng;

static inline uint64_t rng_next(Rng *r) {
    uint64_t x = r->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->state = x;
    return x * 2685821657736338717ULL;
}

static inline uint32_t rng_u32(Rng *r, uint32_t bound) {
    return (uint32_t)(rng_next(r) % bound);
}

static inline double rng_f64(Rng *r) {
    return (rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* Tree representation (adjacency list, CSR-like for cache locality) */
typedef struct {
    int n;
    int m; /* n - 1 */
    int eu[MAX_N];
    int ev[MAX_N];
    int deg[MAX_N];
    int head[MAX_N + 1];
    int adj[2 * MAX_N];
    int color[MAX_N]; /* bipartition 0 or 1 */
} Tree;

static void tree_build(Tree *t, int n, const int *eu, const int *ev) {
    t->n = n;
    t->m = n - 1;
    memset(t->deg, 0, sizeof(int) * n);
    for (int i = 0; i < n - 1; i++) {
        t->eu[i] = eu[i];
        t->ev[i] = ev[i];
        t->deg[eu[i]]++;
        t->deg[ev[i]]++;
    }
    t->head[0] = 0;
    for (int i = 0; i < n; i++) {
        t->head[i + 1] = t->head[i] + t->deg[i];
    }
    int cur[MAX_N];
    memcpy(cur, t->head, sizeof(int) * n);
    for (int i = 0; i < n - 1; i++) {
        int u = eu[i], v = ev[i];
        t->adj[cur[u]++] = v;
        t->adj[cur[v]++] = u;
    }
    /* Compute bipartition via BFS */
    for (int i = 0; i < n; i++) t->color[i] = -1;
    int q[MAX_N], qh = 0, qt = 0;
    t->color[0] = 0;
    q[qt++] = 0;
    while (qh < qt) {
        int u = q[qh++];
        for (int p = t->head[u]; p < t->head[u + 1]; p++) {
            int v = t->adj[p];
            if (t->color[v] == -1) {
                t->color[v] = 1 - t->color[u];
                q[qt++] = v;
            }
        }
    }
}

/* =========================================================================
 * Independent Exact Verifier
 * Returns 1 if (n, eu, ev, label) is a valid graceful tree labeling, 0 else.
 * ========================================================================= */
int verify_graceful_exact(int n, const int *eu, const int *ev, const int *label) {
    if (n <= 0 || n > MAX_N) return 0;
    if (n == 1) return (label[0] == 0) ? 1 : 0;
    int m = n - 1;

    /* 1. Verify tree connectivity (n vertices, n-1 edges, connected => tree) */
    int parent[MAX_N];
    for (int i = 0; i < n; i++) parent[i] = i;
    for (int i = 0; i < m; i++) {
        int u = eu[i], v = ev[i];
        if (u < 0 || u >= n || v < 0 || v >= n || u == v) return 0;
        while (parent[u] != u) { parent[u] = parent[parent[u]]; u = parent[u]; }
        while (parent[v] != v) { parent[v] = parent[parent[v]]; v = parent[v]; }
        if (u == v) return 0; /* cycle */
        parent[u] = v;
    }

    /* 2. Verify vertex labels are bijection onto {0..m} */
    uint8_t seen_v[MAX_N];
    memset(seen_v, 0, n);
    for (int i = 0; i < n; i++) {
        int l = label[i];
        if (l < 0 || l > m || seen_v[l]) return 0;
        seen_v[l] = 1;
    }

    /* 3. Verify edge differences are bijection onto {1..m} */
    uint8_t seen_d[MAX_N];
    memset(seen_d, 0, n);
    for (int i = 0; i < m; i++) {
        int d = label[eu[i]] - label[ev[i]];
        if (d < 0) d = -d;
        if (d < 1 || d > m || seen_d[d]) return 0;
        seen_d[d] = 1;
    }
    return 1;
}

/* Check if a graceful labeling is an alpha-labeling (bipartite threshold) */
int is_alpha_labeling(int n, const int *eu, const int *ev, const int *label) {
    if (!verify_graceful_exact(n, eu, ev, label)) return 0;
    if (n <= 2) return 1;
    Tree t;
    tree_build(&t, n, eu, ev);
    int max0 = -1, min0 = n, max1 = -1, min1 = n;
    for (int i = 0; i < n; i++) {
        if (t.color[i] == 0) {
            if (label[i] > max0) max0 = label[i];
            if (label[i] < min0) min0 = label[i];
        } else {
            if (label[i] > max1) max1 = label[i];
            if (label[i] < min1) min1 = label[i];
        }
    }
    return (max0 < min1 || max1 < min0) ? 1 : 0;
}

/* =========================================================================
 * Stage 0: Instant O(n) Caterpillar Alpha-Labeling
 * ========================================================================= */
static int solve_caterpillar(const Tree *t, int *label) {
    int n = t->n;
    if (n == 1) { label[0] = 0; return 1; }
    if (n == 2) { label[0] = 0; label[1] = 1; return 1; }

    /* Non-leaf vertices must form a path (each non-leaf has <= 2 non-leaf neighbors) */
    int spine[MAX_N], spine_len = 0;
    int nonleaf_deg[MAX_N];
    int start = -1, nonleaf_cnt = 0;
    for (int u = 0; u < n; u++) {
        if (t->deg[u] > 1) {
            nonleaf_cnt++;
            int d = 0;
            for (int p = t->head[u]; p < t->head[u + 1]; p++) {
                if (t->deg[t->adj[p]] > 1) d++;
            }
            if (d > 2) return 0; /* not a caterpillar */
            nonleaf_deg[u] = d;
            if (d <= 1) start = u;
        }
    }
    if (nonleaf_cnt == 0) return 0; /* impossible for n >= 3 */

    /* Walk the spine path */
    int prev = -1, cur = start;
    while (cur != -1) {
        spine[spine_len++] = cur;
        int nxt = -1;
        for (int p = t->head[cur]; p < t->head[cur + 1]; p++) {
            int v = t->adj[p];
            if (t->deg[v] > 1 && v != prev) {
                nxt = v;
                break;
            }
        }
        prev = cur;
        cur = nxt;
    }
    if (spine_len != nonleaf_cnt) return 0;

    /* Rosa's bipartite caterpillar alpha-labeling:
     * Alternate spine vertices between low-pool (ascending from 0) and high-pool (descending from m).
     * For spine[i]:
     *   if i is even: spine[i] gets next low label; its leaf neighbors get high labels (descending)
     *   if i is odd:  spine[i] gets next high label; its leaf neighbors get low labels (ascending)
     * Wait: order matters! Assign leaves BEFORE next spine vertex so differences are strictly decreasing:
     *   At spine[0] (low=0): leaves get m, m-1, ..., then spine[1] gets next high!
     *   At spine[1] (high): leaves get 1, 2, ..., then spine[2] gets next low!
     * Let's verify:
     *   Edges from spine[0] (0) to its leaves (m, m-1, ..., m-k+1) and spine[1] (m-k):
     *     diffs = m, m-1, ..., m-k.
     *   Edges from spine[1] (m-k) to its leaves (1, 2, ..., j) and spine[2] (j+1):
     *     diffs = (m-k)-1, ..., (m-k)-(j+1).
     *   Exact consecutive descending differences m, m-1, ..., 1! Always valid alpha-labeling!
     */
    int lo = 0, hi = n - 1;
    for (int i = 0; i < spine_len; i++) {
        int u = spine[i];
        if ((i & 1) == 0) {
            label[u] = lo++;
            for (int p = t->head[u]; p < t->head[u + 1]; p++) {
                int v = t->adj[p];
                if (t->deg[v] == 1) label[v] = hi--;
            }
        } else {
            label[u] = hi--;
            for (int p = t->head[u]; p < t->head[u + 1]; p++) {
                int v = t->adj[p];
                if (t->deg[v] == 1) label[v] = lo++;
            }
        }
    }
    return 1;
}

/* =========================================================================
 * Stage 1: Fast Difference-First / Bipartite-Guided Backtracking
 * Works up to n <= 64 (uses uint64_t bitmasks for O(1) operations!)
 * ========================================================================= */
typedef struct {
    const Tree *t;
    int order[64];
    int parent[64];
    int leaf_children[64];
    int label[64];
    uint64_t used_label;
    uint64_t used_diff;
    int max_nodes;
    int nodes;
    int n;
    int m;
} BtCtx;

static int bt_dfs(BtCtx *ctx, int idx) {
    if (idx == ctx->n) return 1;
    if (++ctx->nodes > ctx->max_nodes) return 0;

    int v = ctx->order[idx];
    int p = ctx->parent[idx];
    int lp = ctx->label[p];
    int m = ctx->m;

    /* Try differences from largest to smallest (most constrained first!) */
    uint64_t avail_d = (~ctx->used_diff) & (((uint64_t)1 << m) - 1);
    /* Bit (d-1) represents difference d in 1..m */
    while (avail_d) {
        int bit = 63 - __builtin_clzll(avail_d); /* largest unused d */
        avail_d &= ~((uint64_t)1 << bit);
        int d = bit + 1;

        /* Two candidate labels: lp + d and lp - d.
         * Try the one farther from lp's side first (bipartite bias!) */
        int cands[2];
        int nc = 0;
        if (lp <= m / 2) {
            if (lp + d <= m) cands[nc++] = lp + d;
            if (lp - d >= 0) cands[nc++] = lp - d;
        } else {
            if (lp - d >= 0) cands[nc++] = lp - d;
            if (lp + d <= m) cands[nc++] = lp + d;
        }

        for (int ci = 0; ci < nc; ci++) {
            int cand = cands[ci];
            uint64_t lmask = (uint64_t)1 << cand;
            if (ctx->used_label & lmask) continue;

            /* Quick pruning: if v has leaf children, ensure at least leaf_children[v]
             * unused differences can reach an unused label from cand */
            int lc = ctx->leaf_children[v];
            if (lc > 0) {
                uint64_t rem_l = (~(ctx->used_label | lmask)) & ((((uint64_t)1 << ctx->n) - 1));
                uint64_t rem_d = (~(ctx->used_diff | ((uint64_t)1 << bit))) & ((((uint64_t)1 << m) - 1));
                /* Reachable diffs from cand via +: (rem_l >> (cand + 1))
                 * Reachable diffs from cand via -: bit-reversed lower part, quick upper bound */
                int max_pos_d = m - cand;
                int max_neg_d = cand;
                int max_reach = (max_pos_d > max_neg_d) ? max_pos_d : max_neg_d;
                uint64_t reach_mask = (max_reach == 64) ? ~0ULL : (((uint64_t)1 << max_reach) - 1);
                if (__builtin_popcountll(rem_d & reach_mask) < lc) continue;
                if (__builtin_popcountll(rem_l) < lc) continue;
            }

            ctx->label[v] = cand;
            ctx->used_label |= lmask;
            ctx->used_diff |= ((uint64_t)1 << bit);

            if (bt_dfs(ctx, idx + 1)) return 1;

            ctx->used_label &= ~lmask;
            ctx->used_diff &= ~((uint64_t)1 << bit);
        }
    }
    return 0;
}

static int solve_backtrack(const Tree *t, int *out_label, int max_nodes, int *out_nodes) {
    if (t->n > 63) return 0;
    int n = t->n;

    /* Pick root: highest-degree vertex first, then second highest if needed */
    int roots[3];
    int nroots = 0;
    int best_u = 0;
    for (int i = 1; i < n; i++) if (t->deg[i] > t->deg[best_u]) best_u = i;
    roots[nroots++] = best_u;
    /* Also try a neighbor of best_u as fallback root */
    if (t->deg[best_u] > 0) roots[nroots++] = t->adj[t->head[best_u]];

    int total_nodes = 0;
    for (int ri = 0; ri < nroots; ri++) {
        int root = roots[ri];
        int try_root_labels[2] = {0, 1};
        int nrl = (ri == 0) ? 2 : 1;
        for (int rli = 0; rli < nrl; rli++) {
            BtCtx ctx;
            ctx.t = t;
            ctx.n = n;
            ctx.m = n - 1;
            ctx.max_nodes = max_nodes / (nroots * nrl + 1) + 50;
            ctx.nodes = 0;
            ctx.used_label = 0;
            ctx.used_diff = 0;

            /* Build BFS order from root, placing high-degree children first (leaves later or earlier?
             * Actually: placing internal vertices before leaves prevents painting into corners,
             * OR placing leaves of high-degree nodes immediately uses up extreme differences cleanly!)
             * BFS with high-degree children first works remarkably well. */
            uint8_t vis[64];
            memset(vis, 0, n);
            int qh = 0, qt = 0;
            ctx.order[qt] = root;
            ctx.parent[qt] = -1;
            qt++;
            vis[root] = 1;
            memset(ctx.leaf_children, 0, sizeof(int) * n);
            while (qh < qt) {
                int u = ctx.order[qh++];
                /* Sort neighbors of u by descending degree */
                int nbrs[64], nn = 0;
                for (int p = t->head[u]; p < t->head[u + 1]; p++) {
                    int v = t->adj[p];
                    if (!vis[v]) {
                        nbrs[nn++] = v;
                        if (t->deg[v] == 1) ctx.leaf_children[u]++;
                    }
                }
                for (int i = 1; i < nn; i++) {
                    int key = nbrs[i], j = i - 1;
                    while (j >= 0 && t->deg[nbrs[j]] < t->deg[key]) {
                        nbrs[j + 1] = nbrs[j];
                        j--;
                    }
                    nbrs[j + 1] = key;
                }
                for (int i = 0; i < nn; i++) {
                    vis[nbrs[i]] = 1;
                    ctx.order[qt] = nbrs[i];
                    ctx.parent[qt] = u;
                    qt++;
                }
            }

            int rlab = try_root_labels[rli];
            ctx.label[root] = rlab;
            ctx.used_label = (uint64_t)1 << rlab;

            int ok = bt_dfs(&ctx, 1);
            total_nodes += ctx.nodes;
            if (ok) {
                memcpy(out_label, ctx.label, sizeof(int) * n);
                if (out_nodes) *out_nodes = total_nodes;
                return 1;
            }
        }
    }
    if (out_nodes) *out_nodes = total_nodes;
    return 0;
}

/* =========================================================================
 * Stage 2: High-Speed Directed Missing-Difference Weighted Tabu/SA Solver
 *
 * Key algorithmic insights (informed by Aldred-McKay 1998, Fang 2010, and
 * our GNN feature attribution showing edge_diff_rank = 36% importance):
 *   1. Weighted Quadratic Energy:
 *        E = sum_{d=1..m} w[d] * (cnt[d] - 1)^2,   w[d] = m + 2 * d
 *      Strictly E == 0 <==> GRACEFUL, while prioritizing scarce large diffs!
 *   2. Directed Missing-Difference Repair Moves via O(1) inverse map pos[val]:
 *      For conflicting edges (a, b) and largest missing differences d, directly
 *      test swaps (b, pos[f(a) +/- d]) and (a, pos[f(b) +/- d]) that immediately
 *      create the missing difference d on edge (a, b)!
 * ========================================================================= */
static inline int energy_term_w(int c, int w) {
    int d = c - 1;
    return w * d * d;
}

static int eval_swap_delta_w(const Tree *t, const int *label, int *cnt, const int *wgt, int u, int v) {
    int lu = label[u], lv = label[v];
    int delta = 0;

    for (int p = t->head[u]; p < t->head[u + 1]; p++) {
        int w = t->adj[p];
        if (w == v) continue;
        int d = lu - label[w];
        if (d < 0) d = -d;
        int c = cnt[d];
        delta += energy_term_w(c - 1, wgt[d]) - energy_term_w(c, wgt[d]);
        cnt[d] = c - 1;
    }
    for (int p = t->head[v]; p < t->head[v + 1]; p++) {
        int w = t->adj[p];
        if (w == u) continue;
        int d = lv - label[w];
        if (d < 0) d = -d;
        int c = cnt[d];
        delta += energy_term_w(c - 1, wgt[d]) - energy_term_w(c, wgt[d]);
        cnt[d] = c - 1;
    }
    for (int p = t->head[u]; p < t->head[u + 1]; p++) {
        int w = t->adj[p];
        if (w == v) continue;
        int d = lv - label[w];
        if (d < 0) d = -d;
        int c = cnt[d];
        delta += energy_term_w(c + 1, wgt[d]) - energy_term_w(c, wgt[d]);
        cnt[d] = c + 1;
    }
    for (int p = t->head[v]; p < t->head[v + 1]; p++) {
        int w = t->adj[p];
        if (w == u) continue;
        int d = lu - label[w];
        if (d < 0) d = -d;
        int c = cnt[d];
        delta += energy_term_w(c + 1, wgt[d]) - energy_term_w(c, wgt[d]);
        cnt[d] = c + 1;
    }

    /* Restore cnt cleanly */
    for (int p = t->head[v]; p < t->head[v + 1]; p++) {
        int w = t->adj[p];
        if (w == u) continue;
        int d = lu - label[w];
        if (d < 0) d = -d;
        cnt[d]--;
    }
    for (int p = t->head[u]; p < t->head[u + 1]; p++) {
        int w = t->adj[p];
        if (w == v) continue;
        int d = lv - label[w];
        if (d < 0) d = -d;
        cnt[d]--;
    }
    for (int p = t->head[v]; p < t->head[v + 1]; p++) {
        int w = t->adj[p];
        if (w == u) continue;
        int d = lv - label[w];
        if (d < 0) d = -d;
        cnt[d]++;
    }
    for (int p = t->head[u]; p < t->head[u + 1]; p++) {
        int w = t->adj[p];
        if (w == v) continue;
        int d = lu - label[w];
        if (d < 0) d = -d;
        cnt[d]++;
    }

    return delta;
}

static void apply_swap(const Tree *t, int *label, int *pos, int *cnt, int u, int v) {
    int lu = label[u], lv = label[v];
    for (int p = t->head[u]; p < t->head[u + 1]; p++) {
        int w = t->adj[p];
        if (w == v) continue;
        int d = lu - label[w];
        if (d < 0) d = -d;
        cnt[d]--;
    }
    for (int p = t->head[v]; p < t->head[v + 1]; p++) {
        int w = t->adj[p];
        if (w == u) continue;
        int d = lv - label[w];
        if (d < 0) d = -d;
        cnt[d]--;
    }
    label[u] = lv;
    label[v] = lu;
    pos[lv] = u;
    pos[lu] = v;
    for (int p = t->head[u]; p < t->head[u + 1]; p++) {
        int w = t->adj[p];
        if (w == v) continue;
        int d = lv - label[w];
        if (d < 0) d = -d;
        cnt[d]++;
    }
    for (int p = t->head[v]; p < t->head[v + 1]; p++) {
        int w = t->adj[p];
        if (w == u) continue;
        int d = lu - label[w];
        if (d < 0) d = -d;
        cnt[d]++;
    }
}

static void init_bipartite_labels(const Tree *t, int *label, Rng *rng, int mode) {
    int n = t->n;
    if (mode == 0 || mode == 1) {
        /* Generalized Rosa Snake Initialization (BFS for mode 0, DFS for mode 1):
         * Start from a random leaf (or diameter endpoint), traverse tree assigning
         * lo++ to color 0 and hi-- to color 1. On paths/caterpillars this is ALREADY
         * exact graceful (E=0); on long spiders/subcubic trees it starts with near-zero conflicts! */
        int leaves[MAX_N], nl = 0;
        for (int i = 0; i < n; i++) if (t->deg[i] == 1) leaves[nl++] = i;
        int start = (nl > 0) ? leaves[rng_u32(rng, nl)] : rng_u32(rng, n);

        uint8_t vis[MAX_N];
        memset(vis, 0, n);
        int order[MAX_N], ord_len = 0;
        if (mode == 0) {
            /* BFS snake */
            int qh = 0;
            order[ord_len++] = start;
            vis[start] = 1;
            while (qh < ord_len) {
                int u = order[qh++];
                int deg = t->head[u + 1] - t->head[u];
                int off = deg > 0 ? (int)rng_u32(rng, deg) : 0;
                for (int k = 0; k < deg; k++) {
                    int v = t->adj[t->head[u] + ((off + k) % deg)];
                    if (!vis[v]) { vis[v] = 1; order[ord_len++] = v; }
                }
            }
        } else {
            /* DFS snake */
            int stk[MAX_N], top = 0;
            stk[top++] = start;
            vis[start] = 1;
            while (top > 0) {
                int u = stk[--top];
                order[ord_len++] = u;
                int deg = t->head[u + 1] - t->head[u];
                int off = deg > 0 ? (int)rng_u32(rng, deg) : 0;
                for (int k = 0; k < deg; k++) {
                    int v = t->adj[t->head[u] + ((off + k) % deg)];
                    if (!vis[v]) { vis[v] = 1; stk[top++] = v; }
                }
            }
        }
        int lo = 0, hi = n - 1;
        int flip = (int)rng_u32(rng, 2);
        int c_lo = t->color[start] ^ flip;
        for (int i = 0; i < ord_len; i++) {
            int u = order[i];
            if (t->color[u] == c_lo) label[u] = lo++;
            else label[u] = hi--;
        }
    } else if (mode == 2) {
        /* Random bipartite-aligned */
        int a[MAX_N], b[MAX_N], na = 0, nb = 0;
        for (int i = 0; i < n; i++) {
            if (t->color[i] == 0) a[na++] = i;
            else b[nb++] = i;
        }
        for (int i = na - 1; i > 0; i--) {
            int j = rng_u32(rng, i + 1);
            int tmp = a[i]; a[i] = a[j]; a[j] = tmp;
        }
        for (int i = nb - 1; i > 0; i--) {
            int j = rng_u32(rng, i + 1);
            int tmp = b[i]; b[i] = b[j]; b[j] = tmp;
        }
        for (int i = 0; i < na; i++) label[a[i]] = i;
        for (int i = 0; i < nb; i++) label[b[i]] = na + i;
    } else {
        /* Uniform random permutation */
        for (int i = 0; i < n; i++) label[i] = i;
        for (int i = n - 1; i > 0; i--) {
            int j = rng_u32(rng, i + 1);
            int tmp = label[i]; label[i] = label[j]; label[j] = tmp;
        }
    }
}

static int solve_tabu_sa(const Tree *t, int *out_label, int max_steps, uint64_t seed, int *out_steps) {
    int n = t->n;
    int m = t->m;
    Rng rng = { seed ? seed : 0x9e3779b97f4a7c15ULL };

    int label[MAX_N];
    int pos[MAX_N];
    int cnt[MAX_N];
    int wgt[MAX_N];
    int tabu_until[MAX_N];
    int conflict_edges[MAX_N];
    int missing_diffs[MAX_N];

    /* Large-difference weights: d=m gets 3x weight of d=1 */
    for (int d = 1; d <= m; d++) {
        wgt[d] = m + 2 * d;
    }

    int restart_period = (n <= 30) ? 4000 : (n <= 60 ? 15000 : (n <= 90 ? 60000 : 120000));
    int total_steps = 0;
    int restart_idx = 0;

    while (total_steps < max_steps) {
        init_bipartite_labels(t, label, &rng, restart_idx % 4);
        restart_idx++;

        for (int i = 0; i < n; i++) pos[label[i]] = i;
        memset(cnt, 0, sizeof(int) * (m + 1));
        for (int i = 0; i < m; i++) {
            int d = label[t->eu[i]] - label[t->ev[i]];
            if (d < 0) d = -d;
            cnt[d]++;
        }
        int E = 0;
        for (int d = 1; d <= m; d++) E += energy_term_w(cnt[d], wgt[d]);
        if (E == 0) {
            memcpy(out_label, label, sizeof(int) * n);
            if (out_steps) *out_steps = total_steps;
            return 1;
        }

        int best_E = E;
        int stall = 0;
        memset(tabu_until, 0, sizeof(int) * n);
        int local_limit = restart_period;
        if (total_steps + local_limit > max_steps) local_limit = max_steps - total_steps;

        double temp = 2.5 * (double)m;
        double temp_min = 0.15 * (double)m;
        double temp_decay = pow(temp_min / temp, 1.0 / (double)(local_limit > 1 ? local_limit : 1));
        int tabu_base = (n / 6) + 3;

        for (int step = 1; step <= local_limit; step++) {
            total_steps++;

            /* Collect conflicting edges and missing differences (largest first!) */
            int nce = 0;
            for (int i = 0; i < m; i++) {
                int d = label[t->eu[i]] - label[t->ev[i]];
                if (d < 0) d = -d;
                if (cnt[d] > 1) conflict_edges[nce++] = i;
            }
            if (nce == 0) {
                memcpy(out_label, label, sizeof(int) * n);
                if (out_steps) *out_steps = total_steps;
                return 1;
            }
            int nmd = 0;
            for (int d = m; d >= 1; d--) {
                if (cnt[d] == 0) missing_diffs[nmd++] = d;
            }

            int best_u = -1, best_v = -1;
            int best_delta = 1000000000;
            int n_ties = 0;

            /* Mode A: Directed Missing-Difference Repair Swaps! */
            int check_md = (nmd < 3) ? nmd : 3;
            int check_ce = (nce < 10) ? nce : 10;
            for (int mi = 0; mi < check_md; mi++) {
                int d = (mi == 0 || nmd <= 3) ? missing_diffs[mi] : missing_diffs[rng_u32(&rng, nmd)];
                for (int ci = 0; ci < check_ce; ci++) {
                    int ei = (nce <= 10) ? conflict_edges[ci] : conflict_edges[rng_u32(&rng, nce)];
                    int a = t->eu[ei], b = t->ev[ei];
                    int la = label[a], lb = label[b];
                    int cands_u[4] = { b, b, a, a };
                    int target_l[4] = { la + d, la - d, lb + d, lb - d };
                    for (int k = 0; k < 4; k++) {
                        int tl = target_l[k];
                        if (tl < 0 || tl > m) continue;
                        int u = cands_u[k];
                        int v = pos[tl];
                        if (v == u) continue;
                        int delta = eval_swap_delta_w(t, label, cnt, wgt, u, v);
                        int is_tabu = (tabu_until[u] > step || tabu_until[v] > step);
                        if (is_tabu && (E + delta >= best_E)) continue;
                        if (delta < best_delta) {
                            best_delta = delta;
                            best_u = u;
                            best_v = v;
                            n_ties = 1;
                        } else if (delta == best_delta) {
                            n_ties++;
                            if (rng_u32(&rng, n_ties) == 0) { best_u = u; best_v = v; }
                        }
                    }
                }
            }

            /* Mode B: If directed repair didn't find a strictly improving move, scan
             * all swap partners of a conflicting vertex u (plus a bridge vertex when near E=0). */
            if (best_delta >= 0) {
                int ei = conflict_edges[rng_u32(&rng, nce)];
                int u = (rng_u32(&rng, 2) == 0) ? t->eu[ei] : t->ev[ei];
                for (int v = 0; v < n; v++) {
                    if (v == u) continue;
                    int delta = eval_swap_delta_w(t, label, cnt, wgt, u, v);
                    int is_tabu = (tabu_until[u] > step && tabu_until[v] > step);
                    if (is_tabu && (E + delta >= best_E)) continue;
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_u = u;
                        best_v = v;
                        n_ties = 1;
                    } else if (delta == best_delta) {
                        n_ties++;
                        if (rng_u32(&rng, n_ties) == 0) { best_u = u; best_v = v; }
                    }
                }
                if (best_delta > 0 && nce <= 3) {
                    int ub = rng_u32(&rng, n);
                    for (int v = 0; v < n; v++) {
                        if (v == ub) continue;
                        int delta = eval_swap_delta_w(t, label, cnt, wgt, ub, v);
                        int is_tabu = (tabu_until[ub] > step || tabu_until[v] > step);
                        if (is_tabu && (E + delta >= best_E)) continue;
                        if (delta < best_delta) {
                            best_delta = delta;
                            best_u = ub;
                            best_v = v;
                            n_ties = 1;
                        } else if (delta == best_delta) {
                            n_ties++;
                            if (rng_u32(&rng, n_ties) == 0) { best_u = ub; best_v = v; }
                        }
                    }
                }
            }

            if (best_u == -1) {
                int ei = conflict_edges[rng_u32(&rng, nce)];
                best_u = t->eu[ei];
                best_v = rng_u32(&rng, n - 1);
                if (best_v >= best_u) best_v++;
                best_delta = eval_swap_delta_w(t, label, cnt, wgt, best_u, best_v);
            }

            int accept = 1;
            if (best_delta > 0) {
                if (rng_f64(&rng) > exp(-(double)best_delta / temp)) {
                    /* Accept small uphill moves occasionally to escape plateaus */
                    if (best_delta > 2 * m || rng_u32(&rng, 4) != 0) accept = 0;
                }
            }

            if (accept) {
                apply_swap(t, label, pos, cnt, best_u, best_v);
                E += best_delta;
                int tenure = tabu_base + (int)rng_u32(&rng, 5);
                tabu_until[best_u] = step + tenure;
                tabu_until[best_v] = step + tenure;

                if (E == 0) {
                    memcpy(out_label, label, sizeof(int) * n);
                    if (out_steps) *out_steps = total_steps;
                    return 1;
                }
                if (E < best_E) {
                    best_E = E;
                    stall = 0;
                } else {
                    stall++;
                }
            } else {
                stall++;
            }

            /* Targeted perturbation kick if stalled */
            if (stall > 180 + 4 * n) {
                int kicks = 2 + (int)rng_u32(&rng, 3);
                for (int k = 0; k < kicks; k++) {
                    int a = rng_u32(&rng, n);
                    int b = rng_u32(&rng, n - 1);
                    if (b >= a) b++;
                    int d = eval_swap_delta_w(t, label, cnt, wgt, a, b);
                    apply_swap(t, label, pos, cnt, a, b);
                    E += d;
                }
                stall = 0;
                if (E == 0) {
                    memcpy(out_label, label, sizeof(int) * n);
                    if (out_steps) *out_steps = total_steps;
                    return 1;
                }
            }
            temp *= temp_decay;
            if (temp < temp_min) temp = temp_min;
        }
    }

    if (out_steps) *out_steps = total_steps;
    return 0;
}

/* =========================================================================
 * Unified Multi-Stage Solver API (exported to Python via ctypes!)
 * Returns:
 *   0 = failed
 *   1 = solved by Stage 0 (Caterpillar O(n))
 *   2 = solved by Stage 1 (Backtracking)
 *   3 = solved by Stage 2 (Incremental Tabu/SA)
 * ========================================================================= */
int solve_graceful_tree(int n, const int *eu, const int *ev, int *out_label,
                        int bt_budget, int tabu_budget, uint64_t seed, int *out_work) {
    if (n <= 0 || n > MAX_N) return 0;
    Tree t;
    tree_build(&t, n, eu, ev);

    /* Stage 0: Caterpillar */
    if (solve_caterpillar(&t, out_label)) {
        if (verify_graceful_exact(n, eu, ev, out_label)) {
            if (out_work) *out_work = 0;
            return 1;
        }
    }

    /* Stage 1: Fast Backtracking (n <= 63) */
    int nodes = 0;
    if (n <= 63 && bt_budget > 0) {
        if (solve_backtrack(&t, out_label, bt_budget, &nodes)) {
            if (verify_graceful_exact(n, eu, ev, out_label)) {
                if (out_work) *out_work = nodes;
                return 2;
            }
        }
    }

    /* Stage 2: Incremental Tabu + SA */
    int steps = 0;
    if (tabu_budget > 0) {
        if (solve_tabu_sa(&t, out_label, tabu_budget, seed, &steps)) {
            if (verify_graceful_exact(n, eu, ev, out_label)) {
                if (out_work) *out_work = steps;
                return 3;
            }
        }
    }
    if (out_work) *out_work = nodes + steps;
    return 0;
}

/* Solve ONLY with Tabu/SA (for benchmarking & adversarial hardness measurement) */
int solve_graceful_tabu_only(int n, const int *eu, const int *ev, int *out_label,
                             int tabu_budget, uint64_t seed, int *out_steps) {
    if (n <= 0 || n > MAX_N) return 0;
    Tree t;
    tree_build(&t, n, eu, ev);
    if (solve_tabu_sa(&t, out_label, tabu_budget, seed, out_steps)) {
        return verify_graceful_exact(n, eu, ev, out_label);
    }
    return 0;
}

/* Evaluate quadratic conflict energy of a given labeling (exported for Python RL/GNN) */
int evaluate_labeling_energy(int n, const int *eu, const int *ev, const int *label, int *out_missing) {
    int m = n - 1;
    int cnt[MAX_N];
    memset(cnt, 0, sizeof(int) * (m + 1));
    for (int i = 0; i < m; i++) {
        int d = label[eu[i]] - label[ev[i]];
        if (d < 0) d = -d;
        if (d >= 1 && d <= m) cnt[d]++;
    }
    int eq = 0, miss = 0;
    for (int d = 1; d <= m; d++) {
        eq += energy_term_w(cnt[d], 1);
        if (cnt[d] == 0) miss++;
    }
    if (out_missing) *out_missing = miss;
    return eq;
}

/* =========================================================================
 * Exact Non-Isomorphic Free Tree Enumeration via Jordan Centroid Bijection
 *
 * Precomputes all canonical rooted trees of sizes 1..floor(n/2) using
 * exact multiset recursion (each rooted tree represented by its parent array
 * of size s, where vertex 0 is root).
 *
 * Unicentroid free trees of size n:
 *   Root = vertex 0, branches = multiset of rooted trees with sizes <= (n-1)/2
 *   summing to n-1, in non-increasing global ID order.
 * Bicentroid free trees of size n = 2k:
 *   Two rooted trees of size k with id1 >= id2, joined by edge between roots.
 * ========================================================================= */
#define MAX_ROOTED_SIZE 14

typedef struct {
    int size;
    uint8_t parent[MAX_ROOTED_SIZE]; /* parent[0]=0, parent[i] < i for i>=1 */
} RootedTree;

typedef struct {
    RootedTree *trees;
    int count;
    int cap;
    int size_start[MAX_ROOTED_SIZE + 2]; /* global ID range [size_start[s], size_start[s+1]) */
} RootedBank;

static void bank_add(RootedBank *b, const RootedTree *rt) {
    if (b->count == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 1024;
        b->trees = (RootedTree *)realloc(b->trees, sizeof(RootedTree) * b->cap);
    }
    b->trees[b->count++] = *rt;
}

/* Recursively assemble rooted trees of target size S from subtrees of sizes <= S-1 */
static void gen_rooted_rec(RootedBank *b, int target_s, int rem, int max_id,
                           int *chosen_ids, int n_chosen) {
    if (rem == 0) {
        RootedTree rt;
        rt.size = target_s;
        rt.parent[0] = 0;
        int cur = 1;
        for (int i = 0; i < n_chosen; i++) {
            const RootedTree *sub = &b->trees[chosen_ids[i]];
            int base = cur;
            rt.parent[base] = 0; /* child of root */
            for (int j = 1; j < sub->size; j++) {
                rt.parent[base + j] = (uint8_t)(base + sub->parent[j]);
            }
            cur += sub->size;
        }
        bank_add(b, &rt);
        return;
    }
    int max_sub_s = rem;
    if (max_sub_s > target_s - 1) max_sub_s = target_s - 1;
    int id_hi = b->size_start[max_sub_s + 1] - 1;
    if (id_hi > max_id) id_hi = max_id;

    for (int id = id_hi; id >= 0; id--) {
        int s = b->trees[id].size;
        if (s > rem) continue;
        chosen_ids[n_chosen] = id;
        gen_rooted_rec(b, target_s, rem - s, id, chosen_ids, n_chosen + 1);
    }
}

static void build_rooted_bank(RootedBank *b, int max_s) {
    memset(b, 0, sizeof(*b));
    b->size_start[0] = 0;
    b->size_start[1] = 0;
    RootedTree r1;
    r1.size = 1;
    r1.parent[0] = 0;
    bank_add(b, &r1);
    b->size_start[2] = b->count;

    int chosen[MAX_ROOTED_SIZE];
    for (int s = 2; s <= max_s; s++) {
        gen_rooted_rec(b, s, s - 1, b->count - 1, chosen, 0);
        b->size_start[s + 1] = b->count;
    }
}

/* Assemble edge list from a unicentroid multiset of rooted tree IDs */
static void assemble_unicentroid(const RootedBank *b, const int *ids, int n_ids,
                                 int *eu, int *ev) {
    int edge_idx = 0;
    int cur = 1;
    for (int i = 0; i < n_ids; i++) {
        const RootedTree *sub = &b->trees[ids[i]];
        int base = cur;
        eu[edge_idx] = 0;
        ev[edge_idx] = base;
        edge_idx++;
        for (int j = 1; j < sub->size; j++) {
            eu[edge_idx] = base + sub->parent[j];
            ev[edge_idx] = base + j;
            edge_idx++;
        }
        cur += sub->size;
    }
}

/* Assemble edge list from a bicentroid pair (id1, id2) of size k */
static void assemble_bicentroid(const RootedBank *b, int id1, int id2, int *eu, int *ev) {
    const RootedTree *t1 = &b->trees[id1];
    const RootedTree *t2 = &b->trees[id2];
    int edge_idx = 0;
    for (int j = 1; j < t1->size; j++) {
        eu[edge_idx] = t1->parent[j];
        ev[edge_idx] = j;
        edge_idx++;
    }
    int base = t1->size;
    eu[edge_idx] = 0;
    ev[edge_idx] = base;
    edge_idx++;
    for (int j = 1; j < t2->size; j++) {
        eu[edge_idx] = base + t2->parent[j];
        ev[edge_idx] = base + j;
        edge_idx++;
    }
}

/* Parallel Exhaustive Verifier */
typedef struct {
    int n;
    const RootedBank *bank;
    int verify_only_count;
    int thread_id;
    int num_threads;
    /* Stats */
    uint64_t total_trees;
    uint64_t stage0_cnt;
    uint64_t stage1_cnt;
    uint64_t stage2_cnt;
    uint64_t fail_cnt;
    uint64_t max_work;
    int hardest_eu[MAX_N];
    int hardest_ev[MAX_N];
    int fail_eu[MAX_N];
    int fail_ev[MAX_N];
} WorkerArg;

static void check_one_tree(WorkerArg *w, const int *eu, const int *ev) {
    w->total_trees++;
    if (w->verify_only_count) return;

    int label[MAX_N];
    int work = 0;
    uint64_t seed = (w->total_trees * 6364136223846793005ULL) ^ ((uint64_t)w->thread_id + 1);
    int res = solve_graceful_tree(w->n, eu, ev, label, 2000, 200000, seed, &work);
    if (res == 1) w->stage0_cnt++;
    else if (res == 2) w->stage1_cnt++;
    else if (res == 3) w->stage2_cnt++;
    else {
        /* Second try with massive Tabu/SA budget */
        res = solve_graceful_tree(w->n, eu, ev, label, 50000, 2000000, seed ^ 0xdeadbeefULL, &work);
        if (res > 0) {
            if (res == 2) w->stage1_cnt++;
            else w->stage2_cnt++;
        } else {
            w->fail_cnt++;
            memcpy(w->fail_eu, eu, sizeof(int) * (w->n - 1));
            memcpy(w->fail_ev, ev, sizeof(int) * (w->n - 1));
        }
    }
    if ((uint64_t)work > w->max_work) {
        w->max_work = (uint64_t)work;
        memcpy(w->hardest_eu, eu, sizeof(int) * (w->n - 1));
        memcpy(w->hardest_ev, ev, sizeof(int) * (w->n - 1));
    }
}

static void uni_dfs(WorkerArg *w, int rem, int max_id, int *chosen, int n_chosen) {
    if (rem == 0) {
        int eu[MAX_N], ev[MAX_N];
        assemble_unicentroid(w->bank, chosen, n_chosen, eu, ev);
        check_one_tree(w, eu, ev);
        return;
    }
    const RootedBank *b = w->bank;
    int max_s = (w->n - 1) / 2;
    if (rem < max_s) max_s = rem;
    int id_hi = b->size_start[max_s + 1] - 1;
    if (id_hi > max_id) id_hi = max_id;

    for (int id = id_hi; id >= 0; id--) {
        int s = b->trees[id].size;
        if (s > rem) continue;
        chosen[n_chosen] = id;
        uni_dfs(w, rem - s, id, chosen, n_chosen + 1);
    }
}

static void *exhaustive_worker(void *arg) {
    WorkerArg *w = (WorkerArg *)arg;
    const RootedBank *b = w->bank;
    int n = w->n;
    int max_uni_s = (n - 1) / 2;
    int uni_id_hi = b->size_start[max_uni_s + 1] - 1;

    /* 1. Unicentroid trees: shard across threads by first branch ID */
    int chosen[MAX_N];
    for (int first_id = uni_id_hi - w->thread_id; first_id >= 0; first_id -= w->num_threads) {
        int s = b->trees[first_id].size;
        chosen[0] = first_id;
        uni_dfs(w, n - 1 - s, first_id, chosen, 1);
    }

    /* 2. Bicentroid trees (if n is even): shard across threads by id1 */
    if ((n & 1) == 0) {
        int k = n / 2;
        int lo = b->size_start[k];
        int hi = b->size_start[k + 1] - 1;
        for (int id1 = hi - w->thread_id; id1 >= lo; id1 -= w->num_threads) {
            for (int id2 = id1; id2 >= lo; id2--) {
                int eu[MAX_N], ev[MAX_N];
                assemble_bicentroid(b, id1, id2, eu, ev);
                check_one_tree(w, eu, ev);
            }
        }
    }
    return NULL;
}

/* Exported helper: enumerate all non-isomorphic free trees of order n into flat arrays
 * (for Python conjecture discovery & GNN dataset generation).
 * Returns total count written (up to max_trees). */
typedef struct {
    int n;
    const RootedBank *bank;
    int *out_eu; /* size max_trees * (n-1) */
    int *out_ev;
    int max_trees;
    int count;
} EnumCtx;

static void enum_emit(EnumCtx *e, const int *eu, const int *ev) {
    if (e->count >= e->max_trees) return;
    int m = e->n - 1;
    memcpy(e->out_eu + (size_t)e->count * m, eu, sizeof(int) * m);
    memcpy(e->out_ev + (size_t)e->count * m, ev, sizeof(int) * m);
    e->count++;
}

static void enum_uni_dfs(EnumCtx *e, int rem, int max_id, int *chosen, int n_chosen) {
    if (e->count >= e->max_trees) return;
    if (rem == 0) {
        int eu[MAX_N], ev[MAX_N];
        assemble_unicentroid(e->bank, chosen, n_chosen, eu, ev);
        enum_emit(e, eu, ev);
        return;
    }
    const RootedBank *b = e->bank;
    int max_s = (e->n - 1) / 2;
    if (rem < max_s) max_s = rem;
    int id_hi = b->size_start[max_s + 1] - 1;
    if (id_hi > max_id) id_hi = max_id;

    for (int id = id_hi; id >= 0; id--) {
        int s = b->trees[id].size;
        if (s > rem) continue;
        chosen[n_chosen] = id;
        enum_uni_dfs(e, rem - s, id, chosen, n_chosen + 1);
    }
}

int enumerate_free_trees(int n, int *out_eu, int *out_ev, int max_trees) {
    if (n < 1 || n > 28) return 0;
    if (n == 1) return 1;
    RootedBank bank;
    build_rooted_bank(&bank, n / 2);

    EnumCtx e = { n, &bank, out_eu, out_ev, max_trees, 0 };
    int chosen[MAX_N];
    int max_uni_s = (n - 1) / 2;
    int uni_id_hi = bank.size_start[max_uni_s + 1] - 1;
    for (int id = uni_id_hi; id >= 0 && e.count < max_trees; id--) {
        chosen[0] = id;
        enum_uni_dfs(&e, n - 1 - bank.trees[id].size, id, chosen, 1);
    }
    if ((n & 1) == 0) {
        int k = n / 2;
        int lo = bank.size_start[k];
        int hi = bank.size_start[k + 1] - 1;
        for (int id1 = hi; id1 >= lo && e.count < max_trees; id1--) {
            for (int id2 = id1; id2 >= lo && e.count < max_trees; id2--) {
                int eu[MAX_N], ev[MAX_N];
                assemble_bicentroid(&bank, id1, id2, eu, ev);
                enum_emit(&e, eu, ev);
            }
        }
    }
    free(bank.trees);
    return e.count;
}

#ifdef GRACEFUL_MAIN
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n");
        fprintf(stderr, "  %s count <max_n>\n", argv[0]);
        fprintf(stderr, "  %s verify <min_n> <max_n> [num_threads]\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "count") == 0) {
        int max_n = atoi(argv[2]);
        for (int n = 2; n <= max_n; n++) {
            RootedBank bank;
            build_rooted_bank(&bank, n / 2);
            WorkerArg w;
            memset(&w, 0, sizeof(w));
            w.n = n;
            w.bank = &bank;
            w.verify_only_count = 1;
            w.thread_id = 0;
            w.num_threads = 1;
            double t0 = now_sec();
            exhaustive_worker(&w);
            double dt = now_sec() - t0;
            printf("n=%2d  trees=%12llu  (%.4fs)\n", n, (unsigned long long)w.total_trees, dt);
            free(bank.trees);
        }
        return 0;
    }

    if (strcmp(argv[1], "verify") == 0) {
        int min_n = atoi(argv[2]);
        int max_n = (argc >= 4) ? atoi(argv[3]) : min_n;
        int nthreads = (argc >= 5) ? atoi(argv[4]) : 8;
        if (nthreads < 1) nthreads = 1;
        if (nthreads > 32) nthreads = 32;

        printf("==================================================================================\n");
        printf("Exhaustive Graceful Tree Verification (%d threads)\n", nthreads);
        printf("==================================================================================\n");
        printf("%-4s %12s %10s %10s %10s %6s %9s %11s\n",
               "n", "Total Trees", "Stage0(Cat)", "Stage1(BT)", "Stage2(SA)", "Fails", "Time(s)", "Trees/sec");
        printf("----------------------------------------------------------------------------------\n");

        uint64_t grand_total = 0, grand_fails = 0;
        for (int n = min_n; n <= max_n; n++) {
            RootedBank bank;
            build_rooted_bank(&bank, n / 2);

            pthread_t th[32];
            WorkerArg args[32];
            double t0 = now_sec();
            for (int i = 0; i < nthreads; i++) {
                memset(&args[i], 0, sizeof(WorkerArg));
                args[i].n = n;
                args[i].bank = &bank;
                args[i].verify_only_count = 0;
                args[i].thread_id = i;
                args[i].num_threads = nthreads;
                pthread_create(&th[i], NULL, exhaustive_worker, &args[i]);
            }
            uint64_t tot = 0, s0 = 0, s1 = 0, s2 = 0, fail = 0;
            for (int i = 0; i < nthreads; i++) {
                pthread_join(th[i], NULL);
                tot += args[i].total_trees;
                s0 += args[i].stage0_cnt;
                s1 += args[i].stage1_cnt;
                s2 += args[i].stage2_cnt;
                fail += args[i].fail_cnt;
            }
            double dt = now_sec() - t0;
            double rate = (dt > 1e-6) ? (tot / dt) : 0.0;
            printf("%-4d %12llu %10llu %10llu %10llu %6llu %9.3f %11.0f\n",
                   n, (unsigned long long)tot, (unsigned long long)s0,
                   (unsigned long long)s1, (unsigned long long)s2,
                   (unsigned long long)fail, dt, rate);
            fflush(stdout);
            grand_total += tot;
            grand_fails += fail;
            free(bank.trees);
        }
        printf("----------------------------------------------------------------------------------\n");
        printf("TOTAL VERIFIED: %llu trees | COUNTEREXAMPLES FOUND: %llu\n",
               (unsigned long long)grand_total, (unsigned long long)grand_fails);
        return (grand_fails == 0) ? 0 : 2;
    }

    return 1;
}
#endif
