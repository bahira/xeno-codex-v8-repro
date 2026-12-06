#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>
#include "xpv4_core.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline float rand_sym(float scale) {
    double u = (double)(splitmix64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)((2.0 * u - 1.0) * scale);
}

#define N_IN 20
#define N_IN_EDGES 44
#define MAX_K 20
#define N_TIER3 64

typedef struct {
    int K;
    float h_in[N_IN];
    int edge_u[N_IN_EDGES], edge_v[N_IN_EDGES];
    float J_in[N_IN_EDGES];
    float h_out[MAX_K];
    float J_out[MAX_K][MAX_K];
    float J_bi[N_IN][MAX_K];
} SpinGlass;

static void generate_spinglass_expander(SpinGlass *sg, int K, int bi_deg, int out_deg, uint64_t seed) {
    rng_state = seed;
    memset(sg, 0, sizeof(*sg));
    sg->K = K;
    for (int i = 0; i < N_IN; i++) sg->h_in[i] = rand_sym(1.0f);

    int used_in[N_IN][N_IN] = {0};
    int e = 0;
    while (e < N_IN_EDGES) {
        int u = (int)(splitmix64() % N_IN);
        int v = (int)(splitmix64() % N_IN);
        if (u == v) continue;
        if (u > v) { int t = u; u = v; v = t; }
        if (used_in[u][v]) continue;
        used_in[u][v] = 1;
        sg->edge_u[e] = u;
        sg->edge_v[e] = v;
        sg->J_in[e] = rand_sym(0.85f);
        e++;
    }
    for (int a = 0; a < K; a++) sg->h_out[a] = rand_sym(1.2f);

    int target_out = (K * out_deg) / 2;
    int max_out = (K * (K - 1)) / 2;
    if (target_out > max_out) target_out = max_out;
    int eo = 0;
    while (eo < target_out) {
        int a = (int)(splitmix64() % K);
        int b = (int)(splitmix64() % K);
        if (a == b) continue;
        if (sg->J_out[a][b] != 0.0f) continue;
        float val = rand_sym(0.85f);
        if (fabsf(val) < 0.05f) val = (val >= 0 ? 0.3f : -0.3f);
        sg->J_out[a][b] = val;
        sg->J_out[b][a] = val;
        eo++;
    }

    for (int a = 0; a < K; a++) {
        int cnt = 0;
        while (cnt < bi_deg) {
            int i = (int)(splitmix64() % N_IN);
            if (sg->J_bi[i][a] != 0.0f) continue;
            float val = rand_sym(0.75f);
            if (fabsf(val) < 0.05f) val = (val >= 0 ? 0.25f : -0.25f);
            sg->J_bi[i][a] = val;
            cnt++;
        }
    }
}

static XPv4Index64* build_qubo_xpv4(const SpinGlass *sg, XPv4Meta64 *tier3_out) {
    float *K = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < XP_N; t++) {
        float *kt = K + (size_t)t * XP_D;
        int8_t s[N_IN];
        for (int i = 0; i < N_IN; i++) {
            s[i] = ((t >> i) & 1) ? 1 : -1;
            kt[i] = (float)s[i];
        }
        for (int e = 0; e < N_IN_EDGES; e++) {
            kt[N_IN + e] = (float)(s[sg->edge_u[e]] * s[sg->edge_v[e]]);
        }
    }
    XPv4Index64 *idx = xpv4_build_64(K, NULL, 0);
    if (tier3_out) {
        int cluster_sz = XP_N / N_TIER3;
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < N_TIER3; c++) {
            xp_build_meta(&tier3_out[c], K, c * cluster_sz, cluster_sz);
        }
    }
    free(K);
    return idx;
}

static double exact_energy_double(const SpinGlass *sg, uint32_t out_mask, uint32_t in_mask) {
    int s_in[N_IN], s_out[MAX_K];
    for (int i = 0; i < N_IN; i++) s_in[i] = ((in_mask >> i) & 1U) ? 1 : -1;
    for (int a = 0; a < sg->K; a++) s_out[a] = ((out_mask >> a) & 1U) ? 1 : -1;
    double E = 0.0;
    for (int i = 0; i < N_IN; i++) E -= (double)sg->h_in[i] * s_in[i];
    for (int e = 0; e < N_IN_EDGES; e++) E -= (double)sg->J_in[e] * s_in[sg->edge_u[e]] * s_in[sg->edge_v[e]];
    for (int a = 0; a < sg->K; a++) {
        E -= (double)sg->h_out[a] * s_out[a];
        for (int b = a + 1; b < sg->K; b++) E -= (double)sg->J_out[a][b] * s_out[a] * s_out[b];
        for (int i = 0; i < N_IN; i++) E -= (double)sg->J_bi[i][a] * s_in[i] * s_out[a];
    }
    return E;
}

static void solve_bruteforce_24Q(const SpinGlass *sg, double *best_E, uint64_t *best_state) {
    double global_best = 1e30;
    uint64_t global_st = 0;
    uint32_t n_out = 1U << sg->K;
    #pragma omp parallel
    {
        double loc_best = 1e30;
        uint64_t loc_st = 0;
        #pragma omp for schedule(dynamic, 1)
        for (uint32_t om = 0; om < n_out; om++) {
            int s_out[MAX_K];
            for (int a = 0; a < sg->K; a++) s_out[a] = ((om >> a) & 1U) ? 1 : -1;
            double e_out = 0.0;
            for (int a = 0; a < sg->K; a++) {
                e_out -= (double)sg->h_out[a] * s_out[a];
                for (int b = a + 1; b < sg->K; b++) e_out -= (double)sg->J_out[a][b] * s_out[a] * s_out[b];
            }
            double h_eff[N_IN];
            for (int i = 0; i < N_IN; i++) {
                double he = sg->h_in[i];
                for (int a = 0; a < sg->K; a++) he += (double)sg->J_bi[i][a] * s_out[a];
                h_eff[i] = he;
            }
            for (uint32_t im = 0; im < (uint32_t)XP_N; im++) {
                int s_in[N_IN];
                for (int i = 0; i < N_IN; i++) s_in[i] = ((im >> i) & 1U) ? 1 : -1;
                double dot = 0.0;
                for (int i = 0; i < N_IN; i++) dot += h_eff[i] * s_in[i];
                for (int e = 0; e < N_IN_EDGES; e++) dot += (double)sg->J_in[e] * s_in[sg->edge_u[e]] * s_in[sg->edge_v[e]];
                double E = e_out - dot;
                if (E < loc_best) {
                    loc_best = E;
                    loc_st = ((uint64_t)om << N_IN) | (uint64_t)im;
                }
            }
        }
        #pragma omp critical
        {
            if (loc_best < global_best) {
                global_best = loc_best;
                global_st = loc_st;
            }
        }
    }
    *best_E = global_best;
    *best_state = global_st;
}

typedef struct {
    double   best_E;
    uint64_t best_state;
    omp_lock_t lock;
} GlobalBest;

typedef struct {
    uint64_t nodes_visited;
    uint64_t nodes_pruned;
    uint64_t batches_run;
    uint64_t pages_opened;
    uint64_t chunks_opened;
} QuboStats;

static inline void sync_best(GlobalBest *gb, double *loc_best, uint64_t *loc_state) {
    if (*loc_best < gb->best_E) {
        omp_set_lock(&gb->lock);
        if (*loc_best < gb->best_E) {
            gb->best_E = *loc_best;
            gb->best_state = *loc_state;
        } else {
            *loc_best = gb->best_E;
            *loc_state = gb->best_state;
        }
        omp_unset_lock(&gb->lock);
    } else if (gb->best_E < *loc_best) {
        *loc_best = gb->best_E;
        *loc_state = gb->best_state;
    }
}

typedef struct {
    int order[MAX_K];
    float rem_out_abs[MAX_K + 1];
    float rem_bi_sum[MAX_K + 1];
    float inner_J_abs_sum;
} BnBPrecomp;

static void build_bnb_precomp(const SpinGlass *sg, BnBPrecomp *bp) {
    int K = sg->K;
    float score[MAX_K];
    for (int a = 0; a < K; a++) {
        bp->order[a] = a;
        float sc = fabsf(sg->h_out[a]);
        for (int b = 0; b < K; b++) if (b != a) sc += 1.5f * fabsf(sg->J_out[a][b]);
        for (int i = 0; i < N_IN; i++) sc += 2.0f * fabsf(sg->J_bi[i][a]);
        score[a] = sc;
    }
    for (int i = 0; i < K; i++) {
        for (int j = i + 1; j < K; j++) {
            if (score[bp->order[j]] > score[bp->order[i]]) {
                int t = bp->order[i]; bp->order[i] = bp->order[j]; bp->order[j] = t;
                float ts = score[i]; score[i] = score[j]; score[j] = ts;
            }
        }
    }
    for (int r = 0; r <= K; r++) {
        float oo = 0.0f;
        for (int p1 = r; p1 < K; p1++) {
            int a = bp->order[p1];
            for (int p2 = p1 + 1; p2 < K; p2++) {
                oo += fabsf(sg->J_out[a][bp->order[p2]]);
            }
        }
        bp->rem_out_abs[r] = oo;
        float bsum = 0.0f;
        for (int i = 0; i < N_IN; i++) {
            for (int p1 = r; p1 < K; p1++) bsum += fabsf(sg->J_bi[i][bp->order[p1]]);
        }
        bp->rem_bi_sum[r] = bsum;
    }
    float ji = 0.0f;
    for (int e = 0; e < N_IN_EDGES; e++) ji += fabsf(sg->J_in[e]);
    bp->inner_J_abs_sum = ji;
}

static inline double subtree_tier3_lb(const SpinGlass *sg, const XPv4Meta64 *tier3,
                                      const BnBPrecomp *bp, int r,
                                      double e_fixed, const float *g_out, const float *h_eff) {
    double lb_out = e_fixed - (double)bp->rem_out_abs[r];
    for (int p1 = r; p1 < sg->K; p1++) {
        lb_out -= fabs((double)g_out[bp->order[p1]]);
    }
    double ub_l1 = (double)bp->inner_J_abs_sum + (double)bp->rem_bi_sum[r];
    for (int i = 0; i < N_IN; i++) ub_l1 += fabs((double)h_eff[i]);
    double lb_fast = lb_out - ub_l1;
    float Q[XP_D];
    for (int i = 0; i < N_IN; i++) Q[i] = h_eff[i];
    for (int e = 0; e < N_IN_EDGES; e++) Q[N_IN + e] = sg->J_in[e];
    XPv4Query64 pq;
    xpv4_prep_query(&pq, Q, 1.0f);
    float max_ub = -1e30f;
    for (int c = 0; c < N_TIER3; c++) {
        float ub = xpv4_ub_dual(&pq, &tier3[c]);
        if (ub > max_ub) max_ub = ub;
    }
    double lb_t3 = lb_out - ((double)max_ub + (double)bp->rem_bi_sum[r] + 1e-3);
    return lb_t3 > lb_fast ? lb_t3 : lb_fast;
}

static void eval_leaf_batch_sync(const SpinGlass *sg, const XPv4Index64 *idx, const XPv4Meta64 *tier3,
                                 const uint32_t *out_masks, int B,
                                 GlobalBest *gb, double *loc_best, uint64_t *loc_state,
                                 QuboStats *st) {
    float E_out[16];
    XPv4Query64 pq[16];
    float Q_raw[16][XP_D];

    sync_best(gb, loc_best, loc_state);
    double cur_best = *loc_best;

    for (int b = 0; b < B; b++) {
        uint32_t om = out_masks[b];
        int s_out[MAX_K];
        for (int a = 0; a < sg->K; a++) s_out[a] = ((om >> a) & 1U) ? 1 : -1;
        double eo = 0.0;
        for (int a = 0; a < sg->K; a++) {
            eo -= (double)sg->h_out[a] * s_out[a];
            for (int b2 = a + 1; b2 < sg->K; b2++) eo -= (double)sg->J_out[a][b2] * s_out[a] * s_out[b2];
        }
        E_out[b] = (float)eo;
        for (int i = 0; i < N_IN; i++) {
            double he = sg->h_in[i];
            for (int a = 0; a < sg->K; a++) he += (double)sg->J_bi[i][a] * s_out[a];
            Q_raw[b][i] = (float)he;
        }
        for (int e = 0; e < N_IN_EDGES; e++) Q_raw[b][N_IN + e] = sg->J_in[e];
        xpv4_prep_query(&pq[b], Q_raw[b], 1.0f);
    }

    uint16_t t3_mask[N_TIER3];
    int any_t3 = 0;
    for (int c3 = 0; c3 < N_TIER3; c3++) {
        uint16_t m = 0;
        for (int b = 0; b < B; b++) {
            if (xpv4_ub_dual(&pq[b], &tier3[c3]) > E_out[b] - (float)cur_best + 1e-4f) {
                m |= (uint16_t)(1U << b);
            }
        }
        t3_mask[c3] = m;
        if (m) any_t3 = 1;
    }
    st->batches_run++;
    if (!any_t3) return;

    int pages_per_t3 = XP_NPAGES / N_TIER3;
    for (int c3 = 0; c3 < N_TIER3; c3++) {
        uint16_t m3 = t3_mask[c3];
        if (!m3) continue;
        int p_start = c3 * pages_per_t3;
        for (int p = p_start; p < p_start + pages_per_t3; p++) {
            uint16_t pmask = 0;
            const XPv4Meta64 *mp = &idx->pages[p];
            for (int b = 0; b < B; b++) {
                if (!(m3 & (1U << b))) continue;
                if (xpv4_ub_dual(&pq[b], mp) > E_out[b] - (float)cur_best + 1e-4f) {
                    pmask |= (uint16_t)(1U << b);
                }
            }
            if (!pmask) continue;
            st->pages_opened++;

            int g_base = p * XP_CPAGE;
            for (int c = 0; c < XP_CPAGE; c++) {
                int g = g_base + c;
                const XPv4Meta64 *mc = &idx->chunks[g];
                uint16_t cmask = 0;
                for (int b = 0; b < B; b++) {
                    if (!(pmask & (1U << b))) continue;
                    if (xpv4_ub_dual(&pq[b], mc) > E_out[b] - (float)cur_best + 1e-4f) {
                        cmask |= (uint16_t)(1U << b);
                    }
                }
                if (!cmask) continue;
                st->chunks_opened++;

                float sk = mc->s_vec;
                int t_base = g * XP_CHUNK_SZ;
                for (int b = 0; b < B; b++) {
                    if (!(cmask & (1U << b))) continue;
                    float req = E_out[b] - (float)cur_best + 1e-4f;
                    for (int i = 0; i < XP_CHUNK_SZ; i++) {
                        int t = t_base + i;
                        int32_t dot_i = avx2_dot_i16_i8_64(pq[b].q_i16, idx->K_i8 + (size_t)t * XP_D);
                        float dot_est = (float)dot_i * pq[b].q_s * sk;
                        if (dot_est + pq[b].eps_q1 * sk * 127.0f > req) {
                            double E_exact = exact_energy_double(sg, out_masks[b], (uint32_t)t);
                            if (E_exact < cur_best) {
                                cur_best = E_exact;
                                *loc_best = E_exact;
                                *loc_state = ((uint64_t)out_masks[b] << N_IN) | (uint64_t)t;
                            }
                        }
                    }
                }
            }
        }
    }
    sync_best(gb, loc_best, loc_state);
}

static void bnb_dfs(const SpinGlass *sg, const XPv4Index64 *idx, const XPv4Meta64 *tier3,
                    const BnBPrecomp *bp, int r, uint32_t out_mask, double e_fixed,
                    const float *g_out, const float *h_eff,
                    GlobalBest *gb, double *loc_best, uint64_t *loc_state, QuboStats *st) {
    st->nodes_visited++;
    if ((st->nodes_visited & 63ULL) == 0ULL) sync_best(gb, loc_best, loc_state);

    int rem = sg->K - r;
    double lb_out = e_fixed - (double)bp->rem_out_abs[r];
    for (int p1 = r; p1 < sg->K; p1++) lb_out -= fabs((double)g_out[bp->order[p1]]);
    double ub_l1 = (double)bp->inner_J_abs_sum + (double)bp->rem_bi_sum[r];
    for (int i = 0; i < N_IN; i++) ub_l1 += fabs((double)h_eff[i]);
    if (lb_out - ub_l1 >= *loc_best - 1e-5) {
        st->nodes_pruned++;
        return;
    }

    if (rem > 4) {
        double lb_t3 = subtree_tier3_lb(sg, tier3, bp, r, e_fixed, g_out, h_eff);
        if (lb_t3 >= *loc_best - 1e-5) {
            st->nodes_pruned++;
            return;
        }
    }

    if (rem <= 4) {
        int B = 1 << rem;
        uint32_t leaf_masks[16];
        for (int b = 0; b < B; b++) {
            uint32_t m = out_mask;
            for (int bit = 0; bit < rem; bit++) {
                if ((b >> bit) & 1) m |= (1U << bp->order[r + bit]);
            }
            leaf_masks[b] = m;
        }
        eval_leaf_batch_sync(sg, idx, tier3, leaf_masks, B, gb, loc_best, loc_state, st);
        return;
    }

    int var = bp->order[r];
    int first_spin = (g_out[var] >= 0.0f) ? 1 : -1;
    int spins[2] = { first_spin, -first_spin };

    for (int k = 0; k < 2; k++) {
        int sv = spins[k];
        uint32_t next_mask = out_mask | (sv == 1 ? (1U << var) : 0U);
        double next_e = e_fixed - (double)g_out[var] * sv;
        float next_g[MAX_K];
        memcpy(next_g, g_out, sizeof(float) * sg->K);
        for (int p1 = r + 1; p1 < sg->K; p1++) {
            int b = bp->order[p1];
            next_g[b] += sg->J_out[var][b] * (float)sv;
        }
        float next_h[N_IN];
        for (int i = 0; i < N_IN; i++) next_h[i] = h_eff[i] + sg->J_bi[i][var] * (float)sv;
        bnb_dfs(sg, idx, tier3, bp, r + 1, next_mask, next_e, next_g, next_h, gb, loc_best, loc_state, st);
    }
}

static void warmstart_qubo(const SpinGlass *sg, GlobalBest *gb) {
    int s_in[N_IN], s_out[MAX_K];
    for (int trial = 0; trial < 64; trial++) {
        for (int i = 0; i < N_IN; i++) s_in[i] = ((splitmix64() & 1) ? 1 : -1);
        for (int a = 0; a < sg->K; a++) s_out[a] = ((splitmix64() & 1) ? 1 : -1);
        for (int pass = 0; pass < 10; pass++) {
            int changed = 0;
            for (int a = 0; a < sg->K; a++) {
                double fld = sg->h_out[a];
                for (int b = 0; b < sg->K; b++) if (b != a) fld += sg->J_out[a][b] * s_out[b];
                for (int i = 0; i < N_IN; i++) fld += sg->J_bi[i][a] * s_in[i];
                int ns = (fld >= 0.0) ? 1 : -1;
                if (ns != s_out[a]) { s_out[a] = ns; changed = 1; }
            }
            for (int i = 0; i < N_IN; i++) {
                double fld = sg->h_in[i];
                for (int a = 0; a < sg->K; a++) fld += sg->J_bi[i][a] * s_out[a];
                for (int e = 0; e < N_IN_EDGES; e++) {
                    if (sg->edge_u[e] == i) fld += sg->J_in[e] * s_in[sg->edge_v[e]];
                    else if (sg->edge_v[e] == i) fld += sg->J_in[e] * s_in[sg->edge_u[e]];
                }
                int ns = (fld >= 0.0) ? 1 : -1;
                if (ns != s_in[i]) { s_in[i] = ns; changed = 1; }
            }
            if (!changed) break;
        }
        uint32_t om = 0, im = 0;
        for (int a = 0; a < sg->K; a++) if (s_out[a] == 1) om |= (1U << a);
        for (int i = 0; i < N_IN; i++) if (s_in[i] == 1) im |= (1U << i);
        double E = exact_energy_double(sg, om, im);
        if (E < gb->best_E) {
            gb->best_E = E;
            gb->best_state = ((uint64_t)om << N_IN) | (uint64_t)im;
        }
    }
}

static void solve_qubo_tree(const SpinGlass *sg, const XPv4Index64 *idx, const XPv4Meta64 *tier3,
                            double *out_E, uint64_t *out_state, QuboStats *total_st, double *elapsed_ms) {
    BnBPrecomp bp;
    build_bnb_precomp(sg, &bp);
    GlobalBest gb;
    gb.best_E = 1e30;
    gb.best_state = 0;
    omp_init_lock(&gb.lock);

    double t0 = now_ms();
    warmstart_qubo(sg, &gb);

    int split_d = (sg->K >= 6) ? 6 : 0;
    int n_tasks = 1 << split_d;
    memset(total_st, 0, sizeof(*total_st));

    #pragma omp parallel
    {
        QuboStats lst;
        memset(&lst, 0, sizeof(lst));
        double loc_best = gb.best_E;
        uint64_t loc_state = gb.best_state;

        #pragma omp for schedule(dynamic, 1)
        for (int t = 0; t < n_tasks; t++) {
            uint32_t om = 0;
            double ef = 0.0;
            float g_out[MAX_K];
            float h_eff[N_IN];
            memcpy(g_out, sg->h_out, sizeof(float) * sg->K);
            memcpy(h_eff, sg->h_in, sizeof(float) * N_IN);

            for (int r = 0; r < split_d; r++) {
                int var = bp.order[r];
                int sv = ((t >> r) & 1) ? 1 : -1;
                if (sv == 1) om |= (1U << var);
                ef -= (double)g_out[var] * sv;
                for (int p1 = r + 1; p1 < sg->K; p1++) {
                    int b = bp.order[p1];
                    g_out[b] += sg->J_out[var][b] * (float)sv;
                }
                for (int i = 0; i < N_IN; i++) h_eff[i] += sg->J_bi[i][var] * (float)sv;
            }
            bnb_dfs(sg, idx, tier3, &bp, split_d, om, ef, g_out, h_eff, &gb, &loc_best, &loc_state, &lst);
        }

        #pragma omp critical
        {
            total_st->nodes_visited += lst.nodes_visited;
            total_st->nodes_pruned  += lst.nodes_pruned;
            total_st->batches_run   += lst.batches_run;
            total_st->pages_opened  += lst.pages_opened;
            total_st->chunks_opened += lst.chunks_opened;
        }
    }
    *elapsed_ms = now_ms() - t0;
    *out_E = gb.best_E;
    *out_state = gb.best_state;
    omp_destroy_lock(&gb.lock);
}

int main(void) {
    printf("=== XENO-QUBO-40Q (Expander Spin Glass, 24Q -> 40Q = 1.10 Trillion States) ===\n");
    XPv4Meta64 *tier3 = (XPv4Meta64*)aligned_alloc(64, N_TIER3 * sizeof(XPv4Meta64));
    int Ks[] = {4, 12, 16, 20};
    for (int idx_k = 0; idx_k < 4; idx_k++) {
        int K = Ks[idx_k];
        int M = N_IN + K;
        SpinGlass sg;
        generate_spinglass_expander(&sg, K, 2, 4, 0xCAFEBABE00ULL + (uint64_t)M);

        double tb0 = now_ms();
        XPv4Index64 *idx = build_qubo_xpv4(&sg, tier3);
        double tb = now_ms() - tb0;

        double tree_E = 0.0, ms = 0.0;
        uint64_t tree_st = 0;
        QuboStats qs;
        solve_qubo_tree(&sg, idx, tier3, &tree_E, &tree_st, &qs, &ms);

        double total_states = pow(2.0, (double)M);
        uint64_t max_batches = (K <= 4) ? 1ULL : (1ULL << (K - 4));
        printf("[%dQ | %.3e states] build=%.1f ms | solve=%.3f ms | E_min=%.6f (0x%llx)\n",
               M, total_states, tb, ms, tree_E, (unsigned long long)tree_st);
        printf("   nodes=%llu pruned=%llu | batches=%llu/%llu (%.4f%%) | pages_open=%llu | chunks_open=%llu\n",
               (unsigned long long)qs.nodes_visited, (unsigned long long)qs.nodes_pruned,
               (unsigned long long)qs.batches_run, (unsigned long long)max_batches,
               100.0 * (double)qs.batches_run / (double)max_batches,
               (unsigned long long)qs.pages_opened, (unsigned long long)qs.chunks_opened);

        if (K == 4) {
            double bf_E = 0.0;
            uint64_t bf_st = 0;
            double tbf0 = now_ms();
            solve_bruteforce_24Q(&sg, &bf_E, &bf_st);
            double tbf = now_ms() - tbf0;
            printf("   [24Q BruteForce Verify] bf=%.3f ms | bf_E=%.6f (0x%llx) | %s\n",
                   tbf, bf_E, (unsigned long long)bf_st,
                   (fabs(bf_E - tree_E) < 1e-6 && bf_st == tree_st) ? "EXACT_MATCH" : "MISMATCH");
        }
        xpv4_free_64(idx);
    }
    free(tier3);
    return 0;
}
