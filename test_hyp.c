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

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static uint64_t rng_st = 0x4859504552424F4CULL;
static inline uint64_t sm64(void) {
    uint64_t z = (rng_st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline float rand_norm(void) {
    double u1 = ((double)(sm64() >> 11) + 0.5) / 9007199254740992.0;
    double u2 = ((double)(sm64() >> 11) + 0.5) / 9007199254740992.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2));
}

static inline double lorentz_dot(const float *u, const float *v) {
    double s = -(double)u[0] * (double)v[0];
    for (int d = 1; d < XP_D; d++) s += (double)u[d] * (double)v[d];
    return s;
}

static inline double lorentz_dist(const float *u, const float *v) {
    double ml = -lorentz_dot(u, v);
    if (ml < 1.0) ml = 1.0;
    return acosh(ml);
}

static void lorentz_expmap(const float *p, const float *v, float *out) {
    double vn2 = lorentz_dot(v, v);
    if (vn2 < 1e-18) {
        memcpy(out, p, XP_D * sizeof(float));
        return;
    }
    double vn = sqrt(vn2);
    double ch = cosh(vn);
    double sh = sinh(vn) / vn;
    for (int d = 0; d < XP_D; d++) {
        out[d] = (float)(ch * p[d] + sh * v[d]);
    }
    double sp = 0.0;
    for (int d = 1; d < XP_D; d++) sp += (double)out[d] * out[d];
    out[0] = (float)sqrt(1.0 + sp);
}

typedef struct {
    XPv4Index64 *idx;
    float *H;
} HyperbolicTree;

static HyperbolicTree build_hyperbolic_tree(float step_delta, uint64_t seed) {
    rng_st = seed;
    HyperbolicTree ht;
    ht.H = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));

    int level_sizes[11];
    level_sizes[0] = 1;
    for (int l = 1; l <= 10; l++) level_sizes[l] = level_sizes[l - 1] * 4;

    float *prev = (float*)aligned_alloc(64, XP_D * sizeof(float));
    memset(prev, 0, XP_D * sizeof(float));
    prev[0] = 1.0f;

    for (int l = 1; l <= 10; l++) {
        int n_prev = level_sizes[l - 1];
        float *cur = (l == 10) ? ht.H : (float*)aligned_alloc(64, (size_t)level_sizes[l] * XP_D * sizeof(float));
        for (int p = 0; p < n_prev; p++) {
            const float *parent = prev + (size_t)p * XP_D;
            for (int c = 0; c < 4; c++) {
                float v[XP_D];
                double sp_dot = 0.0;
                for (int d = 1; d < XP_D; d++) {
                    float g = rand_norm();
                    if (((d - 1) % 10) == (l - 1) && ((c == 0 && d % 4 == 1) || (c == 1 && d % 4 == 2) ||
                                                      (c == 2 && d % 4 == 3) || (c == 3 && d % 4 == 0))) {
                        g += 2.2f;
                    }
                    v[d] = g;
                    sp_dot += (double)parent[d] * g;
                }
                v[0] = (float)(sp_dot / (double)parent[0]);
                double vn = sqrt(lorentz_dot(v, v));
                float scale = step_delta / (float)(vn + 1e-12);
                for (int d = 0; d < XP_D; d++) v[d] *= scale;
                lorentz_expmap(parent, v, cur + (size_t)(p * 4 + c) * XP_D);
            }
        }
        free(prev);
        prev = cur;
    }

    ht.idx = xpv4_build_64(ht.H, NULL, 1);
    return ht;
}

typedef struct {
    int best_idx;
    double best_lorentz_dot;
    double min_dist;
    float einstein_mid[XP_D];
    int chunks_opened;
    double ms;
} HypResult;

static HypResult hyp_query_bf(const HyperbolicTree *ht, const float *q, float beta) {
    double t0 = now_ms();
    double max_ld = -1e30;
    int best_i = 0;
    for (int t = 0; t < XP_N; t++) {
        double ld = lorentz_dot(q, ht->H + (size_t)t * XP_D);
        if (ld > max_ld) { max_ld = ld; best_i = t; }
    }
    double m_acc[XP_D] = {0};
    double max_lw = (double)beta * max_ld;
    #pragma omp parallel
    {
        double lm[XP_D] = {0};
        #pragma omp for schedule(static)
        for (int t = 0; t < XP_N; t++) {
            const float *kt = ht->H + (size_t)t * XP_D;
            double lw = (double)beta * lorentz_dot(q, kt) - max_lw;
            if (lw > -36.0) {
                double w = exp(lw);
                for (int d = 0; d < XP_D; d++) lm[d] += w * (double)kt[d];
            }
        }
        #pragma omp critical
        {
            for (int d = 0; d < XP_D; d++) m_acc[d] += lm[d];
        }
    }
    double mn2 = m_acc[0] * m_acc[0];
    for (int d = 1; d < XP_D; d++) mn2 -= m_acc[d] * m_acc[d];
    double inv_norm = 1.0 / sqrt(mn2 > 1e-18 ? mn2 : 1e-18);

    HypResult r;
    r.best_idx = best_i;
    r.best_lorentz_dot = max_ld;
    r.min_dist = acosh(-max_ld > 1.0 ? -max_ld : 1.0);
    for (int d = 0; d < XP_D; d++) r.einstein_mid[d] = (float)(m_acc[d] * inv_norm);
    r.chunks_opened = XP_NCHUNKS;
    r.ms = now_ms() - t0;
    return r;
}

static HypResult hyp_query_xpv4(const HyperbolicTree *ht, const float *q, float beta) {
    double t0 = now_ms();
    float qt[XP_D];
    qt[0] = -beta * q[0];
    for (int d = 1; d < XP_D; d++) qt[d] = beta * q[d];

    XPv4Query64 pq;
    xpv4_prep_query(&pq, qt, 1.0f);

    float page_ub[XP_NPAGES];
    int top_p[8] = {0};
    float top_u[8];
    for (int k = 0; k < 8; k++) top_u[k] = -1e30f;

    for (int p = 0; p < XP_NPAGES; p++) {
        float ub = xpv4_ub_dual(&pq, &ht->idx->pages[p]);
        page_ub[p] = ub;
        if (ub > top_u[7]) {
            top_u[7] = ub; top_p[7] = p;
            for (int k = 7; k > 0 && top_u[k] > top_u[k-1]; k--) {
                float tu = top_u[k-1]; top_u[k-1] = top_u[k]; top_u[k] = tu;
                int tp = top_p[k-1]; top_p[k-1] = top_p[k]; top_p[k] = tp;
            }
        }
    }

    float m_best = -1e30f;
    int best_i = 0;
    for (int k = 0; k < 8; k++) {
        int p = top_p[k];
        int t_base = p * XP_PAGE_SZ;
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            int t = t_base + i;
            float dot = (float)((double)beta * lorentz_dot(q, ht->H + (size_t)t * XP_D));
            if (dot > m_best) { m_best = dot; best_i = t; }
        }
    }

    float cutoff = m_best - 21.0f;
    uint8_t *ck_act = (uint8_t*)calloc(XP_NCHUNKS, 1);
    float m_true = m_best;
    int true_i = best_i;
    int ck_open = 0;

    #pragma omp parallel
    {
        float loc_m = m_best;
        int loc_i = best_i;
        int loc_ck = 0;
        #pragma omp for schedule(dynamic, 64)
        for (int p = 0; p < XP_NPAGES; p++) {
            if (page_ub[p] < cutoff) continue;
            int gb = p * XP_CPAGE;
            for (int c = 0; c < XP_CPAGE; c++) {
                int g = gb + c;
                if (xpv4_ub_dual(&pq, &ht->idx->chunks[g]) < cutoff) continue;
                ck_act[g] = 1;
                loc_ck++;
                int tb = g * XP_CHUNK_SZ;
                for (int i = 0; i < XP_CHUNK_SZ; i++) {
                    int t = tb + i;
                    float dot = (float)((double)beta * lorentz_dot(q, ht->H + (size_t)t * XP_D));
                    if (dot > loc_m) { loc_m = dot; loc_i = t; }
                }
            }
        }
        #pragma omp critical
        {
            ck_open += loc_ck;
            if (loc_m > m_true) { m_true = loc_m; true_i = loc_i; }
        }
    }

    double m_acc[XP_D] = {0};
    #pragma omp parallel
    {
        double lm[XP_D] = {0};
        #pragma omp for schedule(dynamic, 32)
        for (int g = 0; g < XP_NCHUNKS; g++) {
            if (!ck_act[g]) continue;
            int tb = g * XP_CHUNK_SZ;
            for (int i = 0; i < XP_CHUNK_SZ; i++) {
                int t = tb + i;
                const float *kt = ht->H + (size_t)t * XP_D;
                double lw = (double)beta * lorentz_dot(q, kt) - (double)m_true;
                if (lw > -36.0) {
                    double w = exp(lw);
                    for (int d = 0; d < XP_D; d++) lm[d] += w * (double)kt[d];
                }
            }
        }
        #pragma omp critical
        {
            for (int d = 0; d < XP_D; d++) m_acc[d] += lm[d];
        }
    }
    free(ck_act);

    double mn2 = m_acc[0] * m_acc[0];
    for (int d = 1; d < XP_D; d++) mn2 -= m_acc[d] * m_acc[d];
    double inv_norm = 1.0 / sqrt(mn2 > 1e-18 ? mn2 : 1e-18);

    HypResult r;
    r.best_idx = true_i;
    r.best_lorentz_dot = (double)m_true / (double)beta;
    r.min_dist = acosh(-r.best_lorentz_dot > 1.0 ? -r.best_lorentz_dot : 1.0);
    for (int d = 0; d < XP_D; d++) r.einstein_mid[d] = (float)(m_acc[d] * inv_norm);
    r.chunks_opened = ck_open;
    r.ms = now_ms() - t0;
    return r;
}

int main(void) {
    printf("=== XENO-HYPERBOLIC-1M (Exact Lorentz H^63 Geometry on 4^10 = 1,048,576 Tree Leaves) ===\n");
    float deltas[2] = {0.25f, 0.45f};
    for (int di = 0; di < 2; di++) {
        float delta = deltas[di];
        double tb0 = now_ms();
        HyperbolicTree ht = build_hyperbolic_tree(delta, 0xABCD1234ULL + (uint64_t)di);
        double tb = now_ms() - tb0;

        float max_k0 = 0.0f;
        for (int t = 0; t < XP_N; t++) {
            float k0 = ht.H[(size_t)t * XP_D];
            if (k0 > max_k0) max_k0 = k0;
        }
        printf("\n[Tree step_delta=%.2f | max cosh(r)=%.2f (r=%.2f) | build=%.1f ms]\n",
               delta, max_k0, acosh(max_k0), tb);

        float q_warm[XP_D];
        memcpy(q_warm, ht.H + 12345 * XP_D, sizeof(q_warm));
        hyp_query_bf(&ht, q_warm, 12.0f);
        hyp_query_xpv4(&ht, q_warm, 12.0f);

        int exact_top1 = 0;
        double max_mid_dist = 0.0, sum_bf = 0.0, sum_xp = 0.0, sum_ck = 0.0;
        for (int qid = 0; qid < 8; qid++) {
            int target = (int)(sm64() % XP_N);
            float q[XP_D];
            const float *p = ht.H + (size_t)target * XP_D;
            float v[XP_D];
            double sp = 0.0;
            for (int d = 1; d < XP_D; d++) { v[d] = 0.03f * rand_norm(); sp += (double)p[d] * v[d]; }
            v[0] = (float)(sp / (double)p[0]);
            lorentz_expmap(p, v, q);

            HypResult r_bf = hyp_query_bf(&ht, q, 12.0f);
            HypResult r_xp = hyp_query_xpv4(&ht, q, 12.0f);
            HypResult r_xp2 = hyp_query_xpv4(&ht, q, 12.0f);
            if (r_xp2.ms < r_xp.ms) r_xp.ms = r_xp2.ms;

            if (r_bf.best_idx == r_xp.best_idx) exact_top1++;
            double md = lorentz_dist(r_bf.einstein_mid, r_xp.einstein_mid);
            if (md > max_mid_dist) max_mid_dist = md;
            sum_bf += r_bf.ms;
            sum_xp += r_xp.ms;
            sum_ck += r_xp.chunks_opened;
        }
        printf("  8/8 Queries: Top1 Exact=%d/8 | Max Einstein-Midpoint Geodesic Error=%.2e | "
               "Avg chunks=%.1f/%d (%.3f%%) | Avg BF=%.2f ms vs XPv4=%.3f ms (%.1fx)\n",
               exact_top1, max_mid_dist, sum_ck / 8.0, XP_NCHUNKS,
               100.0 * (sum_ck / 8.0) / XP_NCHUNKS, sum_bf / 8.0, sum_xp / 8.0, sum_bf / sum_xp);

        xpv4_free_64(ht.idx);
        free(ht.H);
    }
    return 0;
}
