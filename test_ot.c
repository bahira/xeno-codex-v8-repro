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

static uint64_t rng_st = 0x0710552026ULL;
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

#define OT_D 63
#define OT_B 8

static void build_target_measure(float *X, float *K, float *centers) {
    for (int m = 0; m < 32; m++) {
        for (int d = 0; d < OT_D; d++) centers[m * OT_D + d] = (d < 12) ? (1.2f * rand_norm()) : (0.12f * rand_norm());
    }
    int pts_per = XP_N / 32;
    #pragma omp parallel for schedule(static)
    for (int t = 0; t < XP_N; t++) {
        int m = t / pts_per;
        uint64_t z = (uint64_t)(t + 1) * 0x9e3779b97f4a7c15ULL;
        float *xt = X + (size_t)t * OT_D;
        float *kt = K + (size_t)t * XP_D;
        double n2 = 0.0;
        for (int d = 0; d < OT_D; d++) {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            double u1 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            double u2 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
            float noise = (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2)) * 0.14f;
            float v = centers[m * OT_D + d] + noise;
            xt[d] = v; kt[d] = v;
            n2 += (double)v * v;
        }
        kt[63] = -0.5f * (float)n2;
    }
}

static void ot_step_bf(const float *X, const float Y[OT_B][OT_D], float eps,
                       float T_out[OT_B][OT_D], double w2_out[OT_B], double *ms_out) {
    double t0 = now_ms();
    double beta = 1.0 / (double)eps;
    double yn2[OT_B];
    for (int b = 0; b < OT_B; b++) {
        double s = 0.0;
        for (int d = 0; d < OT_D; d++) s += (double)Y[b][d] * Y[b][d];
        yn2[b] = s;
    }
    double max_lw[OT_B];
    for (int b = 0; b < OT_B; b++) max_lw[b] = -1e30;
    #pragma omp parallel
    {
        double lmax[OT_B];
        for (int b = 0; b < OT_B; b++) lmax[b] = -1e30;
        #pragma omp for schedule(static)
        for (int t = 0; t < XP_N; t++) {
            const float *xt = X + (size_t)t * OT_D;
            double xn2 = 0.0;
            for (int d = 0; d < OT_D; d++) xn2 += (double)xt[d] * xt[d];
            for (int b = 0; b < OT_B; b++) {
                double dot = 0.0;
                for (int d = 0; d < OT_D; d++) dot += (double)Y[b][d] * xt[d];
                double lw = beta * (dot - 0.5 * xn2);
                if (lw > lmax[b]) lmax[b] = lw;
            }
        }
        #pragma omp critical
        {
            for (int b = 0; b < OT_B; b++) if (lmax[b] > max_lw[b]) max_lw[b] = lmax[b];
        }
    }

    double z_sum[OT_B] = {0}, x_acc[OT_B][OT_D] = {{0}};
    #pragma omp parallel
    {
        double lz[OT_B] = {0}, lx[OT_B][OT_D] = {{0}};
        #pragma omp for schedule(static)
        for (int t = 0; t < XP_N; t++) {
            const float *xt = X + (size_t)t * OT_D;
            double xn2 = 0.0;
            for (int d = 0; d < OT_D; d++) xn2 += (double)xt[d] * xt[d];
            for (int b = 0; b < OT_B; b++) {
                double dot = 0.0;
                for (int d = 0; d < OT_D; d++) dot += (double)Y[b][d] * xt[d];
                double lw = beta * (dot - 0.5 * xn2) - max_lw[b];
                if (lw > -36.0) {
                    double w = exp(lw);
                    lz[b] += w;
                    for (int d = 0; d < OT_D; d++) lx[b][d] += w * xt[d];
                }
            }
        }
        #pragma omp critical
        {
            for (int b = 0; b < OT_B; b++) {
                z_sum[b] += lz[b];
                for (int d = 0; d < OT_D; d++) x_acc[b][d] += lx[b][d];
            }
        }
    }

    for (int b = 0; b < OT_B; b++) {
        double iz = 1.0 / z_sum[b];
        for (int d = 0; d < OT_D; d++) T_out[b][d] = (float)(x_acc[b][d] * iz);
        double log_mean_e = max_lw[b] + log(z_sum[b]) - log((double)XP_N);
        w2_out[b] = yn2[b] - 2.0 * (double)eps * log_mean_e;
    }
    *ms_out = now_ms() - t0;
}

static void ot_step_xpv4(const XPv4Index64 *idx, const float *X, const float Y[OT_B][OT_D], float eps,
                         float T_out[OT_B][OT_D], double w2_out[OT_B], int *ck_open_out, double *ms_out) {
    double t0 = now_ms();
    float beta = 1.0f / eps;
    float Q[OT_B][XP_D];
    XPv4Query64 pq[OT_B];
    double yn2[OT_B];

    for (int b = 0; b < OT_B; b++) {
        double s = 0.0;
        for (int d = 0; d < OT_D; d++) {
            Q[b][d] = beta * Y[b][d];
            s += (double)Y[b][d] * Y[b][d];
        }
        Q[b][63] = beta;
        yn2[b] = s;
        xpv4_prep_query(&pq[b], Q[b], 1.0f);
    }

    float page_ub[OT_B][XP_NPAGES];
    int top_p[OT_B][8];
    float top_u[OT_B][8];
    for (int b = 0; b < OT_B; b++) {
        for (int k = 0; k < 8; k++) { top_p[b][k] = 0; top_u[b][k] = -1e30f; }
    }
    for (int p = 0; p < XP_NPAGES; p++) {
        const XPv4Meta64 *mp = &idx->pages[p];
        for (int b = 0; b < OT_B; b++) {
            float ub = xpv4_ub_dual(&pq[b], mp);
            page_ub[b][p] = ub;
            if (ub > top_u[b][7]) {
                top_u[b][7] = ub; top_p[b][7] = p;
                for (int k = 7; k > 0 && top_u[b][k] > top_u[b][k-1]; k--) {
                    float tu = top_u[b][k-1]; top_u[b][k-1] = top_u[b][k]; top_u[b][k] = tu;
                    int tp = top_p[b][k-1]; top_p[b][k-1] = top_p[b][k]; top_p[b][k] = tp;
                }
            }
        }
    }

    float m_best[OT_B];
    for (int b = 0; b < OT_B; b++) {
        float mb = -1e30f;
        for (int k = 0; k < 8; k++) {
            int tb = top_p[b][k] * XP_PAGE_SZ;
            for (int i = 0; i < XP_PAGE_SZ; i++) {
                const float *kt = idx->K_fp32 + (size_t)(tb + i) * XP_D;
                float dot = 0.0f;
                for (int d = 0; d < XP_D; d++) dot += Q[b][d] * kt[d];
                if (dot > mb) mb = dot;
            }
        }
        m_best[b] = mb;
    }

    uint8_t *ck_mask = (uint8_t*)calloc(XP_NCHUNKS, 1);
    float m_true[OT_B];
    for (int b = 0; b < OT_B; b++) m_true[b] = m_best[b];
    int ck_open = 0;

    #pragma omp parallel
    {
        float lm[OT_B];
        for (int b = 0; b < OT_B; b++) lm[b] = m_best[b];
        int lck = 0;
        #pragma omp for schedule(dynamic, 64)
        for (int p = 0; p < XP_NPAGES; p++) {
            uint8_t pm = 0;
            for (int b = 0; b < OT_B; b++) {
                if (page_ub[b][p] >= m_best[b] - 21.0f) pm |= (uint8_t)(1U << b);
            }
            if (!pm) continue;
            int gb = p * XP_CPAGE;
            for (int c = 0; c < XP_CPAGE; c++) {
                int g = gb + c;
                const XPv4Meta64 *mc = &idx->chunks[g];
                uint8_t cm = 0;
                for (int b = 0; b < OT_B; b++) {
                    if (!(pm & (1U << b))) continue;
                    if (xpv4_ub_dual(&pq[b], mc) >= m_best[b] - 21.0f) cm |= (uint8_t)(1U << b);
                }
                if (!cm) continue;
                ck_mask[g] = cm;
                lck++;
                int tb = g * XP_CHUNK_SZ;
                for (int b = 0; b < OT_B; b++) {
                    if (!(cm & (1U << b))) continue;
                    for (int i = 0; i < XP_CHUNK_SZ; i++) {
                        const float *kt = idx->K_fp32 + (size_t)(tb + i) * XP_D;
                        float dot = 0.0f;
                        for (int d = 0; d < XP_D; d++) dot += Q[b][d] * kt[d];
                        if (dot > lm[b]) lm[b] = dot;
                    }
                }
            }
        }
        #pragma omp critical
        {
            ck_open += lck;
            for (int b = 0; b < OT_B; b++) if (lm[b] > m_true[b]) m_true[b] = lm[b];
        }
    }

    double z_sum[OT_B] = {0}, x_acc[OT_B][OT_D] = {{0}};
    #pragma omp parallel
    {
        double lz[OT_B] = {0}, lx[OT_B][OT_D] = {{0}};
        #pragma omp for schedule(dynamic, 32)
        for (int g = 0; g < XP_NCHUNKS; g++) {
            uint8_t cm = ck_mask[g];
            if (!cm) continue;
            int tb = g * XP_CHUNK_SZ;
            for (int b = 0; b < OT_B; b++) {
                if (!(cm & (1U << b))) continue;
                double mt = (double)m_true[b];
                for (int i = 0; i < XP_CHUNK_SZ; i++) {
                    int t = tb + i;
                    const float *kt = idx->K_fp32 + (size_t)t * XP_D;
                    double dot = 0.0;
                    for (int d = 0; d < XP_D; d++) dot += (double)Q[b][d] * (double)kt[d];
                    double lw = dot - mt;
                    if (lw > -36.0) {
                        double w = exp(lw);
                        lz[b] += w;
                        const float *xt = X + (size_t)t * OT_D;
                        for (int d = 0; d < OT_D; d++) lx[b][d] += w * (double)xt[d];
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (int b = 0; b < OT_B; b++) {
                z_sum[b] += lz[b];
                for (int d = 0; d < OT_D; d++) x_acc[b][d] += lx[b][d];
            }
        }
    }
    free(ck_mask);

    for (int b = 0; b < OT_B; b++) {
        double iz = 1.0 / z_sum[b];
        for (int d = 0; d < OT_D; d++) T_out[b][d] = (float)(x_acc[b][d] * iz);
        double log_mean_e = (double)m_true[b] + log(z_sum[b]) - log((double)XP_N);
        w2_out[b] = yn2[b] - 2.0 * (double)eps * log_mean_e;
    }
    *ck_open_out = ck_open;
    *ms_out = now_ms() - t0;
}

int main(void) {
    printf("=== XENO-WASSERSTEIN-1M (Exact Entropic OT Barycentric Flow, B=8 -> N=1,048,576) ===\n");
    rng_st = 0x0710552026ULL;
    float *X = (float*)aligned_alloc(64, (size_t)XP_N * OT_D * sizeof(float));
    float *K = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
    float *centers = (float*)malloc(32 * OT_D * sizeof(float));
    build_target_measure(X, K, centers);
    XPv4Index64 *idx = xpv4_build_64(K, NULL, 1);
    free(K);

    float Y[OT_B][OT_D];
    for (int b = 0; b < OT_B; b++) {
        for (int d = 0; d < OT_D; d++) Y[b][d] = centers[b * OT_D + d] + 0.90f * rand_norm();
    }

    float eps_sched[6] = {0.45f, 0.28f, 0.16f, 0.10f, 0.06f, 0.04f};
    float Tw[OT_B][OT_D]; double w2w[OT_B], msw; int ckw;
    ot_step_bf(X, Y, 0.3f, Tw, w2w, &msw);
    ot_step_xpv4(idx, X, Y, 0.3f, Tw, w2w, &ckw, &msw);

    double tot_bf = 0.0, tot_xp = 0.0;
    for (int st = 0; st < 6; st++) {
        float T_bf[OT_B][OT_D], T_xp[OT_B][OT_D];
        double w2_bf[OT_B], w2_xp[OT_B], ms_bf, ms_xp;
        int ck_open = 0;
        ot_step_bf(X, Y, eps_sched[st], T_bf, w2_bf, &ms_bf);
        ot_step_xpv4(idx, X, Y, eps_sched[st], T_xp, w2_xp, &ck_open, &ms_xp);
        double max_w2_err = 0.0, mean_w2 = 0.0, max_t_err = 0.0;
        for (int b = 0; b < OT_B; b++) {
            double ew = fabs(w2_xp[b] - w2_bf[b]);
            if (ew > max_w2_err) max_w2_err = ew;
            mean_w2 += w2_xp[b];
            for (int d = 0; d < OT_D; d++) {
                double et = fabs((double)T_xp[b][d] - (double)T_bf[b][d]);
                if (et > max_t_err) max_t_err = et;
            }
        }
        tot_bf += ms_bf; tot_xp += ms_xp;
        printf("Step %d (eps=%.2f): W2_eps=%.4f | max_W2_err=%.2e | max_T_err=%.2e | "
               "XPv4=%.2fms (ck=%5d=%.2f%%) vs BF=%.2fms (%.1fx)\n",
               st, eps_sched[st], mean_w2 / OT_B, max_w2_err, max_t_err,
               ms_xp, ck_open, 100.0 * ck_open / XP_NCHUNKS, ms_bf, ms_bf / ms_xp);
        for (int b = 0; b < OT_B; b++) {
            for (int d = 0; d < OT_D; d++) Y[b][d] = 0.25f * Y[b][d] + 0.75f * T_xp[b][d];
        }
    }
    printf("Total 6-Step Exact Wasserstein-2 Flow (8 -> 1M): XPv4=%.2f ms vs BF=%.2f ms (%.2fx)\n",
           tot_xp, tot_bf, tot_bf / tot_xp);

    xpv4_free_64(idx);
    free(X); free(centers);
    return 0;
}
