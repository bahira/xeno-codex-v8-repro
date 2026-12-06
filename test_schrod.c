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

static uint64_t rng_st = 0x517cc1b727220a95ULL;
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

typedef struct {
    XPv4Index64 *idx;
    float *Z;
    float *action;
    uint8_t *slit_id;
} QuantumPaths;

static QuantumPaths build_quantum_paths(uint64_t seed) {
    rng_st = seed;
    QuantumPaths qp;
    qp.Z = (float*)aligned_alloc(64, (size_t)XP_N * 62 * sizeof(float));
    qp.action = (float*)aligned_alloc(64, (size_t)XP_N * sizeof(float));
    qp.slit_id = (uint8_t*)aligned_alloc(64, (size_t)XP_N);

    float slitA[62], slitB[62];
    for (int d = 0; d < 62; d++) {
        slitA[d] = (d == 0) ? -0.40f : ((d < 8) ? 0.15f * rand_norm() : 0.0f);
        slitB[d] = (d == 0) ? +0.40f : slitA[d];
    }

    float *K = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
    for (int t = 0; t < XP_N; t++) {
        float *zt = qp.Z + (size_t)t * 62;
        float *kt = K + (size_t)t * XP_D;
        double n2 = 0.0;
        if (t < 32768) {
            qp.slit_id[t] = 0;
            for (int d = 0; d < 62; d++) {
                float v = slitA[d] + 0.22f * rand_norm();
                zt[d] = v; kt[d] = v; n2 += (double)v * v;
            }
            qp.action[t] = 0.5f * (float)n2 * 0.05f;
        } else if (t < 65536) {
            qp.slit_id[t] = 1;
            for (int d = 0; d < 62; d++) {
                float v = slitB[d] + 0.22f * rand_norm();
                zt[d] = v; kt[d] = v; n2 += (double)v * v;
            }
            qp.action[t] = 0.5f * (float)n2 * 0.05f;
        } else {
            qp.slit_id[t] = 2;
            float shift = 2.5f + 0.5f * (float)(t & 7);
            for (int d = 0; d < 62; d++) {
                float v = ((d == 1) ? shift : 0.0f) + 0.45f * rand_norm();
                zt[d] = v; kt[d] = v; n2 += (double)v * v;
            }
            qp.action[t] = 0.3f * (float)n2;
        }
        kt[62] = -0.5f * (float)n2;
        kt[63] = 0.0f;
    }

    qp.idx = xpv4_build_64(K, NULL, 1);
    free(K);
    return qp;
}

static void free_quantum_paths(QuantumPaths *qp) {
    xpv4_free_64(qp->idx);
    free(qp->Z);
    free(qp->action);
    free(qp->slit_id);
}

typedef struct {
    double re;
    double im;
    double intensity;
    double max_log_w;
    int chunks_opened;
    double ms;
} InterferometerResult;

static InterferometerResult eval_feynman_bf(const QuantumPaths *qp, const float *z_det,
                                            float alpha, float hbar, float phi_AB) {
    double t0 = now_ms();
    double det_n2 = 0.0;
    for (int d = 0; d < 62; d++) det_n2 += (double)z_det[d] * z_det[d];

    double max_lw = -1e30;
    #pragma omp parallel for reduction(max:max_lw) schedule(static)
    for (int t = 0; t < XP_N; t++) {
        const float *zt = qp->Z + (size_t)t * 62;
        double d2 = 0.0;
        for (int d = 0; d < 62; d++) {
            double diff = (double)z_det[d] - (double)zt[d];
            d2 += diff * diff;
        }
        double lw = -0.5 * (double)alpha * d2;
        if (lw > max_lw) max_lw = lw;
    }

    double sum_re = 0.0, sum_im = 0.0;
    #pragma omp parallel for reduction(+:sum_re,sum_im) schedule(static)
    for (int t = 0; t < XP_N; t++) {
        const float *zt = qp->Z + (size_t)t * 62;
        double d2 = 0.0;
        for (int d = 0; d < 62; d++) {
            double diff = (double)z_det[d] - (double)zt[d];
            d2 += diff * diff;
        }
        double lw = -0.5 * (double)alpha * d2 - max_lw;
        if (lw > -40.0) {
            double w = exp(lw);
            double ph = (double)qp->action[t] / (double)hbar + (qp->slit_id[t] == 1 ? (double)phi_AB : 0.0);
            sum_re += w * cos(ph);
            sum_im += w * sin(ph);
        }
    }
    InterferometerResult res;
    res.re = sum_re;
    res.im = sum_im;
    res.intensity = sum_re * sum_re + sum_im * sum_im;
    res.max_log_w = max_lw;
    res.chunks_opened = XP_NCHUNKS;
    res.ms = now_ms() - t0;
    return res;
}

static InterferometerResult eval_feynman_xpv4(const QuantumPaths *qp, const float *z_det,
                                              float alpha, float hbar, float phi_AB) {
    double t0 = now_ms();
    float Q[XP_D];
    double det_n2 = 0.0;
    for (int d = 0; d < 62; d++) {
        Q[d] = alpha * z_det[d];
        det_n2 += (double)z_det[d] * z_det[d];
    }
    Q[62] = alpha;
    Q[63] = 0.0f;

    XPv4Query64 pq;
    xpv4_prep_query(&pq, Q, 1.0f);

    float page_ub[XP_NPAGES];
    int top_p[4] = {0, 1, 2, 3};
    float top_u[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    for (int p = 0; p < XP_NPAGES; p++) {
        float ub = xpv4_ub_dual(&pq, &qp->idx->pages[p]);
        page_ub[p] = ub;
        if (ub > top_u[3]) {
            top_u[3] = ub; top_p[3] = p;
            for (int k = 3; k > 0 && top_u[k] > top_u[k-1]; k--) {
                float tu = top_u[k-1]; top_u[k-1] = top_u[k]; top_u[k] = tu;
                int tp = top_p[k-1]; top_p[k-1] = top_p[k]; top_p[k] = tp;
            }
        }
    }

    float m_best = -1e30f;
    for (int k = 0; k < 4; k++) {
        int p = top_p[k];
        int t_start = p * XP_PAGE_SZ;
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            const float *kt = qp->idx->K_fp32 + (size_t)(t_start + i) * XP_D;
            float dot = 0.0f;
            for (int d = 0; d < 63; d++) dot += Q[d] * kt[d];
            if (dot > m_best) m_best = dot;
        }
    }

    uint8_t *ck_active = (uint8_t*)calloc(XP_NCHUNKS, 1);
    float cutoff = m_best - 21.0f;
    int chunks_opened = 0;
    float m_true = m_best;

    #pragma omp parallel for reduction(max:m_true) reduction(+:chunks_opened) schedule(dynamic, 64)
    for (int p = 0; p < XP_NPAGES; p++) {
        if (page_ub[p] < cutoff) continue;
        int g_base = p * XP_CPAGE;
        for (int c = 0; c < XP_CPAGE; c++) {
            int g = g_base + c;
            float cub = xpv4_ub_dual(&pq, &qp->idx->chunks[g]);
            if (cub < cutoff) continue;
            ck_active[g] = 1;
            chunks_opened++;
            int t_base = g * XP_CHUNK_SZ;
            for (int i = 0; i < XP_CHUNK_SZ; i++) {
                const float *kt = qp->idx->K_fp32 + (size_t)(t_base + i) * XP_D;
                float dot = 0.0f;
                for (int d = 0; d < 63; d++) dot += Q[d] * kt[d];
                if (dot > m_true) m_true = dot;
            }
        }
    }

    double sum_re = 0.0, sum_im = 0.0;
    #pragma omp parallel for reduction(+:sum_re,sum_im) schedule(dynamic, 32)
    for (int g = 0; g < XP_NCHUNKS; g++) {
        if (!ck_active[g]) continue;
        int t_base = g * XP_CHUNK_SZ;
        for (int i = 0; i < XP_CHUNK_SZ; i++) {
            int t = t_base + i;
            const float *kt = qp->idx->K_fp32 + (size_t)t * XP_D;
            double dot = 0.0;
            for (int d = 0; d < 63; d++) dot += (double)Q[d] * (double)kt[d];
            double lw = dot - (double)m_true;
            if (lw > -40.0) {
                double w = exp(lw);
                double ph = (double)qp->action[t] / (double)hbar + (qp->slit_id[t] == 1 ? (double)phi_AB : 0.0);
                sum_re += w * cos(ph);
                sum_im += w * sin(ph);
            }
        }
    }
    free(ck_active);

    InterferometerResult res;
    res.re = sum_re;
    res.im = sum_im;
    res.intensity = sum_re * sum_re + sum_im * sum_im;
    res.max_log_w = (double)m_true - 0.5 * (double)alpha * det_n2;
    res.chunks_opened = chunks_opened;
    res.ms = now_ms() - t0;
    return res;
}

int main(void) {
    printf("=== XENO-SCHRODINGER-1M (62D Coherent-State Feynman Path Integral, N=1,048,576) ===\n");
    double tb0 = now_ms();
    QuantumPaths qp = build_quantum_paths(0x77777777ULL);
    printf("Build 1M paths + XPv4 index: %.2f ms\n", now_ms() - tb0);

    float z_det[62] = {0};
    for (int d = 1; d < 62; d++) {
        double mean_d = 0.0;
        for (int t = 0; t < 65536; t++) mean_d += qp.Z[(size_t)t * 62 + d];
        z_det[d] = (float)(mean_d / 65536.0);
    }

    float alpha = 8.0f;
    float hbar  = 1.0f;
    float phis[5] = {0.0f, (float)(0.5 * M_PI), (float)M_PI, (float)(1.5 * M_PI), (float)(2.0 * M_PI)};
    const char *labels[5] = {"0 (Constructive)", "pi/2 (Quadrature)", "pi (DESTRUCTIVE)", "3pi/2 (Quadrature)", "2pi (Constructive)"};

    double I_max = 0.0, I_min = 1e30;
    double bf_tot_ms = 0.0, xp_tot_ms = 0.0;
    for (int k = 0; k < 5; k++) {
        InterferometerResult r_bf = eval_feynman_bf(&qp, z_det, alpha, hbar, phis[k]);
        InterferometerResult r_xp = eval_feynman_xpv4(&qp, z_det, alpha, hbar, phis[k]);
        double scale = exp(r_xp.max_log_w - r_bf.max_log_w);
        double xp_re_s = r_xp.re * scale;
        double xp_im_s = r_xp.im * scale;
        double xp_I_s  = xp_re_s * xp_re_s + xp_im_s * xp_im_s;
        double err_amp = hypot(xp_re_s - r_bf.re, xp_im_s - r_bf.im) / (hypot(r_bf.re, r_bf.im) + 1.0);
        if (xp_I_s > I_max) I_max = xp_I_s;
        if (xp_I_s < I_min) I_min = xp_I_s;
        bf_tot_ms += r_bf.ms;
        xp_tot_ms += r_xp.ms;

        printf("[phi_AB = %-18s] BF=(%8.3f, %8.3f) I=%11.2f (%.2f ms) | "
               "XPv4=(%8.3f, %8.3f) I=%11.2f (%.3f ms, ck=%d/%d=%.3f%%) | amp_err=%.2e\n",
               labels[k], r_bf.re, r_bf.im, r_bf.intensity, r_bf.ms,
               xp_re_s, xp_im_s, xp_I_s, r_xp.ms, r_xp.chunks_opened, XP_NCHUNKS,
               100.0 * r_xp.chunks_opened / XP_NCHUNKS, err_amp);
    }
    double visibility = (I_max - I_min) / (I_max + I_min);
    printf("Interference Visibility V = %.6f | Mean Speedup = %.2fx\n",
           visibility, bf_tot_ms / xp_tot_ms);

    free_quantum_paths(&qp);
    return 0;
}
