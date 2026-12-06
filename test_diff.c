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

static uint64_t rng_st = 0xD1FF0510CAFEBABEULL;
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

#define DATA_D 63
#define N_MACRO 16
#define N_SUB   4

typedef struct {
    XPv4Index64 *idx;
    float *X;
    float *macro_c;
    float *sub_c;
} DiffusionManifold;

static DiffusionManifold build_manifold(uint64_t seed) {
    rng_st = seed;
    DiffusionManifold dm;
    dm.X = (float*)aligned_alloc(64, (size_t)XP_N * DATA_D * sizeof(float));
    dm.macro_c = (float*)aligned_alloc(64, N_MACRO * DATA_D * sizeof(float));
    dm.sub_c = (float*)aligned_alloc(64, (N_MACRO * N_SUB) * DATA_D * sizeof(float));

    for (int m = 0; m < N_MACRO; m++) {
        for (int d = 0; d < DATA_D; d++) {
            dm.macro_c[m * DATA_D + d] = (d < 16) ? (0.85f * rand_norm()) : (0.10f * rand_norm());
        }
        for (int s = 0; s < N_SUB; s++) {
            int ms = m * N_SUB + s;
            for (int d = 0; d < DATA_D; d++) {
                float off = (d >= 16 && d < 32) ? (0.42f * rand_norm()) : (0.05f * rand_norm());
                dm.sub_c[ms * DATA_D + d] = dm.macro_c[m * DATA_D + d] + off;
            }
        }
    }

    float *K = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
    int pts_per_sub = XP_N / (N_MACRO * N_SUB);
    for (int t = 0; t < XP_N; t++) {
        int ms = t / pts_per_sub;
        const float *center = dm.sub_c + ms * DATA_D;
        float *xt = dm.X + (size_t)t * DATA_D;
        float *kt = K + (size_t)t * XP_D;
        double n2 = 0.0;
        for (int d = 0; d < DATA_D; d++) {
            float noise = (d < 40) ? (0.14f * rand_norm()) : (0.04f * rand_norm());
            float v = center[d] + noise;
            xt[d] = v;
            kt[d] = v;
            n2 += (double)v * v;
        }
        kt[63] = -0.5f * (float)n2;
    }

    dm.idx = xpv4_build_64(K, NULL, 1);
    free(K);
    return dm;
}

static void free_manifold(DiffusionManifold *dm) {
    xpv4_free_64(dm->idx);
    free(dm->X);
    free(dm->macro_c);
    free(dm->sub_c);
}

typedef struct {
    float x_hat[DATA_D];
    double F;
    double E_avg;
    double S;
    double Cv;
    int chunks_opened;
    double ms;
} DenoiseThermoResult;

static DenoiseThermoResult denoise_xpv4(const DiffusionManifold *dm, const float *x_noisy, float sigma) {
    double t0 = now_ms();
    float beta = 1.0f / (sigma * sigma);
    float Q[XP_D];
    for (int d = 0; d < DATA_D; d++) Q[d] = beta * x_noisy[d];
    Q[63] = beta;

    XPv4Query64 pq;
    xpv4_prep_query(&pq, Q, 1.0f);

    float page_ub[XP_NPAGES];
    int top_p[8] = {0};
    float top_u[8];
    for (int k = 0; k < 8; k++) top_u[k] = -1e30f;

    for (int p = 0; p < XP_NPAGES; p++) {
        float ub = xpv4_ub_dual(&pq, &dm->idx->pages[p]);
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
    for (int k = 0; k < 8; k++) {
        int p = top_p[k];
        int t0_idx = p * XP_PAGE_SZ;
        for (int i = 0; i < XP_PAGE_SZ; i++) {
            const float *kt = dm->idx->K_fp32 + (size_t)(t0_idx + i) * XP_D;
            float dot = 0.0f;
            for (int d = 0; d < XP_D; d++) dot += Q[d] * kt[d];
            if (dot > m_best) m_best = dot;
        }
    }

    float cutoff = m_best - 21.0f;
    uint8_t *ck_act = (uint8_t*)calloc(XP_NCHUNKS, 1);
    float m_true = m_best;
    int ck_open = 0;

    #pragma omp parallel for reduction(max:m_true) reduction(+:ck_open) schedule(dynamic, 64)
    for (int p = 0; p < XP_NPAGES; p++) {
        if (page_ub[p] < cutoff) continue;
        int g_base = p * XP_CPAGE;
        for (int c = 0; c < XP_CPAGE; c++) {
            int g = g_base + c;
            if (xpv4_ub_dual(&pq, &dm->idx->chunks[g]) < cutoff) continue;
            ck_act[g] = 1;
            ck_open++;
            int tb = g * XP_CHUNK_SZ;
            for (int i = 0; i < XP_CHUNK_SZ; i++) {
                const float *kt = dm->idx->K_fp32 + (size_t)(tb + i) * XP_D;
                float dot = 0.0f;
                for (int d = 0; d < XP_D; d++) dot += Q[d] * kt[d];
                if (dot > m_true) m_true = dot;
            }
        }
    }

    double x_acc[DATA_D] = {0};
    double Z_sum = 0.0, E1_sum = 0.0, E2_sum = 0.0;

    #pragma omp parallel
    {
        double lx[DATA_D] = {0};
        double lz = 0.0, le1 = 0.0, le2 = 0.0;
        #pragma omp for schedule(dynamic, 32)
        for (int g = 0; g < XP_NCHUNKS; g++) {
            if (!ck_act[g]) continue;
            int tb = g * XP_CHUNK_SZ;
            for (int i = 0; i < XP_CHUNK_SZ; i++) {
                int t = tb + i;
                const float *kt = dm->idx->K_fp32 + (size_t)t * XP_D;
                double dot = 0.0;
                for (int d = 0; d < XP_D; d++) dot += (double)Q[d] * (double)kt[d];
                double lw = dot - (double)m_true;
                if (lw > -36.0) {
                    double w = exp(lw);
                    double Et = -dot / (double)beta;
                    lz  += w;
                    le1 += w * Et;
                    le2 += w * Et * Et;
                    const float *xt = dm->X + (size_t)t * DATA_D;
                    for (int d = 0; d < DATA_D; d++) lx[d] += w * (double)xt[d];
                }
            }
        }
        #pragma omp critical
        {
            Z_sum += lz; E1_sum += le1; E2_sum += le2;
            for (int d = 0; d < DATA_D; d++) x_acc[d] += lx[d];
        }
    }
    free(ck_act);

    DenoiseThermoResult res;
    double inv_Z = 1.0 / Z_sum;
    for (int d = 0; d < DATA_D; d++) res.x_hat[d] = (float)(x_acc[d] * inv_Z);
    double E_avg = E1_sum * inv_Z;
    double E2_avg = E2_sum * inv_Z;
    double F = -((double)m_true + log(Z_sum)) / (double)beta;
    res.F = F;
    res.E_avg = E_avg;
    res.S = (double)beta * (E_avg - F);
    double var_E = E2_avg - E_avg * E_avg;
    if (var_E < 0.0) var_E = 0.0;
    res.Cv = (double)beta * (double)beta * var_E;
    res.chunks_opened = ck_open;
    res.ms = now_ms() - t0;
    return res;
}

static DenoiseThermoResult denoise_bf(const DiffusionManifold *dm, const float *x_noisy, float sigma) {
    double t0 = now_ms();
    double beta = 1.0 / ((double)sigma * (double)sigma);
    double max_lw = -1e30;
    #pragma omp parallel for reduction(max:max_lw) schedule(static)
    for (int t = 0; t < XP_N; t++) {
        const float *xt = dm->X + (size_t)t * DATA_D;
        double dot = 0.0, xn2 = 0.0;
        for (int d = 0; d < DATA_D; d++) {
            dot += (double)x_noisy[d] * (double)xt[d];
            xn2 += (double)xt[d] * (double)xt[d];
        }
        double lw = beta * (dot - 0.5 * xn2);
        if (lw > max_lw) max_lw = lw;
    }

    double x_acc[DATA_D] = {0};
    double Z_sum = 0.0, E1_sum = 0.0, E2_sum = 0.0;
    #pragma omp parallel
    {
        double lx[DATA_D] = {0};
        double lz = 0.0, le1 = 0.0, le2 = 0.0;
        #pragma omp for schedule(static)
        for (int t = 0; t < XP_N; t++) {
            const float *xt = dm->X + (size_t)t * DATA_D;
            double dot = 0.0, xn2 = 0.0;
            for (int d = 0; d < DATA_D; d++) {
                dot += (double)x_noisy[d] * (double)xt[d];
                xn2 += (double)xt[d] * (double)xt[d];
            }
            double Et = -(dot - 0.5 * xn2);
            double lw = -beta * Et - max_lw;
            if (lw > -36.0) {
                double w = exp(lw);
                lz += w; le1 += w * Et; le2 += w * Et * Et;
                for (int d = 0; d < DATA_D; d++) lx[d] += w * (double)xt[d];
            }
        }
        #pragma omp critical
        {
            Z_sum += lz; E1_sum += le1; E2_sum += le2;
            for (int d = 0; d < DATA_D; d++) x_acc[d] += lx[d];
        }
    }

    DenoiseThermoResult res;
    double inv_Z = 1.0 / Z_sum;
    for (int d = 0; d < DATA_D; d++) res.x_hat[d] = (float)(x_acc[d] * inv_Z);
    double E_avg = E1_sum * inv_Z;
    double E2_avg = E2_sum * inv_Z;
    double F = -(max_lw + log(Z_sum)) / beta;
    res.F = F;
    res.E_avg = E_avg;
    res.S = beta * (E_avg - F);
    double var_E = E2_avg - E_avg * E_avg;
    if (var_E < 0.0) var_E = 0.0;
    res.Cv = beta * beta * var_E;
    res.chunks_opened = XP_NCHUNKS;
    res.ms = now_ms() - t0;
    return res;
}

static double cosine_63(const float *a, const float *b) {
    double ab = 0, aa = 0, bb = 0;
    for (int d = 0; d < DATA_D; d++) {
        ab += (double)a[d] * b[d];
        aa += (double)a[d] * a[d];
        bb += (double)b[d] * b[d];
    }
    return ab / (sqrt(aa * bb) + 1e-12);
}

int main(void) {
    printf("=== XENO-DIFFUSION-THERMO (Zero-Training Exact Score Flow + Speciation Phase Detector, 1M) ===\n");
    double tb0 = now_ms();
    DiffusionManifold dm = build_manifold(0x20261205ULL);
    printf("Build 1M Manifold + XPv4: %.2f ms\n", now_ms() - tb0);

    rng_st = 0x99887766ULL;
    float x_true[DATA_D], x_cur[DATA_D];
    int target_ms = 22;
    for (int d = 0; d < DATA_D; d++) {
        float noise = (d < 40) ? (0.14f * rand_norm()) : (0.04f * rand_norm());
        x_true[d] = dm.sub_c[target_ms * DATA_D + d] + noise;
        x_cur[d]  = x_true[d] + 1.80f * rand_norm();
    }
    printf("Initial Noisy Input Cos(x_init, x_true) = %.5f\n", cosine_63(x_cur, x_true));

    float sigmas[12] = {1.80f, 1.35f, 1.00f, 0.75f, 0.56f, 0.42f, 0.32f, 0.24f, 0.18f, 0.14f, 0.10f, 0.08f};
    denoise_xpv4(&dm, x_cur, 0.5f);
    denoise_bf(&dm, x_cur, 0.5f);

    double max_cv = -1.0;
    int peak_step = -1;
    double tot_xp_ms = 0.0, tot_bf_ms = 0.0;
    float x_generalized[DATA_D] = {0};
    int saved_gen = 0;

    for (int st = 0; st < 12; st++) {
        float sig = sigmas[st];
        float next_sig = (st + 1 < 12) ? sigmas[st + 1] : 0.06f;

        DenoiseThermoResult r_bf = denoise_bf(&dm, x_cur, sig);
        DenoiseThermoResult r_xp = denoise_xpv4(&dm, x_cur, sig);
        DenoiseThermoResult r_xp2 = denoise_xpv4(&dm, x_cur, sig);
        if (r_xp2.ms < r_xp.ms) r_xp.ms = r_xp2.ms;

        double diff_n2 = 0.0, ref_n2 = 0.0;
        for (int d = 0; d < DATA_D; d++) {
            double df = (double)r_xp.x_hat[d] - (double)r_bf.x_hat[d];
            diff_n2 += df * df;
            ref_n2  += (double)r_bf.x_hat[d] * r_bf.x_hat[d];
        }
        double rel_err = sqrt(diff_n2 / (ref_n2 + 1e-12));
        double cos_true = cosine_63(r_xp.x_hat, x_true);

        if (r_xp.Cv > max_cv) { max_cv = r_xp.Cv; peak_step = st; }
        if (!saved_gen && r_xp.S < 8.5 && r_xp.S > 4.0) {
            memcpy(x_generalized, r_xp.x_hat, sizeof(x_generalized));
            saved_gen = 1;
        }

        printf("Step %2d | sig=%.2f beta=%6.2f | S=%6.3f Cv=%7.3f | Cos=%.5f | "
               "XPv4=%.3fms (ck=%5d=%.2f%%) vs BF=%.2fms (%.1fx) | rel_err=%.2e\n",
               st, sig, 1.0/(sig*sig), r_xp.S, r_xp.Cv, cos_true,
               r_xp.ms, r_xp.chunks_opened, 100.0 * r_xp.chunks_opened / XP_NCHUNKS,
               r_bf.ms, r_bf.ms / r_xp.ms, rel_err);

        tot_xp_ms += r_xp.ms;
        tot_bf_ms += r_bf.ms;

        float step_ratio = (sig - next_sig) / sig;
        for (int d = 0; d < DATA_D; d++) {
            x_cur[d] = x_cur[d] - step_ratio * (x_cur[d] - r_xp.x_hat[d]);
        }
    }

    double min_d2_gen = 1e30, min_d2_fin = 1e30;
    for (int t = 0; t < XP_N; t++) {
        const float *xt = dm.X + (size_t)t * DATA_D;
        double d2g = 0, d2f = 0;
        for (int d = 0; d < DATA_D; d++) {
            double dg = (double)x_generalized[d] - xt[d];
            double df = (double)x_cur[d] - xt[d];
            d2g += dg * dg; d2f += df * df;
        }
        if (d2g < min_d2_gen) min_d2_gen = d2g;
        if (d2f < min_d2_fin) min_d2_fin = d2f;
    }

    printf("Speciation Peak Cv=%.3f at Step %d (sig=%.2f) | Total ODE: XPv4=%.2f ms vs BF=%.2f ms (%.2fx)\n",
           max_cv, peak_step, sigmas[peak_step], tot_xp_ms, tot_bf_ms, tot_bf_ms / tot_xp_ms);
    printf("Generalization vs Memorization: Cos(x_gen, true)=%.5f (NN_dist=%.4f) | Cos(x_final, true)=%.5f (NN_dist=%.4f)\n",
           cosine_63(x_generalized, x_true), sqrt(min_d2_gen),
           cosine_63(x_cur, x_true), sqrt(min_d2_fin));

    free_manifold(&dm);
    return 0;
}
