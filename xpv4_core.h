#ifndef XPV4_CORE_H
#define XPV4_CORE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <omp.h>

#define XP_N        1048576
#define XP_PAGE_SZ  256
#define XP_CHUNK_SZ 16
#define XP_NPAGES   (XP_N / XP_PAGE_SZ)
#define XP_NCHUNKS  (XP_N / XP_CHUNK_SZ)
#define XP_CPAGE    (XP_PAGE_SZ / XP_CHUNK_SZ)
#define XP_D        64

typedef struct __attribute__((aligned(64))) {
    int8_t Lq[XP_D];
    int8_t Uq[XP_D];
    int8_t muq[XP_D];
    float  s_box;
    float  s_mu;
    float  R;
    float  pad[13];
} XPv4Block64;

typedef struct __attribute__((aligned(64))) {
    int8_t Lq[XP_D];
    int8_t Uq[XP_D];
    int8_t muq[XP_D];
    float  s_box;
    float  s_mu;
    float  R;
    float  s_vec;
    float  fallback_s;
    float  pad[11];
} XPv4Meta64;

typedef struct {
    XPv4Meta64 *pages;
    XPv4Meta64 *chunks;
    int8_t     *K_i8;
    int8_t     *V_i8;
    float      *v_scale;
    float      *K_fp32;
} XPv4Index64;

typedef struct {
    int16_t q_i16[XP_D];
    float   q_s;
    float   eps_q1;
    float   q_norm2;
    float   inv_sqrt_d;
} XPv4Query64;

static inline float xp_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline int8_t xp_clamp_i8(double x) {
    if (x <= -127.0) return -127;
    if (x >= 127.0)  return 127;
    return (int8_t)x;
}

static void xp_build_meta(XPv4Meta64 *m, const float *K, int start, int count) {
    float min_v[XP_D], max_v[XP_D], mean_v[XP_D];
    for (int d = 0; d < XP_D; d++) {
        float v0 = K[(size_t)start * XP_D + d];
        min_v[d] = v0;
        max_v[d] = v0;
        mean_v[d] = 0.0f;
    }
    float max_abs = 0.0f;
    for (int i = 0; i < count; i++) {
        const float *kt = K + (size_t)(start + i) * XP_D;
        for (int d = 0; d < XP_D; d++) {
            float v = kt[d];
            if (v < min_v[d]) min_v[d] = v;
            if (v > max_v[d]) max_v[d] = v;
            mean_v[d] += v;
            float av = fabsf(v);
            if (av > max_abs) max_abs = av;
        }
    }
    float inv_cnt = 1.0f / (float)count;
    float max_mu_abs = 0.0f;
    for (int d = 0; d < XP_D; d++) {
        mean_v[d] *= inv_cnt;
        float am = fabsf(mean_v[d]);
        if (am > max_mu_abs) max_mu_abs = am;
    }
    float s_box = (max_abs / 127.0f) * (1.0f + 1e-6f);
    if (s_box < 1e-30f) s_box = 1e-30f;
    float s_mu = (max_mu_abs / 127.0f) * (1.0f + 1e-6f);
    if (s_mu < 1e-30f) s_mu = 1e-30f;

    m->s_box = s_box;
    m->s_mu  = s_mu;
    m->s_vec = s_box;

    float mu_hat[XP_D];
    for (int d = 0; d < XP_D; d++) {
        m->Lq[d]  = xp_clamp_i8(floor((double)min_v[d] / (double)s_box));
        m->Uq[d]  = xp_clamp_i8(ceil((double)max_v[d] / (double)s_box));
        m->muq[d] = xp_clamp_i8(llround((double)mean_v[d] / (double)s_mu));
        mu_hat[d] = (float)m->muq[d] * s_mu;
    }

    double max_r2 = 0.0;
    for (int i = 0; i < count; i++) {
        const float *kt = K + (size_t)(start + i) * XP_D;
        double r2 = 0.0;
        for (int d = 0; d < XP_D; d++) {
            double diff = (double)kt[d] - (double)mu_hat[d];
            r2 += diff * diff;
        }
        if (r2 > max_r2) max_r2 = r2;
    }
    m->R = (float)(sqrt(max_r2) * (1.0 + 1e-6));
}

static XPv4Index64* xpv4_build_64(const float *K, const float *V, int keep_fp32) {
    XPv4Index64 *idx = (XPv4Index64*)calloc(1, sizeof(XPv4Index64));
    idx->pages   = (XPv4Meta64*)aligned_alloc(64, (size_t)XP_NPAGES * sizeof(XPv4Meta64));
    idx->chunks  = (XPv4Meta64*)aligned_alloc(64, (size_t)XP_NCHUNKS * sizeof(XPv4Meta64));
    idx->K_i8    = (int8_t*)aligned_alloc(64, (size_t)XP_N * XP_D);
    if (V) {
        idx->V_i8    = (int8_t*)aligned_alloc(64, (size_t)XP_N * XP_D);
        idx->v_scale = (float*)aligned_alloc(64, (size_t)XP_NCHUNKS * sizeof(float));
    }
    if (keep_fp32) {
        idx->K_fp32 = (float*)aligned_alloc(64, (size_t)XP_N * XP_D * sizeof(float));
        memcpy(idx->K_fp32, K, (size_t)XP_N * XP_D * sizeof(float));
    }

    #pragma omp parallel for schedule(static)
    for (int p = 0; p < XP_NPAGES; p++) {
        xp_build_meta(&idx->pages[p], K, p * XP_PAGE_SZ, XP_PAGE_SZ);
        for (int c = 0; c < XP_CPAGE; c++) {
            int g = p * XP_CPAGE + c;
            int start = g * XP_CHUNK_SZ;
            xp_build_meta(&idx->chunks[g], K, start, XP_CHUNK_SZ);
            float sk = idx->chunks[g].s_vec;
            for (int i = 0; i < XP_CHUNK_SZ; i++) {
                const float *kt = K + (size_t)(start + i) * XP_D;
                int8_t *kd = idx->K_i8 + (size_t)(start + i) * XP_D;
                for (int d = 0; d < XP_D; d++) {
                    kd[d] = xp_clamp_i8(llround((double)kt[d] / (double)sk));
                }
            }
            if (V) {
                float vmax = 0.0f;
                for (int i = 0; i < XP_CHUNK_SZ; i++) {
                    const float *vt = V + (size_t)(start + i) * XP_D;
                    for (int d = 0; d < XP_D; d++) {
                        float av = fabsf(vt[d]);
                        if (av > vmax) vmax = av;
                    }
                }
                float sv = (vmax / 127.0f) * (1.0f + 1e-6f);
                if (sv < 1e-30f) sv = 1e-30f;
                idx->v_scale[g] = sv;
                for (int i = 0; i < XP_CHUNK_SZ; i++) {
                    const float *vt = V + (size_t)(start + i) * XP_D;
                    int8_t *vd = idx->V_i8 + (size_t)(start + i) * XP_D;
                    for (int d = 0; d < XP_D; d++) {
                        vd[d] = xp_clamp_i8(llround((double)vt[d] / (double)sv));
                    }
                }
            }
        }
    }
    return idx;
}

static void xpv4_free_64(XPv4Index64 *idx) {
    if (!idx) return;
    free(idx->pages);
    free(idx->chunks);
    free(idx->K_i8);
    free(idx->V_i8);
    free(idx->v_scale);
    free(idx->K_fp32);
    free(idx);
}

static inline void xpv4_prep_query(XPv4Query64 *pq, const float *Q, float inv_sqrt_d) {
    float qmax = 0.0f;
    double qn2 = 0.0;
    for (int d = 0; d < XP_D; d++) {
        float av = fabsf(Q[d]);
        if (av > qmax) qmax = av;
        qn2 += (double)Q[d] * (double)Q[d];
    }
    float qs = (qmax / 32767.0f) * (1.0f + 1e-6f);
    if (qs < 1e-30f) qs = 1e-30f;
    pq->q_s = qs;
    pq->q_norm2 = (float)sqrt(qn2);
    pq->inv_sqrt_d = inv_sqrt_d;
    double eps1 = 0.0;
    for (int d = 0; d < XP_D; d++) {
        long r = llround((double)Q[d] / (double)qs);
        if (r < -32767) r = -32767;
        if (r >  32767) r =  32767;
        pq->q_i16[d] = (int16_t)r;
        eps1 += fabs((double)Q[d] - (double)r * (double)qs);
    }
    pq->eps_q1 = (float)(eps1 * (1.0 + 1e-6));
}

static inline int32_t avx2_dot_i16_i8_64(const int16_t *q, const int8_t *k) {
    __m256i acc = _mm256_setzero_si256();
    for (int off = 0; off < 64; off += 16) {
        __m128i k8  = _mm_loadu_si128((const __m128i*)(k + off));
        __m256i k16 = _mm256_cvtepi8_epi16(k8);
        __m256i q16 = _mm256_loadu_si256((const __m256i*)(q + off));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q16, k16));
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline float xpv4_ub_dual(const XPv4Query64 *pq, const XPv4Meta64 *m) {
    __m256i acc_box = _mm256_setzero_si256();
    __m256i acc_mu  = _mm256_setzero_si256();
    __m256i zero    = _mm256_setzero_si256();
    for (int off = 0; off < 64; off += 16) {
        __m256i q16 = _mm256_loadu_si256((const __m256i*)(pq->q_i16 + off));
        __m256i neg_mask = _mm256_cmpgt_epi16(zero, q16);
        __m128i l8  = _mm_loadu_si128((const __m128i*)(m->Lq + off));
        __m128i u8  = _mm_loadu_si128((const __m128i*)(m->Uq + off));
        __m128i mu8 = _mm_loadu_si128((const __m128i*)(m->muq + off));
        __m256i l16 = _mm256_cvtepi8_epi16(l8);
        __m256i u16 = _mm256_cvtepi8_epi16(u8);
        __m256i mu16 = _mm256_cvtepi8_epi16(mu8);
        __m256i b16 = _mm256_blendv_epi8(u16, l16, neg_mask);
        acc_box = _mm256_add_epi32(acc_box, _mm256_madd_epi16(q16, b16));
        acc_mu  = _mm256_add_epi32(acc_mu,  _mm256_madd_epi16(q16, mu16));
    }
    __m128i lo1 = _mm256_castsi256_si128(acc_box);
    __m128i hi1 = _mm256_extracti128_si256(acc_box, 1);
    __m128i s1  = _mm_add_epi32(lo1, hi1);
    s1 = _mm_hadd_epi32(s1, s1); s1 = _mm_hadd_epi32(s1, s1);
    int32_t dot_box = _mm_cvtsi128_si32(s1);

    __m128i lo2 = _mm256_castsi256_si128(acc_mu);
    __m128i hi2 = _mm256_extracti128_si256(acc_mu, 1);
    __m128i s2  = _mm_add_epi32(lo2, hi2);
    s2 = _mm_hadd_epi32(s2, s2); s2 = _mm_hadd_epi32(s2, s2);
    int32_t dot_mu = _mm_cvtsi128_si32(s2);

    float invd = pq->inv_sqrt_d;
    float ub_box  = ((float)dot_box * pq->q_s * m->s_box + 127.0f * pq->eps_q1 * m->s_box) * invd;
    float ub_ball = ((float)dot_mu  * pq->q_s * m->s_mu  + 127.0f * pq->eps_q1 * m->s_mu + pq->q_norm2 * m->R) * invd;
    return ub_box < ub_ball ? ub_box : ub_ball;
}

static inline __m256 fast_exp256_ps(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 c1    = _mm256_set1_ps(0.693359375f);
    const __m256 c2    = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_min_ps(x, max_x);
    x = _mm256_max_ps(x, min_x);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 tmp = _mm256_mul_ps(fx, c1);
    __m256 z = _mm256_mul_ps(fx, c2);
    x = _mm256_sub_ps(x, tmp);
    x = _mm256_sub_ps(x, z);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

#endif
