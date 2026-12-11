/*
 * DTW alignment used by the account template and residuals (EventSign Sec. 6.3),
 * built as a shared library and loaded with ctypes (eventsign/native.py).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * DTW alignment of series b (m x d) onto the time indices of series a (n x d),
 * Euclidean local cost, unconstrained window. out (n x d) receives, for every
 * index i of a, the mean of the points of b matched to i along the optimal
 * warping path. Returns the accumulated DTW distance.
 */
double es_dtw_align(const float *a, int n, const float *b, int m, int d, float *out) {
    double *D = (double *)malloc((size_t)(n + 1) * (m + 1) * sizeof(double));
    uint8_t *dir = (uint8_t *)calloc((size_t)(n + 1) * (m + 1), 1);
    int *jlo = (int *)malloc((size_t)n * sizeof(int));
    int *jhi = (int *)malloc((size_t)n * sizeof(int));
    if (!D || !dir || !jlo || !jhi) { free(D); free(dir); free(jlo); free(jhi); return -1.0; }
    const int M1 = m + 1;
    for (int i = 0; i <= n; i++) for (int j = 0; j <= m; j++) D[(size_t)i * M1 + j] = 1e30;
    D[0] = 0.0;
    for (int i = 1; i <= n; i++) {
        const float *ai = a + (size_t)(i - 1) * d;
        for (int j = 1; j <= m; j++) {
            const float *bj = b + (size_t)(j - 1) * d;
            double c = 0.0;
            for (int k = 0; k < d; k++) { double v = (double)ai[k] - (double)bj[k]; c += v * v; }
            c = sqrt(c);
            double best = D[(size_t)(i - 1) * M1 + (j - 1)]; uint8_t step = 1;      /* diagonal */
            double up = D[(size_t)(i - 1) * M1 + j], left = D[(size_t)i * M1 + (j - 1)];
            if (up < best) { best = up; step = 2; }                                  /* advance a only */
            if (left < best) { best = left; step = 4; }                              /* advance b only */
            D[(size_t)i * M1 + j] = c + best; dir[(size_t)i * M1 + j] = step;
        }
    }
    for (int i = 0; i < n; i++) { jlo[i] = m; jhi[i] = -1; }
    int i = n, j = m;
    while (i > 0 && j > 0) {
        if (j - 1 < jlo[i - 1]) jlo[i - 1] = j - 1;
        if (j - 1 > jhi[i - 1]) jhi[i - 1] = j - 1;
        uint8_t step = dir[(size_t)i * M1 + j];
        if (step == 1) { i--; j--; } else if (step == 2) { i--; } else if (step == 4) { j--; } else break;
    }
    for (int r = 0; r < n; r++) {
        int lo = jlo[r], hi = jhi[r];
        for (int k = 0; k < d; k++) {
            double sum = 0.0;
            for (int q = lo; q <= hi; q++) sum += b[(size_t)q * d + k];
            out[(size_t)r * d + k] = (float)(sum / (hi - lo + 1));
        }
    }
    double dist = D[(size_t)n * M1 + m];
    free(D); free(dir); free(jlo); free(jhi);
    return dist;
}
