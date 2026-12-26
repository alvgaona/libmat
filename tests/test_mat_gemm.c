#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <stdlib.h>

// Whole numbers keep every result exact, so == is safe
static mat_elem_t *random_data(size_t n) {
    mat_elem_t *data = (mat_elem_t *)malloc(n * sizeof(mat_elem_t));
    for (size_t i = 0; i < n; i++) {
        data[i] = (mat_elem_t)(rand() % 9 - 4);
    }
    return data;
}

// C = alpha * op(A) * op(B) + beta * C, with 3 unused rows below each matrix
static bool gemm_matches(size_t m, size_t k, size_t n, mat_trans_t transA,
                         mat_trans_t transB, mat_elem_t alpha,
                         mat_elem_t beta) {
    size_t lda = (transA ? k : m) + 3, ldb = (transB ? n : k) + 3, ldc = m + 3;
    mat_elem_t *A = random_data(lda * (transA ? m : k));
    mat_elem_t *B = random_data(ldb * (transB ? k : n));
    mat_elem_t *C = random_data(ldc * n);
    mat_elem_t *before = (mat_elem_t *)malloc(ldc * n * sizeof(mat_elem_t));
    memcpy(before, C, ldc * n * sizeof(mat_elem_t));

    mat__gemm_strided_(C, ldc, alpha, A, lda, transA, B, ldb, transB, m, k, n,
                       beta);

    bool ok = true;
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < ldc; i++) {
            mat_elem_t expected = before[j * ldc + i];
            if (i < m) {
                mat_elem_t sum = 0;
                for (size_t p = 0; p < k; p++) {
                    sum += (transA ? A[i * lda + p] : A[p * lda + i]) *
                           (transB ? B[p * ldb + j] : B[j * ldb + p]);
                }
                expected = beta * expected + alpha * sum;
            }
            ok = ok && C[j * ldc + i] == expected;
        }
    }

    free(A);
    free(B);
    free(C);
    free(before);
    return ok;
}

static void test_gemm_sizes(void) {
    TEST_BEGIN("gemm sizes, transposes, alpha and beta");
    // Around the tile sizes, then past the block sizes for rows and for k
    size_t sizes[][3] = {{1, 1, 1},    {3, 2, 5},     {6, 7, 6},
                         {8, 8, 8},    {15, 4, 7},    {16, 9, 12},
                         {17, 5, 13},  {31, 33, 11},  {64, 20, 12},
                         {65, 20, 13}, {128, 10, 18}, {129, 10, 11},
                         {300, 3, 19}, {20, 256, 10}, {35, 257, 9},
                         {150, 520, 14}};

    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        for (int trans = 0; trans < 4; trans++) {
            mat_trans_t transA = trans & 1 ? MAT_TRANS : MAT_NO_TRANS;
            mat_trans_t transB = trans & 2 ? MAT_TRANS : MAT_NO_TRANS;
            size_t m = sizes[s][0], k = sizes[s][1], n = sizes[s][2];
            CHECK(gemm_matches(m, k, n, transA, transB, 1, 0));
            CHECK(gemm_matches(m, k, n, transA, transB, -2, 3));
        }
    }
    TEST_END();
}

static void test_mat_gemm(void) {
    TEST_BEGIN("mat_gemm 37x20x29");
    Mat *A = mat_mat(37, 20), *B = mat_mat(20, 29), *C = mat_mat(37, 29);
    for (size_t i = 0; i < 37 * 20; i++) {
        A->data[i] = (mat_elem_t)(i % 7) - 3;
    }
    for (size_t i = 0; i < 20 * 29; i++) {
        B->data[i] = (mat_elem_t)(i % 5) - 2;
    }
    for (size_t i = 0; i < 37 * 29; i++) {
        C->data[i] = (mat_elem_t)(i % 3);
    }

    mat_gemm(C, -1, A, B, 2);

    bool ok = true;
    for (size_t i = 0; i < 37; i++) {
        for (size_t j = 0; j < 29; j++) {
            mat_elem_t expected = 2 * (mat_elem_t)((j * 37 + i) % 3);
            for (size_t k = 0; k < 20; k++) {
                expected -= mat_at(A, i, k) * mat_at(B, k, j);
            }
            ok = ok && mat_at(C, i, j) == expected;
        }
    }
    CHECK(ok);
    mat_free_mat(A);
    mat_free_mat(B);
    mat_free_mat(C);
    TEST_END();
}

int main(void) {
    printf("mat_gemm (%s):\n", MAT_ARCH);

    test_gemm_sizes();
    test_mat_gemm();

    TEST_SUMMARY();
}
