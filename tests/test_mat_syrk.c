#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"

// Sizes around the SIMD widths, and past the size where blocking starts
static const size_t sizes[] = {1, 2, 3, 4, 5, 8, 9, 17, 100};
#define NUM_SIZES (sizeof(sizes) / sizeof(sizes[0]))

// The requested triangle must match mat_gemm on an explicit transpose, and the
// other one must not change
static bool syrk_matches_gemm(size_t rows, size_t cols, bool trans, char uplo) {
    Mat *A = mat_mat(rows, cols);
    Mat *At = mat_mat(cols, rows);
    // Small integers, so every sum is exact
    for (size_t i = 0; i < rows * cols; i++)
        A->data[i] = (mat_elem_t)(i * 7 % 11) - 5;
    mat_t(At, A);

    size_t n = trans ? cols : rows;
    Mat *C = mat_mat(n, n);
    for (size_t i = 0; i < n * n; i++)
        C->data[i] = (mat_elem_t)(i * 5 % 13);  // Not symmetric
    Mat *before = mat_rdeep_copy(C);
    Mat *expected = mat_rdeep_copy(C);
    if (trans) {
        mat_syrk_t(C, A, 1, 2, uplo);
        mat_gemm(expected, 1, At, A, 2);
    } else {
        mat_syrk(C, A, 1, 2, uplo);
        mat_gemm(expected, 1, A, At, 2);
    }

    bool ok = true;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            bool requested = uplo == 'L' ? i >= j : i <= j;
            ok = ok && MAT_AT(C, i, j) ==
                           MAT_AT(requested ? expected : before, i, j);
        }

    mat_free_mat(A);
    mat_free_mat(At);
    mat_free_mat(C);
    mat_free_mat(before);
    mat_free_mat(expected);
    return ok;
}

void test_mat_syrk(void) {
    TEST_BEGIN("mat_syrk matches mat_gemm");
    for (size_t r = 0; r < NUM_SIZES; r++) {
        for (size_t c = 0; c < NUM_SIZES; c++) {
            CHECK(syrk_matches_gemm(sizes[r], sizes[c], false, 'L'));
            CHECK(syrk_matches_gemm(sizes[r], sizes[c], false, 'U'));
        }
    }
    TEST_END();
}

void test_mat_syrk_t(void) {
    TEST_BEGIN("mat_syrk_t matches mat_gemm");
    for (size_t r = 0; r < NUM_SIZES; r++) {
        for (size_t c = 0; c < NUM_SIZES; c++) {
            CHECK(syrk_matches_gemm(sizes[r], sizes[c], true, 'L'));
            CHECK(syrk_matches_gemm(sizes[r], sizes[c], true, 'U'));
        }
    }
    TEST_END();
}

int main(void) {
    printf("mat_syrk:\n");

    test_mat_syrk();
    test_mat_syrk_t();

    TEST_SUMMARY();
}
