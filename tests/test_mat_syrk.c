#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <stdlib.h>

// Whole numbers keep every result exact, so == is safe
static bool syrk_lower_matches(size_t n, size_t k, mat_elem_t beta) {
    Mat *A = mat_mat(n, k);
    Mat *C = mat_mat(n, n);
    for (size_t i = 0; i < n * k; i++) {
        A->data[i] = (mat_elem_t)(rand() % 9 - 4);
    }
    for (size_t i = 0; i < n * n; i++) {
        C->data[i] = (mat_elem_t)(i % 5);
    }

    mat_syrk(C, A, -2, beta, 'L');

    bool ok = true;
    for (size_t j = 0; j < n; j++) {
        for (size_t i = j; i < n; i++) {
            mat_elem_t sum = 0;
            for (size_t p = 0; p < k; p++) {
                sum += mat_at(A, i, p) * mat_at(A, j, p);
            }
            mat_elem_t before = (mat_elem_t)((j * n + i) % 5);
            ok = ok && mat_at(C, i, j) == beta * before - 2 * sum;
        }
    }

    mat_free_mat(A);
    mat_free_mat(C);
    return ok;
}

static void test_syrk_lower_sizes(void) {
    TEST_BEGIN("mat_syrk lower sizes");
    // The blocked kernel starts at n = 96 and splits k every 32
    size_t ns[] = {1, 2, 3, 4, 5, 7, 8, 13, 95, 96, 101, 110};
    size_t ks[] = {1, 2, 3, 4, 7, 32, 37};

    for (size_t a = 0; a < sizeof(ns) / sizeof(ns[0]); a++) {
        for (size_t b = 0; b < sizeof(ks) / sizeof(ks[0]); b++) {
            for (int beta = 0; beta <= 2; beta++) {
                CHECK(syrk_lower_matches(ns[a], ks[b], (mat_elem_t)beta));
            }
        }
    }
    TEST_END();
}

int main(void) {
    printf("mat_syrk (%s):\n", MAT_ARCH);

    test_syrk_lower_sizes();

    TEST_SUMMARY();
}
