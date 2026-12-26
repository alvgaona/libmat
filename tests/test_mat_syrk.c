#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"
#include <stdlib.h>

// Whole numbers keep every result exact, so == is safe
static bool syrk_matches(size_t n, size_t k, mat_elem_t beta, bool trans,
                         char uplo) {
    Mat *A = trans ? mat_mat(k, n) : mat_mat(n, k);
    Mat *C = mat_mat(n, n);
    for (size_t i = 0; i < n * k; i++) {
        A->data[i] = (mat_elem_t)(rand() % 9 - 4);
    }
    for (size_t i = 0; i < n * n; i++) {
        C->data[i] = (mat_elem_t)(i % 5);
    }

    if (trans) {
        mat_syrk_t(C, A, -2, beta, uplo);
    } else {
        mat_syrk(C, A, -2, beta, uplo);
    }

    bool ok = true;
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) {
            mat_elem_t expected = (mat_elem_t)((j * n + i) % 5);
            // The other triangle must not change
            if (uplo == 'L' ? i >= j : i <= j) {
                mat_elem_t sum = 0;
                for (size_t p = 0; p < k; p++) {
                    sum += trans ? mat_at(A, p, i) * mat_at(A, p, j)
                                 : mat_at(A, i, p) * mat_at(A, j, p);
                }
                expected = beta * expected - 2 * sum;
            }
            ok = ok && mat_at(C, i, j) == expected;
        }
    }

    mat_free_mat(A);
    mat_free_mat(C);
    return ok;
}

static void test_syrk_sizes(const char *name, bool trans, char uplo) {
    TEST_BEGIN(name);
    // The blocked kernel starts at n = 96 and splits k every 32
    size_t ns[] = {1, 2, 3, 4, 5, 7, 8, 13, 95, 96, 101, 110};
    size_t ks[] = {1, 2, 3, 4, 7, 32, 37};

    for (size_t a = 0; a < sizeof(ns) / sizeof(ns[0]); a++) {
        for (size_t b = 0; b < sizeof(ks) / sizeof(ks[0]); b++) {
            for (int beta = 0; beta <= 2; beta++) {
                CHECK(syrk_matches(ns[a], ks[b], (mat_elem_t)beta, trans,
                                   uplo));
            }
        }
    }
    TEST_END();
}

int main(void) {
    printf("mat_syrk (%s):\n", MAT_ARCH);

    test_syrk_sizes("mat_syrk lower sizes", false, 'L');
    test_syrk_sizes("mat_syrk upper sizes", false, 'U');
    test_syrk_sizes("mat_syrk_t lower sizes", true, 'L');
    test_syrk_sizes("mat_syrk_t upper sizes", true, 'U');

    TEST_SUMMARY();
}
