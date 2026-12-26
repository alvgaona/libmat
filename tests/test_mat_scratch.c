#include <stdlib.h>

static int live_blocks = 0;

static void *counting_malloc(size_t bytes) {
    live_blocks++;
    return malloc(bytes);
}

static void *counting_calloc(size_t n, size_t bytes) {
    live_blocks++;
    return calloc(n, bytes);
}

static void counting_free(void *ptr) {
    if (ptr != NULL) {
        live_blocks--;
    }
    free(ptr);
}

#define MAT_MALLOC(sz) counting_malloc(sz)
#define MAT_CALLOC(n, sz) counting_calloc(n, sz)
#define MAT_FREE(p) counting_free(p)
// Small enough that some buffers fit and others go to the heap
#define MAT_SCRATCH_SIZE 1024
#define MATDEF static inline
#define MAT_IMPLEMENTATION
#include "mat.h"
#include "test.h"

// Whole numbers keep every result exact, so == is safe
static void test_scratch(size_t n) {
    Mat *A = mat_mat(n, n);
    Mat *C = mat_mat(n, n);
    Mat *D = mat_mat(n, n);
    for (size_t i = 0; i < n * n; i++) {
        A->data[i] = (mat_elem_t)(i % 7) - 3;
    }
    mat_gemm(C, 1, A, A, 0); // allocates the scratch buffer

    int before = live_blocks;
    for (int i = 0; i < 3; i++) {
        mat_gemm(C, 1, A, A, 0);
        mat_syrk_t(D, A, 1, 0, 'L');
    }
    CHECK(live_blocks == before);

    bool ok = true;
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            mat_elem_t c = 0, d = 0;
            for (size_t k = 0; k < n; k++) {
                c += mat_at(A, i, k) * mat_at(A, k, j);
                d += mat_at(A, k, i) * mat_at(A, k, j);
            }
            ok = ok && mat_at(C, i, j) == c && (i < j || mat_at(D, i, j) == d);
        }
    }
    CHECK(ok);

    mat_free_mat(A);
    mat_free_mat(C);
    mat_free_mat(D);
}

int main(void) {
    printf("mat_scratch (%s):\n", MAT_ARCH);

    TEST_BEGIN("no leaks when the scratch buffer is full");
    size_t ns[] = {1, 3, 8, 11, 16, 33};
    for (size_t i = 0; i < sizeof(ns) / sizeof(ns[0]); i++) {
        test_scratch(ns[i]);
    }
    TEST_END();

    TEST_SUMMARY();
}
