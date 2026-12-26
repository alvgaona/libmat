// Shared by the benchmarks that call OpenBLAS
#pragma once

#include <cstdio>
#include <cstdlib>

extern "C" void openblas_set_num_threads(int num_threads);
extern "C" int openblas_get_num_threads(void);

// OPENBLAS_NUM_THREADS can't be set from here, a shared OpenBLAS reads it before the benchmark starts
static void openblas_use_one_thread(void) {
    openblas_set_num_threads(1);
    if (openblas_get_num_threads() != 1) {
        fprintf(stderr, "OpenBLAS is using %d threads\n", openblas_get_num_threads());
        exit(1);
    }
}

// Stops the benchmark if a LAPACK call fails, since a failed call returns early and looks fast
#define LAPACK_CHECK(call)                                          \
    do {                                                            \
        int info = (int)(call);                                     \
        if (info != 0) {                                            \
            fprintf(stderr, "%s returned %d\n", #call, info);       \
            exit(1);                                                \
        }                                                           \
    } while (0)
