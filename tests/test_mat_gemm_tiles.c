// Runs the mat_gemm tests on the tiles for chips without float SIMD
#define MAT_HAS_SCALAR_TILES
#include "test_mat_gemm.c"
