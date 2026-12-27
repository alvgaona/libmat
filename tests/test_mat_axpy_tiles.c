// Runs the mat_axpy tests on the loops for chips without float SIMD
#define MAT_HAS_SCALAR_TILES
#include "test_mat_axpy.c"
