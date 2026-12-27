<!--
Title this PR with Conventional Commits, e.g. `fix: report failure from mat_chol on NaN`.
Types in use are feat, fix, perf, refactor, test, bench, docs, ci and chore.
Keep the PR focused, with one logical change. Write short, plain sentences.
-->

## Summary

<!-- What was wrong or slow, who is affected, and what happens now. For a fix, include the cause. -->

## Changes

<!-- List the notable changes and the new tests. Say what to review first. -->

## Accuracy

<!--
Remove if results don't change.
Give the largest error on main and in this PR, and say which matrices you used.
-->

## Performance

<!--
Remove if no numeric code changes.
Compare with main, Eigen and OpenBLAS at small and large sizes, and mention anything that gets slower.
Give the precision, CPU, compiler, flags and number of threads.
The bench workflow doesn't start by itself for changes to mat.h. Run it on main and on your branch with
`gh workflow run bench --ref my-branch`.
-->

| Function | n | main | this PR | Eigen | OpenBLAS |
|---|---:|---:|---:|---:|---:|
| `mat_` | 32 | | | | |
| `mat_` | 128 | | | | |
| `mat_` | 512 | | | | |

## Breaking changes

<!-- Remove if there are none. Say what callers have to change. -->

## Related

<!-- Every fix needs an issue, so file one first. Remove for other PRs that have none. -->

Closes #

## Checklist

<!--
Remove what doesn't apply and add the other checks you ran.
Run `make clean` whenever you change the flags, or make can reuse the old test programs:
  make clean && make check
  make clean && make check CC="gcc -mavx2 -mfma"
  make clean && make check CC="gcc -DMAT_DOUBLE_PRECISION"
  make clean && make check CC="gcc -mavx2 -mfma -DMAT_DOUBLE_PRECISION"
Leave out `-mavx2 -mfma` on ARM.
-->

- [ ] PR title follows [Conventional Commits](https://www.conventionalcommits.org/)
- [ ] The new tests fail without the fix and pass with it
- [ ] `make check` passes in both precisions, with and without AVX2
- [ ] `mat.c` builds without warnings, as C and as C++
