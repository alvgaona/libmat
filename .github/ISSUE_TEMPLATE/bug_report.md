---
name: Bug report
about: Wrong results, crashes, hangs or build errors
labels: bug
---

<!--
Search the open and closed issues first.
Name the function and the problem in the title, e.g. "mat_qr returns NaN for some low-rank matrices".
-->

<!-- What goes wrong, in which functions and for which matrices? Does the function report an error? -->

## Reproduce

<!-- A full program that others can compile, as small as possible. -->

```c
#define MAT_IMPLEMENTATION
#include "mat.h"
#include <stdio.h>

int main(void) {
}
```

```
gcc -O2 repro.c -o repro -lm && ./repro
```

<!-- Paste the output here. -->

```
```

<!-- What should it print instead, and how do you know? -->

## Cause

<!-- Remove if you don't know. Link to the lines in mat.h with a permalink. Press y on GitHub to get one. -->

## Fix

<!-- Remove if you don't know. Say what you tried and whether the existing tests pass with it. -->

<!-- Fill in the line below. The commit can also be a release, e.g. v0.1.1. -->

Tested at COMMIT in PRECISION, on CPU and OS with COMPILER.
