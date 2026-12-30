# DotAttention 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

DotAttention computes scaled dot-product attention and reverse-mode
gradients in standalone C11, C++17 and Python 3.9+. It accepts already
projected queries, keys and values. One call can use a single head or
split contiguous feature groups into multiple heads and concatenate
the results. No third-party libraries, network or accelerator are needed.

## Python

Add the `python` directory to the import path. A zero query makes the
allowed keys equiprobable. The example shows how the causal boundary
changes the mean.

```python
import dotattention as da
q = [[0, 0], [0, 0]]
k = [[1, 0], [0, 1]]
v = [[2, 4], [6, 8]]
y = da.forward(q, k, v, heads=2, causal=True)
assert y == ((2., 4.), (4., 6.))
dq, dk, dv = da.backward(q, k, v, [[1, 1], [1, 1]], heads=2, causal=True)
assert dv == ((1.5, 1.5), (0.5, 0.5))
```

Both functions accept the same optional arguments `heads=1, causal=False,
past=0, mask=None`. Pass rectangular lists or tuples of finite float or
integer entries. Boolean entries are reserved for the optional mask.
The results are tuples of rows. Bad data or shapes raise `ValueError`.

## Shapes and masks

| Argument | Shape | Meaning |
|---|---|---|
| Q | n × D | query features |
| K | m × D | key features |
| V | m × W | value features |
| Y and dY | n × W | output and incoming derivative |
| mask | n × m | allowed query and key pairs, shared across heads |

All dimensions are positive. D and W must each be divisible by the
positive head count H. For each head, use the corresponding D/H features
of Q and K and W/H features of V. Compute scores as the dot product
divided by the square root of D/H. Subtract the maximum visible score
before exponentiation, normalize over visible keys, and take the
weighted mean of the values. Every backward call recomputes probabilities
from the original inputs and options. It returns dQ, dK and dV in their
original shapes.

A true mask entry permits attention. In causal mode key j also has to
satisfy `j <= i + past` for query i, counting from zero. Set past to
the number of earlier keys preceding the first query, between 0 and m.
Use 0 outside causal mode. A row with no visible keys yields a zero
output and contributes zero to every gradient. This applies even when
all rows are masked.

## C11

Compile from the repository root with
`cc -std=c11 -Ic example.c c/dotattention.c -lm`.

```c
#include "dotattention.h"
int main(void) {
    double qv[4]={0}, kv[]={1,0,0,1}, vv[]={2,4,6,8}, yv[4];
    da_matrix q={2,2,4,qv}, k={2,2,4,kv}, v={2,2,4,vv}, y={2,2,4,yv};
    da_options opts={2,1,0,NULL,0};
    if (da_forward(q,k,v,opts,y)!=DA_OK) return 1;
    return yv[0]!=2 || yv[3]!=6;
}
```

Use `da_backward(q,k,v,opts,dy,dq,dk,dv)` for gradients. Each matrix
declares rows, columns, exact element count and a pointer to contiguous
row-major doubles. Provide valid buffers of the declared length. Keep
writable outputs disjoint from each other and all inputs. Options hold
heads, causal flag (0 or 1), past, a row-major byte mask and the mask
count. Supply n×m bytes of 0 or 1, or NULL and count zero. Invalid inputs
return `DA_INVALID`. Workspace allocation failure returns `DA_ALLOC`.
On either error the output buffers stay unchanged.

## C++17

Compile the header-only version with `c++ -std=c++17 -Icpp example.cpp`.

```cpp
#include "dotattention.hpp"
int main() {
    using namespace dotattention;
    Matrix q{2,2,{0,0,0,0}}, k{2,2,{1,0,0,1}}, v{2,2,{2,4,6,8}};
    Options opts{2,true,0,{}};
    auto y = forward(q,k,v,opts);
    auto g = backward(q,k,v,Matrix{2,2,{1,1,1,1}},opts);
    return y.data[3]!=6 || g.dv.data[0]!=1.5;
}
```

Matrices own flat row-major vectors. The optional mask is an empty
vector or n×m bytes of 0 or 1. Invalid data raises `std::invalid_argument`.

## Limits and checks

Each numeric matrix is limited to 65,536 entries of magnitude at most
1e60. The work limit is n × m × (D + W) ≤ 4,194,304. These bounds leave
headroom for products and gradient sums in double precision. Use ordinary
floating-point semantics without fast-math. Native score and weighted
sums use compensated addition. Backward centers values and keys on a
maximum-score key to reduce cancellation. Very small probabilities can
underflow to zero. Last bits can differ between compilers and platforms.
The kernel uses row workspaces and has quadratic work for self-attention.
Callers handle batching, projections, cached storage and dropout.

Run `make test` on Linux with GNU Make, GCC/G++, Python 3.9+ and native
AddressSanitizer and UndefinedBehaviorSanitizer. The suite compares
deterministic native results with Python, checks central differences,
causal isolation, offsets, full masking, cancellation, size boundaries
and invalid inputs. Leak detection is disabled. Use `make check` for the
optimized tests alone and `make clean` to remove build outputs.
