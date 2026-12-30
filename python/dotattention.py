"""Scaled dot-product attention for finite, bounded row matrices."""
import math


def _matrix(x):
    if not isinstance(x, (tuple, list)) or not 0 < len(x) <= 65536:
        raise ValueError("expected nonempty rows")
    if not isinstance(x[0], (tuple, list)) or not 0 < len(x[0])*len(x) <= 65536:
        raise ValueError("invalid matrix size")
    width = len(x[0])
    if any(not isinstance(row, (tuple, list)) or len(row) != width for row in x):
        raise ValueError("ragged rows")
    if any(type(a) not in (int, float) or not abs(a) <= 1e60 for row in x for a in row):
        raise ValueError("expected finite numeric entries of magnitude at most 1e60")
    return tuple(tuple(map(float, row)) for row in x)


def _prepare(q, k, v, heads, causal, past, mask):
    q, k, v = map(_matrix, (q, k, v))
    n, m, d, w = len(q), len(k), len(q[0]), len(v[0])
    if (m != len(v) or len(k[0]) != d or n*w > 65536 or n*m*(d+w) > 4194304
            or type(heads) is not int or heads <= 0 or d % heads or w % heads
            or type(causal) is not bool or type(past) is not int
            or not 0 <= past <= m or (past and not causal)):
        raise ValueError("invalid dimensions, work limit or options")
    if mask is not None:
        if (not isinstance(mask, (tuple, list)) or len(mask) != n or
                any(not isinstance(row, (tuple, list)) or len(row) != m or
                    any(type(x) is not bool for x in row) for row in mask)):
            raise ValueError("expected a query by key boolean mask")
    return q, k, v


def _rows(q, k, v, heads, causal, past, mask):
    d, w = len(q[0])//heads, len(v[0])//heads
    scale = 1.0/math.sqrt(d)
    for i, query in enumerate(q):
        keep = [j for j in range(len(k)) if (not causal or j <= i+past)
                and (mask is None or mask[i][j])]
        if not keep:
            continue
        for head in range(heads):
            a = range(head*d, (head+1)*d)
            b = range(head*w, (head+1)*w)
            logits = [scale*math.fsum(query[t]*k[j][t] for t in a) for j in keep]
            peak = max(logits)
            weights = [math.exp(s-peak) for s in logits]
            total = math.fsum(weights)
            yield i, a, b, scale, [(j, z/total) for j, z in zip(keep, weights)]


def _freeze(x):
    return tuple(map(tuple, x))


def forward(q, k, v, heads=1, causal=False, past=0, mask=None):
    """Return one concatenated value row per query. Empty rows produce zeros."""
    q, k, v = _prepare(q, k, v, heads, causal, past, mask)
    y = [[0.0]*len(v[0]) for _ in q]
    for i, _, b, _, p in _rows(q, k, v, heads, causal, past, mask):
        for t in b:
            y[i][t] = math.fsum(z*v[j][t] for j, z in p)
    return _freeze(y)


def backward(q, k, v, dy, heads=1, causal=False, past=0, mask=None):
    """Return gradients for q, k, v in order. Recompute probabilities per row."""
    q, k, v = _prepare(q, k, v, heads, causal, past, mask)
    dy = _matrix(dy)
    if len(dy) != len(q) or len(dy[0]) != len(v[0]):
        raise ValueError("invalid upstream shape")
    dq, dk, dv = ([[0.0]*len(x[0]) for _ in x] for x in (q, k, v))
    for i, a, b, scale, p in _rows(q, k, v, heads, causal, past, mask):
        pivot = max(p, key=lambda pair: pair[1])[0]
        dp = [math.fsum(dy[i][t]*(v[j][t]-v[pivot][t]) for t in b) for j, _ in p]
        mean = math.fsum(z*g for (_, z), g in zip(p, dp))
        for (j, z), g in zip(p, dp):
            ds = scale*z*(g-mean)
            for t in a:
                dq[i][t] += ds*(k[j][t]-k[pivot][t])
                dk[j][t] += ds*q[i][t]
            for t in b:
                dv[j][t] += z*dy[i][t]
    return _freeze(dq), _freeze(dk), _freeze(dv)
