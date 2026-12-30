"""Shared deterministic fixtures for both native builds and Python."""
from pathlib import Path
import math
import random
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
import dotattention as da

if not __debug__:
    raise RuntimeError("run tests with assertions enabled")
rng = random.Random(37476)
fixtures, expected = [], []
checks = 0


def flat(*args):
    return [x for a in args for row in a for x in row]


def compare(xs, ys, tol=3e-12):
    assert len(xs) == len(ys)
    for i, (x, y) in enumerate(zip(xs, ys)):
        if not math.isclose(x, y, rel_tol=tol, abs_tol=tol):
            raise AssertionError((i, x, y))


def case(q,k,v,u,h=1,causal=False,past=0,mask=None,finite=False):
    global checks
    opts = (h, causal, past, mask)
    y = da.forward(q,k,v,*opts)
    g = da.backward(q,k,v,u,*opts)
    dims = [len(q),len(k),len(q[0]),len(v[0]),h,int(causal),past,int(mask is not None)]
    payload = dims + flat(q,k,v,u) + ([] if mask is None else list(map(int,flat(mask))))
    fixtures.append(" ".join(map(str,payload)))
    expected.append(flat(y,*g))
    if finite:
        def loss():
            return math.fsum(a*b for a,b in zip(flat(da.forward(q,k,v,*opts)),flat(u)))
        for x,dx in zip((q,k,v),g):
            for i,row in enumerate(x):
                for j,old in enumerate(row):
                    row[j] = old+1e-5
                    plus = loss()
                    row[j] = old-1e-5
                    minus = loss()
                    row[j] = old
                    compare([dx[i][j]],[(plus-minus)/2e-5],2e-8)
                    checks += 1
    return y,g


def matrix(n,d):
    return [[rng.randrange(-16,17)/8 for _ in range(d)] for _ in range(n)]


x = [[1.]]
for bad in ([], [[]], [[0],[1,2]], [[True]], [[float("inf")]], [[float("nan")]],
            [[1e61]], [[1]*65537], [[1]]*65537):
    try:
        da.forward(bad,x,x)
        raise AssertionError(bad)
    except ValueError:
        pass
for opts in (dict(heads=True),dict(heads=0),dict(heads=2),dict(past=1),dict(causal=1),
             dict(mask=[[1]]),dict(mask=[]),dict(mask=[[True,True]]),dict(causal=True,past=2)):
    try:
        da.forward(x,x,x,**opts)
        raise AssertionError(opts)
    except ValueError:
        pass
for call in (lambda: da.forward(x, x*2, x), lambda: da.backward(x,x,x,[[]]),
             lambda: da.forward(x*2048, x*2048, x*2048)):
    try:
        call()
        raise AssertionError("bad shape accepted")
    except ValueError:
        pass

# Exact oracles include tied logits, an empty support and extreme logit gaps.
assert case([[0]], [[2],[3]], [[1],[5]], x)[0] == ((3.,),)
assert case([[1e60]], [[1e60],[-1e60]], [[1],[5]], x)[0] == ((1.,),)
y,g = case([[1e60]], [[1e60]], [[5]], x, mask=[[False]])
assert not any(flat(y,*g))
assert case([[1,-1]], [[10,10],[-10,-10]], [[1,2],[3,4]], [[1,1]],2)[0][0][1] > 3.99

# Constant values, cancelling products and repeated keys must remain stable.
_,g = case([[1e60]],[[0.]]*10,[[1e60]]*10,x)
assert not any(flat(g[0],g[1]))
y,g = case([[1e16,1,-1e16]],[[1,1,1],[0,0,0]],[[1],[0]],x)
compare(flat(y),[1/(1+math.exp(-1/math.sqrt(3)))])
_,g = case([[1]],[[1e60]]*10,[[i] for i in range(10)],x)
assert g[0][0][0] == 0.0

# Vary the future suffix while observing an earlier prefix and its adjoints.
q,k,v = (matrix(9,8) for _ in range(3))
u = matrix(4,8)+[[0.]*8]*5
y,g = case(q,k,v,u,4,True)
z,t = case(q,k[:4]+matrix(5,8),v[:4]+matrix(5,8),u,4,True)
assert y[:4] == z[:4] and g == t and not any(flat(g[1][4:],g[2][4:]))
assert case(q[3:4],k,v,u[3:4],4,True,3)[0][0] == y[3]
for r in range(512):
    n,m,h = rng.randint(1,7),rng.randint(1,8),rng.randint(1,3)
    d,w = rng.randint(1,4)*h,rng.randint(1,3)*h
    causal = bool(r%2)
    past = rng.randrange(m) if causal else 0
    mask = [[rng.random()<0.68 for j in range(m)] for i in range(n)] if r%3 else None
    case(matrix(n,d),matrix(m,d),matrix(m,w),matrix(n,w),h,causal,past,mask,r<32)

# Hit the operation cap exactly and exercise both input and output size limits.
case(matrix(256,32),matrix(256,32),matrix(256,32),matrix(256,32),8,True)
case(matrix(1024,64),matrix(1,64),matrix(1,64),matrix(1024,64),2)
payload = "\n".join(fixtures)+"\n"
assert len(sys.argv) == 3
for exe in sys.argv[1:]:
    lines = subprocess.check_output([exe], input=payload, text=True, timeout=90).splitlines()
    assert len(lines) == len(expected)
    for line,ref in zip(lines,expected):
        compare(list(map(float,line.split())),ref)
print("PASS",len(expected),"fixtures,",sum(map(len,expected)),
      "output and gradient values per native backend vs Python,",checks,
      "Python finite differences. Mask, causal isolation, boundary and rejection tests passed.")
