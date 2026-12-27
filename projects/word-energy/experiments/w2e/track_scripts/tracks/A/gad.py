"""Exact search for a faster y-controlled switch: n auxiliaries per dimension (each wired only to s, t, y; two colours), marginal on (s,t,y)
forced to exp(J (1+y)/2 s t). Minimises the exact integrated autocorrelation time of the hub for c=2 dimensions, verifies c=4 and the marginal."""
import sys, itertools, json, time
import numpy as np
from scipy.optimize import minimize
J = 1.; n = int(sys.argv[1]); secs = float(sys.argv[2]); seed = int(sys.argv[3])
sp = lambda k: np.array(list(itertools.product([-1, 1], repeat=k)), float); S3 = sp(3); lc = lambda x: np.logaddexp(x, -x); sg = lambda x: 1 / (1 + np.exp(-2 * x))
F = np.stack([S3[:, 0], S3[:, 1], S3[:, 2], S3[:, 0] * S3[:, 1], S3[:, 0] * S3[:, 2], S3[:, 1] * S3[:, 2], S3.prod(1)], 1); tgt = np.array([0, 0, 0, J / 2, 0, 0, J / 2])
def split(p): W = p[:4 * n].reshape(n, 4); return W, p[4 * n:]            # W: (s,t,y,field); then fields of s, t, y
def coef(p): W, o = split(p); L = lc(S3 @ W[:, :3].T + W[:, 3]).sum(1) + S3 @ o; return F.T @ L / 8 - tgt
def tau(p, h, g, fy):          # h,g: (c,), fy: field of the hub in the target model
    W, o = split(p); c = len(h); X = sp(2 * c + 1); y = X[:, -1]; A = sp(n * c).reshape(-1, c, n); LA = np.zeros((len(X), len(A))); hd = np.full(len(A), fy + c * o[2]); LX = np.zeros((len(A), len(X)))
    for d in range(c):
        fa = X[:, 2 * d:2 * d + 2] @ W[:, :2].T + y[:, None] * W[:, 2] + W[:, 3]; LA += -np.logaddexp(0, -2 * fa[:, None, :] * A[None, :, d]).sum(2)
        for j, f in ((0, h[d]), (1, g[d])): LX += -np.logaddexp(0, -2 * (f + o[j] + A[:, d] @ W[:, j])[:, None] * X[:, 2 * d + j])
        hd += A[:, d] @ W[:, 2]
    LX += -np.logaddexp(0, -2 * hd[:, None] * y); T = np.exp(LA) @ np.exp(LX); m = len(X)
    pi = np.linalg.solve(np.vstack([(T.T - np.eye(m))[:-1], np.ones(m)]), np.r_[np.zeros(m - 1), 1.]); f = y - pi @ y; v = pi @ f ** 2
    return (2 * (pi * f) @ np.linalg.solve(np.eye(m) - T + pi[None].repeat(m, 0), f) - v) / v, (1 + pi @ y) / 2
def fields(c, k, sd, s=0):     # target P(y=+) = 1/6 without evidence
    r = np.random.default_rng(s); return [(r.normal(0, sd, c), r.normal(0, sd, c), .5 * np.log(1 / 5) - c * .5 * np.log(np.cosh(J))) for _ in range(k)]
FT = fields(2, 3, .7)
def obj(p): return np.log(np.mean([tau(p, *f)[0] for f in FT]))
import rw; Q = rw.Q
cur = np.array([Q['al'], Q['al'], Q['ay'], Q['a0'], Q['al'], Q['al'], -Q['ay'], -Q['a0'], Q['e'], -Q['e'], 0, 0] + [0.] * 4 * (n - 3) + [0, 0, Q['yb']])
print('kini: ralat marginal', np.abs(coef(cur)).max(), 'tau c=2', round(np.exp(obj(cur)), 2), flush=True)
def report(p, tag):
    t4 = [tau(p, *f) for f in fields(4, 3, .7, 1)] if n <= 3 else [(np.nan, 0)]
    print(json.dumps(dict(tag=tag, n=n, err=float(np.abs(coef(p)).max()), tau_c2=round(float(np.exp(obj(p))), 2), tau_c4=round(float(np.mean([a for a, _ in t4])), 2), maxW=round(float(np.abs(p).max()), 2), p=[round(float(x), 4) for x in p])), flush=True)
report(cur, 'kini'); r = np.random.default_rng(seed); end = time.time() + secs; best = (1e9, None); k = 0; B = [(-3.5, 3.5)] * len(cur)
while time.time() < end:
    x0 = cur + r.normal(0, .25, len(cur)) if k % 2 == 0 else r.normal(0, 1.2, len(cur)); k += 1
    q = minimize(lambda p: (coef(p) ** 2).sum(), x0, method='SLSQP', bounds=B, options=dict(maxiter=200)); 
    if q.fun > 1e-6: continue
    try: q = minimize(obj, q.x, method='SLSQP', bounds=B, constraints=dict(type='eq', fun=coef), options=dict(maxiter=60, ftol=1e-4))
    except Exception as e: continue
    if np.abs(coef(q.x)).max() < 1e-5 and q.fun < best[0]: best = (q.fun, q.x); print(k, round(np.exp(q.fun), 2), round(end - time.time()), flush=True)
if best[1] is not None: report(best[1], 'terbaik')
