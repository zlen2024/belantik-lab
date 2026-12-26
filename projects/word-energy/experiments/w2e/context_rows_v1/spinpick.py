"""The spins read the match between sentence and each valley, and between valley and candidate; the host only adds counts and compares.
Pick: A_k = read(context row k, sentence field g); valley = 1 if A_1 - A_2 + b_w > 0. Score: read(row of that valley, candidate). read = b count - a count (spin_read_v1).
python spinpick.py dev SEED [PICK_SWEEPS SCORE_SWEEPS]"""
import sys; from core import *; sys.path.insert(0, str(W / "spin_read_v1")); import readout as ro
U_ = lambda x: (n(x) * .8 * 48 ** .5).astype(np.float32)
class SP:
    def __init__(s, part, sd, kind="rows"):
        import rowarms; s.P = P = Panel(part); s.E = E = table("reads", 1.25, sd); s.lab = lab = rowarms.labels(P, kind, sd); s.H2 = (np.load(RUN / f"rows_{part}_{kind}_K1.25_s{sd}.npy") * LSB).reshape(P.NP, 2, 48); mE = E.mean(0); Gt = pool(E, P.ctx); mu = Gt.mean(0); s.sd = sd
        s.C = U_((P.cm(Gt, lab) - mu)).reshape(-1, 48); s.Hr = U_(s.H2).reshape(-1, 48); s.T = U_(E - mE); s.g = lambda w: U_(pool(E, w) - mu); s.tr = lambda: U_(Gt - mu)
    def bias(s):                                                                 # label-free, once per word: minus the median of A_1 - A_2 over its own training sentences (at most 200)
        P = s.P; r = np.random.default_rng(17); q = r.permutation(len(P.pair)); o = np.argsort(P.pair[q], kind="stable"); q = q[o]; st = np.searchsorted(P.pair[q], np.arange(P.NP)); rk = np.arange(len(q)) - st[P.pair[q]]; q = q[rk < 200]; G = s.tr()[q]; w = P.pair[q]; i = np.arange(len(q)); d_ = ro.exact(s.C, G, 2 * w, i) - ro.exact(s.C, G, 2 * w + 1, i); return -np.array([np.median(d_[w == k]) for k in range(P.NP)])
    def pick(s, w, read, b): pid = s.P.pid; i = np.arange(len(pid)); G = s.g(w); a = read(s.C, G, np.r_[2 * pid, 2 * pid + 1], np.r_[i, i]); return a[:len(i)] - a[len(i):] + b[pid]
    def cands(s, k, read):
        pid, c = s.P.pid, s.P.cand; r = np.repeat((2 * pid + k)[:, None], 30, 1); u, inv = np.unique(r.ravel() * V + c.ravel(), return_inverse=True); return read(s.Hr, s.T, u // V, u % V)[inv.ravel()].reshape(-1, 30).astype(float), len(u)
def stats(P, S): return P.per(S)[P.has], P.pm(S[:, :20].argmax(1) < 10)[P.has]
if __name__ == "__main__":
    sd = int(sys.argv[2]); s = SP(sys.argv[1], sd); P = s.P; O = {}; b = s.bias(); ex = lambda A, B, i, j: ro.exact(A, B, i, j)
    for tag, bb in (("no bias", b * 0), ("median bias", b)):
        for wn, w in (("near", P.CW), ("shuffled", P.CW[P.P5[0]])): d_ = s.pick(w, ex, bb); S, nu = s.cands((d_ < 0).astype(int), ex); m, t = stats(P, S); print(f"seed {sd} exact {tag:12s} {wn:8s} M {m.mean():.3f} SENSE {m[:, 0].mean():.3f} true {t.mean():.3f}", flush=True); O[tag + wn] = d_
    if len(sys.argv) > 3:
        a, c = map(int, sys.argv[3:5]); key = jax.random.key(500 + sd); t = time.time(); rd = lambda q, sw: (lambda A, B, i, j: ro.sampled(jax.random.fold_in(key, q), A, B, i, j, sw)); d_ = s.pick(P.CW, lambda *z: rd(1, a)(*z) / a, b); t1 = time.time(); S, nu = s.cands((d_ < 0).astype(int), rd(2, c)); m, tr = stats(P, S)
        print(f"seed {sd} THRML pick {a} score {c}: M {m.mean():.3f} true {tr.mean():.3f} same pick as exact read {np.mean((d_ < 0) == (O['median biasnear'] < 0)):.3f} | pairs {2 * len(P.pid)} in {t1 - t:.0f}s, {nu} in {time.time() - t1:.0f}s")
