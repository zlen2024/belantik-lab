"""S-A: python spinA.py SEED"""
import sys; sd = int(sys.argv[1]); from spinpick import *; s = SP("test", sd); P = s.P; key = jax.random.key(1500 + sd); c = [0]
def rd(sw):
    def f(A, B, i, j): c[0] += 1; return ro.sampled(jax.random.fold_in(key, c[0]), A, B, i, j, sw)
    return f
O = {}
for t, w in (("near", P.CW), ("shuffled", P.CW[P.P5[0]])): d_ = s.pick(w, rd(1024), np.zeros(P.NP)); S, nu = s.cands((d_ < 0).astype(int), rd(256)); m, tr = stats(P, S); O[t] = tr; O[t + "|M"] = m.mean(1); print(f"seed {sd} {t} true {tr.mean():.4f} M {m.mean():.4f} {time.time() - t0:.0f}s", flush=True)
z = np.load(RUN / f"eval_test_s{sd}.npz"); O["formula"] = z["valley sampled K1.25|true"][z["has"]]; np.savez(RUN / f"spinA_s{sd}.npz", **O)
