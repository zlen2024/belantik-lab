"""Real words, everything read from spins: left half picks the valley, the valley is scored against right halves, all by counts.
python spinreal.py dev|test2 SEED [PICK SCORE]   (dev: rows trained exactly; test2: THRML-trained rows; without sweeps: exact expected counts)"""
import sys; av = sys.argv[1:]; sys.argv = ["rword.py", "none", "dev"]; from rword import *; sys.path.insert(0, str(W / "spin_read_v1")); import readout as ro
U_ = lambda x: (n(x) * .8 * 48 ** .5).astype(np.float32)
def run(part, sd, sw=None, on=1.):
    P = RP(part); E = table("reads", 1.25, sd); Gt = pool(E, P.ctx); mu = Gt.mean(0); f = lambda c: U_(pool(E, c) - mu); L_, Fr, R_ = f(P.Lf), f(P.Fr), f(P.Rt); I = P.ev; i = np.arange(len(I)); a, b = np.nonzero(P.same | np.eye(len(I), dtype=bool)); O = {}; key = jax.random.key(900 + sd); c = [0]
    def rd(A, B, x, y, q): c[0] += 1; return ro.exact(A, B, x, y) if sw is None else ro.sampled(jax.random.fold_in(key, c[0]), A, B, x, y, sw[q], on=on).astype(float)
    for kind, lab in (("rows", P.clusters(sd)), ("random", rnd(P, sd))):
        H2 = exact(job(P, tg(P, lab), sd), E, 1.25) if part == "dev" else np.load(RUN / f"rows_rword2_{kind}_K1.25_s{sd}.npy") * LSB; C = U_(P.cm(Gt, lab) - mu).reshape(-1, 48); Hr = U_(H2)
        pk = lambda g: (lambda x: (x[len(i):] > x[:len(i)]).astype(int))(rd(C, g, np.r_[2 * I, 2 * I + 1], np.r_[i, i], 0))
        for tag, g in (("", L_), ("|far", Fr)):
            k = pk(g); s = rd(Hr, R_, 2 * I[a] + k[a], b, 1); S = np.full((len(I), len(I)), np.nan); S[a, b] = s; dg = np.diag(S)[:, None]; u = np.nansum(((dg > S) + .5 * (dg == S)) * P.same, 1) / P.same.sum(1); O[kind + tag] = np.bincount(I, u, P.NP) / np.bincount(I, minlength=P.NP)
            if not tag: m = np.bincount(I, k, P.NP) / np.bincount(I, minlength=P.NP); O[kind + "|minority"] = np.minimum(m, 1 - m)
    s = rd(L_, R_, a, b, 1); S = np.full((len(I), len(I)), np.nan); S[a, b] = s; dg = np.diag(S)[:, None]; u = np.nansum(((dg > S) + .5 * (dg == S)) * P.same, 1) / P.same.sum(1); O["context only"] = np.bincount(I, u, P.NP) / np.bincount(I, minlength=P.NP); return O
if __name__ == "__main__":
    part, sd = av[0], int(av[1]); sw = tuple(map(int, av[2:4])) if len(av) > 3 else None; off = "off" in av; O = run(part, sd, sw, 0. if off else 1.); np.savez(RUN / f"spinreal_{part}_s{sd}_{'exact' if sw is None else 'off' if off else 'thrml'}.npz", **O); print(f"seed {sd} {'exact' if sw is None else sw}", {k: round(float(v.mean() if "min" not in k else np.mean(v >= .2)), 4) for k, v in O.items()}, f"{time.time() - t0:.0f}s", flush=True)
