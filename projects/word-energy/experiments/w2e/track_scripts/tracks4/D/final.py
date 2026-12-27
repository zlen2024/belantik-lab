"""Hand-split ORACLE reference on this panel, and paired differences between the headline arms."""
from rivals import *
mask = np.repeat(np.arange(16) < 8, 3); gE = pool(E, CW); JE = jnp.asarray(E[Cd]); g = pool(E0, CW); mu = pool(E0, ctx).mean(0); c = n(E0[Cd]); sc = lambda v: per(np.einsum("nd,nkd->nk", v, c))
run = lambda F, w, x, K: np.asarray(F(jnp.asarray(w[:, None]), jnp.asarray(x[:, None]), jnp.asarray(w[:, None]), JE, K)); w = np.where(mask, E[PA], E[PB])[pid]; w0 = np.where(mask, E0[PA], E0[PB])[pid]
for nm, F, K in (("ladder K=1.25", LF, 1.25), ("shared hub K=0", SF, 0.), ("ladder K=0", LF, 0.)): out(f"ORACLE hand split: {nm}", {x: per(run(F, w, x * gE, K)) for x in (1, 2, 3, 5)})
out("ORACLE hand split: add context", {l: sc(n(w0) + l * n(g)) for l in LAM}); a = np.stack([(n(w0 * mk) * n((g - mu) * mk)).sum(-1) for mk in (mask, ~mask)], 1); out("ORACLE hand split: host gate two blocks", {be: sc(soft(a, be) * w0 * mask + (1 - soft(a, be)) * w0 * ~mask) for be in BE})
mo = (E[PA] + E[PB])[pid] / 2; out("averaged row (no split): ladder K=1.25", {x: per(run(LF, mo, x * gE, 1.25)) for x in (1, 2, 3, 5)})
A = dict(RES)
for f in H.glob("res_*.npz"): A.update({k: v for k, v in np.load(f).items()})
def df(a_, b_): x = A[a_] - A[b_]; y = x[:, :2].mean(1); q_, t = ci(y), ci(x[:, 0]); print(f"{a_}  MINUS  {b_}\n      M {y[has].mean():+.3f} [{q_[0]:+.3f},{q_[1]:+.3f}]  SENSE {x[has, 0].mean():+.3f} [{t[0]:+.3f},{t[1]:+.3f}]")
for c2 in ("pca48", "pca200"):
    for m in ("fitted", "fitted + given mean"):
        b = f"blocks {m}, {c2}: "; L_ = b + "ladder K=1.25"
        for z_ in (b + "one row, add context", b + "shared hub K=0", b + "host gate two blocks", b + "ladder K=1.25, context SHUFFLED", "spin: add context, given mean field", "spin: add context, occurrences only", "pca48: add context, given mean field", f"spin: 2 proto {m}, soft, clusters {c2}", f"pca48: 2 proto {m}, soft, clusters {c2}"): L_ in A and z_ in A and df(L_, z_)
for m in ("fitted", "fitted + given mean"): df(f"pca48: 2 proto {m}, soft, clusters pca200", "pca48: add context, given mean field"); df(f"pca48: 2 proto {m}, soft, clusters pca48", "ORACLE hand split: ladder K=1.25")
np.savez(H / "all.npz", **A)
