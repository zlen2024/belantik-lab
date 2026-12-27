"""python meas.py D kind reps : bias, slope, noise/signal at equal sweeps (THRML)."""
from lib import *; import json, time
D, kind, R = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); N = 256; h, g, lab = pairs(kind, D, N); M = D//c
ex = np.concatenate(rw.own_grad(K, c)(None, h, g, lab), 1); P = np.asarray(rw.marginals(rw.log_R(h, g, c)+rw.field_f(M, K), K)); l = np.asarray(lab)[:, None]
pm = np.where(l > 0, 1-P, P); t0 = time.time(); neg = np.asarray(lab) < .5
print(f"## D={D} {kind} rms h {float((h**2).mean()**.5):.3f} rms grad {(ex**2).mean()**.5:.4f} mean P(mismatch) {pm.mean():.3f} neg {pm[neg].mean():.3f} pos {pm[~neg].mean():.3f}")
hn, gn = np.asarray(h), np.asarray(g); T1 = np.tanh(1.); th, tg = np.tanh(hn), np.tanh(gn); qq = 1+T1*th*tg
on, off = np.concatenate([(th+T1*tg)/qq, (tg+T1*th)/qq], 1), np.concatenate([th, tg], 1); W = lambda a: np.tile(np.repeat(a, c, 1), (1, 2)); PW, PMW = W(P), W(pm); mf = PW*on+(1-PW)*off; ml = np.where(l > 0, on, off); mn = np.where(l > 0, off, on)
HUB = (on-off)**2*PW*(1-PW); FREE, CL, GN, GL = 1-mf**2, 1-ml**2, PMW*(1-mn**2), PMW*(1-ml**2)
def rep(name, q, sweeps, reg=None):
    q = np.stack(q); s = (q*ex).sum((1, 2))/(ex**2).sum(); e = q-ex; se = lambda v: np.std(v, ddof=1)/len(v)**.5
    db = np.sign(ex)*e; b = db.mean((1, 2))/abs(ex).mean(); ns = lambda m: ((e[:, m]**2).mean()/(ex[m]**2).mean())**.5
    print(f"{name:34s} sweeps {sweeps:5d} slope {s.mean():.3f}±{se(s):.3f} relbias {b.mean():+.3f}±{se(b):.3f} N/S {ns(slice(None)):.3f} neg {ns(neg):.3f} pos {ns(~neg):.3f} | noise rms {(e**2).mean()**.5:.4f} signcorrect {(np.sign(q)==np.sign(ex)).mean():.3f}", flush=True)
    if reg: X = np.stack([r.ravel() for r in reg], 1)/S; co = np.linalg.lstsq(X, q.var(0, ddof=1).ravel(), rcond=None)[0]; print("     variance fit coefficients (tau):", co.round(2), flush=True)
S = 1024
f = jax.jit(C.sampled_own(K, **C.SCHED)); rep("product (current 1024/512/512)", [np.concatenate(f(jax.random.key(a), h, g, lab), 1) for a in range(R)], 2048)
for n, Son, Soff in ((1, 512, 256), (1, 128, 64), (2, 256, 128), (4, 256, 128)):
    def tern(k):
        k = jax.random.split(k, 2+n); e = sum(C.hub_probs(q, M, K, h, g, 256, 1) for q in k[2:])/n - lab[:, None]
        return jnp.tile(jnp.repeat(e, c, 1), (1, 2))*(F.clamped_moments(k[0], h, g, True, 32, Son)-F.clamped_moments(k[1], h, g, False, 0, Soff))
    t = jax.jit(tern); rep(f"sampled-hub gate n={n} {Son}/{Soff}", [np.asarray(t(jax.random.key(900+a))) for a in range(R)], n*257+32+Son+Soff)
cm = jax.jit(lambda k: jnp.where(lab[:, None] > .5, F.clamped_moments(k, h, g, True, 32, S), F.clamped_moments(jax.random.fold_in(k, 9), h, g, False, 0, S)))
for crn in (False, True):
    p = jax.jit(lambda k: phases(k, h, g, lab, 256, S, crn)); Q = [{k: np.asarray(v).T for k, v in p(jax.random.key(100+a)).items()} for a in range(R)]
    rep(f"contrastive crn={crn}", [2*(q["free"]-q["clamp"])/S for q in Q], 2*S, [FREE+CL, HUB])
    rep(f"gated paired crn={crn}", [2*q["gate"]/S for q in Q], 2*S, [GN+GL, HUB])
    if not crn:
        m = [np.asarray(cm(jax.random.key(500+a))) for a in range(R)]
        rep("contrastive, clamp by s-a/t-b", [2*q["free"]/S-1-x for q, x in zip(Q, m)], 2*S, [FREE, CL, HUB])
        G = lambda q: np.tile(np.repeat(np.where(l > 0, S-q["y"], q["y"]), c, 1), (1, 2))/S
        rep("gated - n_gate*mean clamp(s-a/t-b)", [2*q["gfree"]/S - G(q)*(1+x) for q, x in zip(Q, m)], 2*S, [GN, PMW*PMW*CL, HUB])
        yb = np.stack([q["y"]/S for q in Q]); print("  P(y) bias", round(float((yb-P).mean()), 4), "gadget clamped mean - direct clamped mean", round(float(np.mean([(2*q["clamp"]/S-1-x).mean() for q, x in zip(Q, m)])), 4))
print("sec", round(time.time()-t0))
