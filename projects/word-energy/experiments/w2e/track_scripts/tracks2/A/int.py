"""THRML check of the increment-only rule: e = one hub sample - label (ternary), integer count difference of clamped phases, S_on=S_off=S."""
from lib import *; import time
for D, kind in ((24, "trained"), (24, "early"), (48, "trained")):
    N = 256; h, g, lab = pairs(kind, D, N); M = D//c; ex = np.concatenate(rw.own_grad(K, c)(None, h, g, lab), 1); P = np.asarray(rw.marginals(rw.log_R(h, g, c)+rw.field_f(M, K), K))
    for S, wf in ((128, 256), (32, 256), (8, 256), (128, 128), (128, 64)):
        def f(k):
            k = jax.random.split(k, 3); e = C.hub_probs(k[0], M, K, h, g, wf, 1)-lab[:, None]
            cnt = jnp.round((F.clamped_moments(k[1], h, g, True, 32, S)-F.clamped_moments(k[2], h, g, False, 0, S))*S); return e, cnt
        fj = jax.jit(f); sl, b, ns, nz, mx, ps = [], [], [], [], 0, []
        for a in range(24):
            e, cnt = map(np.asarray, fj(jax.random.key(a))); q = np.tile(np.repeat(e, c, 1), (1, 2))*cnt/S; sl.append((q*ex).sum()/(ex**2).sum()); ns.append(((q-ex)**2).mean()); nz.append((q != 0).mean()); mx = max(mx, abs(cnt).max()); p = e+np.asarray(lab)[:, None]; b.append((p-P).mean()); ps.append(((p-P.mean())*(P-P.mean())).sum()/((P-P.mean())**2).sum())
        se = lambda v: f"{np.mean(v):+.3f}±{np.std(v, ddof=1)/len(v)**.5:.3f}"
        print(f"D={D} {kind} S {S} warm_free {wf} sweeps {wf+1+32+2*S}: slope {se(sl)} P bias {se(b)} P slope {se(ps)} N/S {(np.mean(ns)/(ex**2).mean())**.5:.2f} nonzero increments {np.mean(nz):.3f} max|count| {mx:.0f}", flush=True)
