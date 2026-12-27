"""Exact enumeration on the PLACED graph (aux + relays, all fields): is E_free[s]-E_clamped(y=label)[s] == rw.own_grad?"""
import itertools, sys, jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np, chain as C, rw
c, L, K, M = 3, 2, 1., 2; D = M*c; names, E, w, col, _ = rw.graph(c, L, M, K); r = np.random.default_rng(0)
A = lambda n: np.array(list(itertools.product([-1., 1.], repeat=n)))
for sd in (.1, .5, 1.5):
    h, g = r.normal(0, sd, (2, 1, D)); f = np.asarray(rw.node_fields(c, L, M, K, jnp.asarray(h), jnp.asarray(g)))[0]
    # hubs+relay enumerated; each dimension's 5 spins enumerated given its hub
    hub = [i for i in range(len(names)) if i >= 5*D]; H = A(len(hub)); logw = (H*f[hub]).sum(1); hi = {q: j for j, q in enumerate(hub)}
    for (u, v), x in zip(E, w.astype(float)):
        if u in hi and v in hi: logw += x*H[:, hi[u]]*H[:, hi[v]]
    ms = np.zeros((len(H), 2*D))
    for d in range(D):
        ids = [d, D+d] + [2*D+3*d+k for k in range(3)]; at = {q: j for j, q in enumerate(ids)}; X = A(5); y = 5*D + d//c
        for yv in (-1., 1.):
            e = (X*f[ids]).sum(1)
            for (u, v), x in zip(E, w.astype(float)):
                if u in at and v in at: e = e + x*X[:, at[u]]*X[:, at[v]]
                elif u in at or v in at:
                    a = u if u in at else v; o = v if u in at else u; assert o == y; e = e + x*X[:, at[a]]*yv
            p = np.exp(e - e.max()); Z = p.sum(); sel = H[:, hi[y]] == yv; logw[sel] += np.log(Z) + e.max(); ms[sel, d] = (p @ X[:, 0])/Z; ms[sel, D+d] = (p @ X[:, 1])/Z
    P = np.exp(logw - logw.max()); P /= P.sum(); Y = H[:, :M]
    for lab in (0., 1.):
        cl = (Y == 2*lab-1).all(1); free = P @ ms; clamp = (P[cl]/P[cl].sum()) @ ms[cl]
        # mismatch-gated: E_free[ (y_b != label) * (s - E_clamped s) ]
        mis = np.repeat(Y != 2*lab-1, c, 1); gate = (P[:, None]*np.concatenate([mis, mis], 1)*(ms-clamp)).sum(0)
        ex = np.concatenate([np.asarray(q)[0] for q in rw.own_grad(K, c)(None, jnp.asarray(h), jnp.asarray(g), jnp.array([lab]))])
        print("sd", sd, "label", lab, "max|contrastive-own|", abs(free-clamp-ex).max(), "max|gated-own|", abs(gate-ex).max(), "max|own|", abs(ex).max())
