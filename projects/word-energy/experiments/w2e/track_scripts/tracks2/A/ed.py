s=open("meas.py").read()
s=s.replace('def rep(name, q, sweeps):\n','''hn, gn = np.asarray(h), np.asarray(g); T1 = np.tanh(1.); th, tg = np.tanh(hn), np.tanh(gn); qq = 1+T1*th*tg
on, off = np.concatenate([(th+T1*tg)/qq, (tg+T1*th)/qq], 1), np.concatenate([th, tg], 1); W = lambda a: np.tile(np.repeat(a, c, 1), (1, 2)); PW, PMW = W(P), W(pm); mf = PW*on+(1-PW)*off; ml = np.where(l > 0, on, off); mn = np.where(l > 0, off, on)
HUB = (on-off)**2*PW*(1-PW); FREE, CL, GN, GL = 1-mf**2, 1-ml**2, PMW*(1-mn**2), PMW*(1-ml**2)
def rep(name, q, sweeps, reg=None):
''')
s=s.replace('''.mean():.3f}", flush=True)
S = 1024''','''.mean():.3f}", flush=True)
    if reg: X = np.stack([r.ravel() for r in reg], 1)/S; co = np.linalg.lstsq(X, q.var(0, ddof=1).ravel(), rcond=None)[0]; print("     variance fit coefficients (tau):", co.round(2), flush=True)
S = 1024''')
s=s.replace('for q in Q], 2*S)\n    rep(f"gated paired','for q in Q], 2*S, [FREE+CL, HUB])\n    rep(f"gated paired')
s=s.replace('[2*q["gate"]/S for q in Q], 2*S)','[2*q["gate"]/S for q in Q], 2*S, [GN+GL, HUB])')
s=s.replace('for q, x in zip(Q, m)], 2*S)\n        G','for q, x in zip(Q, m)], 2*S, [FREE, CL, HUB])\n        G')
s=s.replace('for q, x in zip(Q, m)], 2*S)\n        yb','for q, x in zip(Q, m)], 2*S, [GN, PMW*PMW*CL, HUB])\n        yb')
s=s.replace('cm = jax.jit','''for n, Son, Soff in ((1, 512, 256), (1, 128, 64), (2, 256, 128), (4, 256, 128)):
    def tern(k):
        k = jax.random.split(k, 2+n); e = sum(C.hub_probs(q, M, K, h, g, 256, 1) for q in k[2:])/n - lab[:, None]
        return jnp.tile(jnp.repeat(e, c, 1), (1, 2))*(F.clamped_moments(k[0], h, g, True, 32, Son)-F.clamped_moments(k[1], h, g, False, 0, Soff))
    t = jax.jit(tern); rep(f"sampled-hub gate n={n} {Son}/{Soff}", [np.asarray(t(jax.random.key(900+a))) for a in range(R)], n*257+32+Son+Soff)
cm = jax.jit''')
open("meas.py","w").write(s)
