import json,time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import rw
HERE=Path(__file__).resolve().parent; out={}; rng=np.random.default_rng(1)
def tau_of(y):            # y: (samples, chains, M) in {0,1}
    z=y-y.mean((0,1)); v=(z*z).mean(); t=1.
    for l in range(1,len(y)//3):
        r=(z[l:]*z[:-l]).mean()/v
        if r<.03: break
        t+=2*r
    return float(t)
for M in (4,8,16):
    D=4*M; N=100; h=rng.normal(0,.8,(N,D)); g=.3*h+rng.normal(0,.7,(N,D)); h,g=(jnp.asarray(x,jnp.float32) for x in (h,g))
    u=rw.log_R(h,g)+rw.field_f(M,.5); ex=np.asarray(jax.grad(lambda u: rw.logZ(u,.5).sum())(u))
    y=np.asarray(jax.jit(lambda k: rw.draw(k,M,.5,h,g,None,200,600)[:,:,5*D:5*D+M])(jax.random.key(0)),float)
    res=dict(D=D,tau=tau_of(y))
    for W,S in ((16,32),(64,32),(64,128)):
        p=np.asarray(jax.jit(lambda k: rw.draw(k,M,.5,h,g,None,W,S)[:,:,5*D:5*D+M])(jax.random.key(5)),float).mean(0)
        a=ex-ex.mean(); res[f"w{W}s{S}"]=dict(slope=float((a*(p-p.mean())).sum()/(a*a).sum()),bias=float((p-ex).mean()),noise_rms=float(((p-ex)**2).mean()**.5),exact_spread=float(ex.std()))
    out[f"M{M}"]=res; print(res,flush=True)
(HERE/"check_tau.json").write_text(json.dumps(out,indent=1))
