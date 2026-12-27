"""Heteroscedastic surrogate: spin-mean noise var=(1-m^2)*tau/S (tau 14 on, 3.7 off, measured), clipped to [-1,1]; P noise .19. D=8 K=.5 OLD DEV."""
import a_train as A,jax,jax.numpy as jnp,numpy as np,rw,json,sys
D=8;T=float(np.tanh(1.));F=rw.field_f(2,.5);lab=A.label;sc=jax.jit(lambda h,g:rw.readout(h,g,.5,4))
def run(lr,S,seed):
    w,x=A.data(seed);sP=.19*(32/S)**.5
    def step(p,q):
        w,x,lr,k=q;h,g=p[0][w],p[1][x];th,tg=jnp.tanh(h),jnp.tanh(g);k=jax.random.split(k,5)
        nz=lambda k,m,t:jnp.clip(m+jnp.sqrt((1-m*m)*min(t/S,1))*jax.random.normal(k,m.shape),-1,1)
        r=(rw.marginals(rw.log_R(h,g,4)+F,.5).mean(-1)+sP*jax.random.normal(k[0],(len(h),))-lab)[:,None]
        d=1+T*th*tg
        return (p[0].at[w].add(-lr*r*(nz(k[1],(th+T*tg)/d,14.)-nz(k[2],th,3.7))),p[1].at[x].add(-lr*r*(nz(k[3],(tg+T*th)/d,14.)-nz(k[4],tg,3.7)))),None
    p=tuple(jnp.asarray(v,jnp.float32) for v in np.random.default_rng([seed,1]).normal(0,.1,(2,1000,D)))
    p=jax.jit(lambda p:jax.lax.scan(step,p,(w,x,jnp.asarray(lr*(1-np.arange(A.steps)/A.steps).clip(1e-3),jnp.float32),jax.random.split(jax.random.key(seed),A.steps)))[0])(p);return A.auc(sc,p),float((p[0]**2).mean()**.5)
for S in (32,128,512):
    for lr in (.1,.2,.4):
        r=[run(lr,S,s) for s in (0,1)];print(json.dumps(dict(S=S,lr=lr,gain=[round(a,4) for a,_ in r],h_rms=round(r[0][1],3))),flush=True)
