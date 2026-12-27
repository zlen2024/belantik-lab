"""Exact hub marginals for several hub graphs. topo string, e.g. chain:1 | skip:.6,.4 | ladder:.7,.7 | grid4:.5 | tree3:1 | rigid | w2v."""
import sys, itertools; sys.path[:0]=["."]
import chain as C, rw, jax, jax.numpy as jnp, numpy as np
c=3
def parse(t):
    n,_,k=t.partition(":"); return n,[float(x) for x in k.split(",")] if k else []
def edges(t,M):
    """hub-hub links (i,j,K)."""
    n,k=parse(t); E=[]
    if n=="chain": E=[(i,i+1,k[0]) for i in range(M-1)]
    elif n=="skip": E=[(i,i+1,k[0]) for i in range(M-1)]+[(i,i+2,k[1]) for i in range(M-2)]
    elif n=="ladder" or n[:4]=="grid":
        W=2 if n=="ladder" else int(n[4:]); kr=k[0]; kg=k[-1]
        E=[(i,i+W,kr) for i in range(M-W)]+[(i,i+1,kg) for i in range(M-1) if i%W!=W-1]
    elif n[:4]=="tree": q=int(n[4:]); E=[((i-1)//q,i,k[0]) for i in range(1,M)]
    return E
def width(t):
    n=parse(t)[0]; return {"chain":1,"skip":2,"ladder":2}.get(n) or int(n[4:])
def marg_fn(t,M):
    n,k=parse(t)
    if n=="rigid": return lambda u: jnp.repeat(jax.nn.sigmoid(u.sum(-1,keepdims=True)),M,-1)
    if n[:4]=="tree":
        q=int(n[4:]); T=np.tanh(k[0]); lev=[(0,1)]
        while lev[-1][1]<M: a,b=lev[-1]; lev.append((b,min(M,a*q+1+(b-a)*q)))
        msg=lambda x:2*jnp.arctanh(T*jnp.tanh(x/2))
        def f(u):
            th=u; up={}
            for a,b in lev[:0:-1]:
                m=msg(th[...,a:b]); up[a]=m; th=th.at[...,(np.arange(a,b)-1)//q].add(m)
            for a,b in lev[1:]:
                th=th.at[...,a:b].add(msg(th[...,(np.arange(a,b)-1)//q]-up[a]))
            return jax.nn.sigmoid(th)
        return f
    W=width(t); assert M%W==0; S=np.array(list(itertools.product((-1.,1.),repeat=W))); m=M//W
    A=np.zeros(len(S)); B=np.zeros((len(S),)*2)
    for i,j,K in edges(t,3*W):
        if i//W==1 and j//W==1: A+=K*S[:,i%W]*S[:,j%W]
        if i//W==1 and j//W==2: B+=K*S[:,i%W][:,None]*S[:,j%W][None]
    A=jnp.asarray(np.exp(A-A.max()),jnp.float32); B=jnp.asarray(np.exp(B-B.max()),jnp.float32); up=jnp.asarray(S>0,jnp.float32)
    def f(u):
        sh=u.shape; u=u.reshape(-1,m,W).transpose(1,0,2); l=u@up.T; w=jnp.exp(l-l.max(-1,keepdims=True))*A
        nz=lambda x:x/x.sum(-1,keepdims=True)
        fw=lambda a,w:(lambda x:(x,x))(nz((a@B)*w)); a0=nz(w[0]); _,a=jax.lax.scan(fw,a0,w[1:]); a=jnp.concatenate([a0[None],a])
        bk=lambda b,w:(lambda x:(x,x))(nz((b*w)@B.T)); b0=jnp.ones_like(a0); _,b=jax.lax.scan(bk,b0,w[1:],reverse=True); b=jnp.concatenate([b,b0[None]])
        return (nz(a*b)@up).transpose(1,0,2).reshape(sh)
    return f
def base_f(t,M):
    if parse(t)[0]=="rigid": return -float(np.log(5))/M
    g=jax.jit(marg_fn(t,M)); lo,hi=-10.,3.
    for _ in range(45):
        x=(lo+hi)/2; p=float(g(jnp.full((1,M),x,jnp.float32)).mean()); lo,hi=(x,hi) if p<1/6 else (lo,x)
    return (lo+hi)/2
TJ=float(np.tanh(1.))
def score_all(e,t):
    """V x V scores: (mean hub P, sum log R) or dot product."""
    if t=="w2v": s=np.asarray(jnp.asarray(e[0])@jnp.asarray(e[1]).T); return s,s
    D=e.shape[-1]; M=D//c; mf=marg_fn(t,M); fl=base_f(t,M); th,tg=jnp.tanh(jnp.asarray(e[0])),jnp.tanh(jnp.asarray(e[1]))
    @jax.jit
    def g(a):
        u=jnp.log1p(TJ*a[None]*tg).reshape(-1,M,c).sum(-1); return mf(u+fl).mean(-1),u.sum(-1)
    r=[g(th[i]) for i in range(len(th))]; return tuple(np.stack([np.asarray(q[k]) for q in r]) for k in (0,1))
_o=None
def dev():
    global _o
    if _o is None: o=np.load("../sgns_spin_v1/runs/data.npz"); _o=(o["dev_pairs"],o["dev_neg"],o["noise"])
    return _o
def gain(S):
    d,n,_=dev(); s=S[d[:,0],d[:,1]]; return float(np.mean([((s>q)+.5*(s==q)).mean() for q in (S[d[:,0],n[:,k]] for k in range(n.shape[1]))]))-.5
def pairs(N,seed=3):
    d,_,noise=dev(); r=np.random.default_rng(seed); w,x=d[r.integers(0,len(d),N)].T.copy(); neg=r.random(N)<5/6; x[neg]=r.choice(1000,neg.sum(),p=noise); return w,x,~neg
