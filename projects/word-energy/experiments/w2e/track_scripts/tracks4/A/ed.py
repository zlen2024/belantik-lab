p="lib.py"; t=open(p,encoding="utf8").read()
a=t.index("def rR(h,g)"); b=t.index("FAST={")
t=t[:a]+'''from functools import partial
def fb(u,K,f):   # u (M,...) log R; returns log Z and hub marginals P(y=+1): exact version of the THRML hub counts
    e=float(np.exp(-2*K)); w=jnp.exp(u+f); M=len(u)
    def fw(c,x): a,b=c; n=(a+e*b,(e*a+b)*x); return n,n
    def bw(c,x): a,b=c; n=(a+e*b*x,e*a+b*x); return n,n
    i=(jnp.ones_like(w[0]),w[0]); (za,zb),(A,B)=jax.lax.scan(fw,i,w[1:]); A=jnp.concatenate([i[0][None],A]); B=jnp.concatenate([i[1][None],B])
    j=(jnp.ones_like(w[0]),jnp.ones_like(w[0])); _,(a,b)=jax.lax.scan(bw,j,w[1:],reverse=True); a=jnp.concatenate([a,j[0][None]]); b=jnp.concatenate([b,j[1][None]]); z=za+zb
    return jnp.log(z),B*b/z
@partial(jax.custom_vjp,nondiff_argnums=(1,2))
def lz(u,K,f): return fb(u,K,f)[0]
lz.defvjp(lambda u,K,f:fb(u,K,f),lambda K,f,m,ct:(m*ct,))
def lR(h,tg): x=jnp.log1p(TJ*jnp.tanh(h)*tg); return jnp.moveaxis(x.reshape(*x.shape[:-1],x.shape[-1]//3,3).sum(-1),-1,0)
def D_lad(h,g,vs,K):  # log Z with v; the no-v term is dropped (it cancels between v+ and v-)
    a=lR(h,jnp.tanh(g)); return [lz(jnp.stack([a,lR(h,jnp.tanh(v))],1).reshape(32,*a.shape[1:]),K,fL[K]) for v in vs]
def D_sh(h,g,vs,K):
    a=lR(h,jnp.tanh(g)); return [lz(a+lR(h,jnp.tanh(v)),K,fS[K]) for v in vs]
'''+t[b:]
open(p,"w",encoding="utf8").write(t)
