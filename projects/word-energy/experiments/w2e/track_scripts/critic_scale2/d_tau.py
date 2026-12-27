"""Per-coordinate variance inflation of the clamped moments (16 warm-up, 32 samples), at init-scale and trained embeddings, D=8. Then heteroscedastic surrogate."""
import a_train as A, jax, jax.numpy as jnp, numpy as np, rw, json, time
c,L,K,D,M=4,3,.5,8,2
names,E,w,col,_=rw.graph(c,L,M,K); n=len(names); W=np.zeros((n,n),np.float32); W[E[:,0],E[:,1]]=w; W=jnp.asarray(W+W.T); hub=np.arange(n); hub=(hub>=5*D)&(hub<5*D+M)
def mean_spins(k,h,g,y,warm,S):
    f=rw.node_fields(c,L,M,K,h,g); k0,k=jax.random.split(k); s=2.*jax.random.bernoulli(k0,jax.nn.sigmoid(2*f))-1
    if y: s=jnp.where(hub,y*1.,s)
    ms=[jnp.asarray((col==p)&~(hub if y else np.zeros(n,bool))) for p in (0,1)]
    def body(cr,k):
        s,t,i=cr; U=jax.random.uniform(k,s.shape)          # each spin is updated once per sweep, one uniform per spin
        for m in ms: s=jnp.where(m,2.*(U<jax.nn.sigmoid(2*(f+s@W)))-1,s)
        return (s,t+jnp.where(i>=warm,s,0),i+1),None
    return jax.lax.scan(body,(s,jnp.zeros_like(s),0),jax.random.split(k,warm+S))[0][1]/S
if __name__=="__main__":
    z=A.z; r=np.random.default_rng(3); i=r.integers(0,len(A.d),400); a,x=A.d[i].T
    tr=np.load(A.X+"/runs/arch_wheel_c4_K0.5_D8_lr0.4.npy"); T=float(np.tanh(rw.J)); fit={}
    for nm,emb in (("init",r.normal(0,.1,(2,1000,8)).astype(np.float32)),("trained",tr)):
        h,g=jnp.asarray(emb[0][a]),jnp.asarray(emb[1][x]); th,tg=np.tanh(h),np.tanh(g)
        for y,jj in ((1,T),(-1,0.)):
            m=np.concatenate([(th+jj*tg)/(1+jj*th*tg),(tg+jj*th)/(1+jj*th*tg)],1); fn=jax.jit(lambda k:mean_spins(k,h,g,y,16,32)[:,:2*D])
            Q=np.stack([np.asarray(fn(k)) for k in jax.random.split(jax.random.key(1),40)]); infl=float((((Q-m)**2).mean(0)).sum()*32/(1-m**2).sum()); fit[nm,y]=infl
            print(nm,"hub",y,"var inflation (tau)",round(infl,2),"noise rms",round(float(((Q-m)**2).mean()**.5),3),flush=True)
