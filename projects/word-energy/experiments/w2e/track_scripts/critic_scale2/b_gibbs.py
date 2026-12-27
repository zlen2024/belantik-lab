"""Own vectorised two-colour Gibbs on rw.graph (same update order as rw.draw): warm-up bias of P and of the shared-error gradient. OLD DEV pairs."""
import sys, json, time
X="C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/experiments/w2e/sgns_scale_v1"
sys.path.insert(0,X)
import jax, jax.numpy as jnp, numpy as np, rw
z=np.load(X+"/../sgns_spin_v1/runs/data.npz"); c,L=4,3
def sim(K,D,N,R,emb):
    M=D//c; names,E,w,col,_=rw.graph(c,L,M,K); n=len(names); W=np.zeros((n,n),np.float32); W[E[:,0],E[:,1]]=w; W+=W.T; W=jnp.asarray(W)
    rng=np.random.default_rng(3); i=rng.integers(0,len(z["dev_pairs"]),N); a,x=z["dev_pairs"][i].T.copy(); neg=rng.random(N)<5/6; x[neg]=rng.choice(1000,neg.sum(),p=z["noise"])
    h,g=jnp.asarray(emb[0][a]),jnp.asarray(emb[1][x]); lab=(~neg).astype(float); f=rw.node_fields(c,L,M,K,h,g)
    hub=np.zeros(n,bool); hub[5*D:5*D+M]=True
    def chain(k,y,warm,S):
        def f1(k):
            k0,k=jax.random.split(k); s=2.*jax.random.bernoulli(k0,jax.nn.sigmoid(2*f))-1
            if y: s=jnp.where(hub,y*1.,s)
            def sweep(s,k):
                for p,kk in enumerate(jax.random.split(k)):
                    m=(col==p)&~(hub if y else np.zeros(n,bool)); s=jnp.where(m,2.*(jax.random.uniform(kk,s.shape)<jax.nn.sigmoid(2*(f+s@W)))-1,s)
                return s,s
            s,_=jax.lax.scan(lambda s,k:(sweep(s,k)[0],None),s,jax.random.split(k,warm)); k=jax.random.fold_in(k,1)
            def acc(cr,k): s,t=cr; s=sweep(s,k)[0]; return (s,t+s),s[:,5*D:5*D+M].mean(1)
            (_,t),tr=jax.lax.scan(acc,(s,jnp.zeros_like(s)),jax.random.split(k,S)); return t/S,tr
        return f1
    ex=np.asarray(rw.marginals(rw.log_R(h,g,c)+rw.field_f(M,K),K)).mean(1); ks=jax.random.split(jax.random.key(0),R)
    res=dict(K=K,D=D,N=N,R=R,exact_P_mean=float(ex.mean()),hub_init_P=float(jax.nn.sigmoid(2*f[0,5*D])))
    fr=jax.jit(chain(None,0,0,192)); T=np.stack([np.asarray(fr(k)[1]) for k in ks]); T=(T+1)/2  # R,192,N
    res["P_by_sweep"]={int(t):round(float(T[:,t-1].mean()),4) for t in (1,4,8,16,32,64,96,128,192)}
    for wu in (32,64,128):
        q=T[:,wu:wu+32].mean(1); m=q.mean(0); A=np.c_[np.ones(N),ex]; b=np.linalg.lstsq(A,m,rcond=None)[0]
        res[f"free{wu}_32"]=dict(bias=round(float((m-ex).mean()),4),se=round(float((q.mean(1)).std()/R**.5),4),slope_across_pairs=round(float(b[1]),3),intercept=round(float(b[0]),4),noise=round(float(q.std(0).mean()),4),bias_pos=round(float((m-ex)[lab==1].mean()),4),bias_neg=round(float((m-ex)[lab==0].mean()),4))
    mom=lambda y:np.mean([np.asarray(jit_[y](k)[0][:,:2*D]) for k in ks],0)
    jit_={y:jax.jit(chain(None,y,16,32)) for y in (1,-1)}
    on1=np.asarray(jit_[1](ks[0])[0][:,:2*D]); off1=np.asarray(jit_[-1](ks[0])[0][:,:2*D])
    dl=mom(1)-mom(-1); eh,eg=map(np.asarray,jax.vjp(lambda h,g:rw.log_R(h,g,c),h,g)[1](jnp.ones((N,M),h.dtype))); de=np.c_[eh,eg]
    res["moment_slope"]=round(float((dl*de).sum()/(de*de).sum()),4); res["moment_noise"]=round(float((on1-off1-de).std()),3)
    e=(ex-lab)[:,None]*de
    for wu in (32,64,128):
        q=(T[:,wu:wu+32].mean((0,1))-lab)[:,None]*dl; res[f"grad_slope_free{wu}"]=round(float((q*e).sum()/(e*e).sum()),4)
    print(json.dumps(res,indent=1),flush=True)
if __name__=="__main__":
    for D,lr,R in ((8,.4,60),(64,.2,12)):
        t=time.time(); sim(.5,D,500,R,np.load(X+f"/runs/arch_wheel_c4_K0.5_D{D}_lr{lr}.npy")); print(round(time.time()-t),"s",flush=True)
