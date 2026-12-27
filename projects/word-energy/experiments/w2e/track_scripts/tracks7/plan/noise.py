"""Real THRML hub counts: K=1.25 chain (512/8/128) against K=0 counts + host lookup, at equal reads and at equal sweeps. Teacher + saved DEV-free tables only."""
import sys,time; t0=time.time(); from pathlib import Path; P=Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); S9=P/"experiments/w2e/sim9_v1"; sys.path[:0]=[str(S9)]
import sim,lut,pool,numpy as np,jax,jax.numpy as jnp; from sim import rw,c,eng
tab=sys.argv[1]; N=int(sys.argv[2]); REP=int(sys.argv[3]); M=32
pl=np.load(S9/"runs/payload_final.npz"); T=sim.Teacher(pl["X"],pl["banned"],dict(sim.DEF,s=1.2)); w,x,y,m=T.draw(1,int(sys.argv[4]) if len(sys.argv)>4 else 100); w,x,y=[a.ravel()[m.ravel()][:200000] for a in(w,x,y)]; r=np.random.default_rng(0).choice(len(w),N,replace=False); w,x,y=w[r],x[r],y[r]
p=np.load(P/tab).astype(np.float32); h,g=jnp.asarray(p[w]),jnp.asarray(p[x]); f0,f1=lut.f0,lut.f1
u=rw.log_R(h,g,c); P1=np.asarray(rw.marginals(u+f1,1.25).mean(1)); p0=np.asarray(jax.nn.sigmoid(u+f0).mean(1)); L=lambda q:np.interp(np.log(q)-np.log1p(-q)-f0,lut.x,lut.gx); PL=L(p0)
ix=600; sl1=(lut.gx[ix+5]-lut.gx[ix-5])/(lut.x[ix+5]-lut.x[ix-5]); s0=1/(1+np.exp(-f0)); print(f"slope chain {sl1:.3f} (Var S = {32*sl1:.1f}), K=0 {s0*(1-s0):.3f} (Var S = {32*s0*(1-s0):.1f}); ratio {sl1/(s0*(1-s0)):.2f}")
print(f"pairs {N}; exact chain vs exact lookup corr {np.corrcoef(P1,PL)[0,1]:.4f} rms {np.sqrt(((P1-PL)**2).mean()):.4f}; sd P1 {P1.std():.3f}; setup {time.time()-t0:.0f}s",flush=True)
def rep(n,Q,ref):
    Q=np.array(Q); v=Q.var(0,ddof=1); b=Q.mean(0)-ref; e=np.sqrt(((Q-ref)**2).mean()); print(f"{n:34s} rms {e:.4f} noise sd {np.sqrt(v.mean()):.4f} mean bias {b.mean():+.4f} slope {np.polyfit(ref,Q.mean(0),1)[0]:.3f} corr one draw {np.mean([np.corrcoef(q,ref)[0,1] for q in Q]):.4f}  {time.time()-t0:.0f}s",flush=True)
with eng.patched(True,True):
    fc=jax.jit(lambda k:pool.hub_counts(k,h,g,1.25,8,512,128).sum(1)); Q=[np.asarray(fc(jax.random.key(i)))/(8*M) for i in range(REP)]; rep("chain THRML 1408 sweeps, 8 reads",Q,P1)
    for R in (8,32,175):
        f=jax.jit(lambda k,R=R:pool.hub_counts(k,h,g,0.,R,8,8).sum(1)); n=R*M; Q=[L(np.clip(np.asarray(f(jax.random.key(100+i)))/n,.5/n,1-.5/n)) for i in range(REP)]; rep(f"K=0 THRML + lookup, {8+(R-1)*8} sweeps, {R} reads",Q,PL)
