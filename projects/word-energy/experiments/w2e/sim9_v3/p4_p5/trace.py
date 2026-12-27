"""python trace.py TAB K CHUNK [raw]: saves hub-count traces (reads, REP, N) uint8 and exact references. DEV-free: teacher pairs + tables only."""
import sys,time,json; t0=time.time(); from pathlib import Path; P=Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); S9=P/"experiments/w2e/sim9_v1"; sys.path[:0]=[str(S9)]; O=P/".tmp/tracks7/P5"
import sim,pool,numpy as np,jax,jax.numpy as jnp; from sim import rw,c,eng; from pool import F; from thrml.observers import AbstractObserver
TAB=dict(soft="soft_K1.25_J1.0_D96_p28M_s1",final="final_K1.25_J1.0_D96_p28M_s0",lut="../../sim9_v2/runs/lut_s1"); M=32; N,REP,GAP,RD=256,8,4,352
class Sum(AbstractObserver):
    which: tuple
    def __call__(self,program,free,clamped,carry,it): return None,sum(free[j].sum(0,dtype=jnp.uint8) for j in self.which)
def pairs(ch):
    f=O/f"pairs_{ch}.npy"
    if not f.exists():
        pl=np.load(S9/"runs/payload_final.npz"); T=sim.Teacher(pl["X"],pl["banned"],dict(sim.DEF,s=1.2)); 
        for q in (99,100,101,102): w,x,y,m=[a.ravel() for a in T.draw(1,q)]; i=np.random.default_rng(q).choice(np.flatnonzero(m),N,replace=False); np.save(O/f"pairs_{q}.npy",np.stack([w[i],x[i],y[i]]))
    return np.load(f)
def table(t): f=S9/"runs"/f"{TAB[t]}.npy"; i=json.loads(f.with_suffix(".json").read_text()); return sim.fields(np.load(f),i)
if __name__=="__main__":
    for a in sys.argv[1:]:
        t,K,ch=a.split(":"); K=float(K); f=O/f"tr_{t}_{K}_{ch}.npz"
        if f.exists(): continue
        if time.time()-t0>200: sys.exit(3)
        t1=time.time(); w,x,y=pairs(int(ch)); p=table(t); h,g=jnp.asarray(p[w]),jnp.asarray(p[x]); u=rw.log_R(h,g,c); PK=np.asarray(rw.marginals(u+rw.field_f(M,K),K).mean(1)); P1=np.asarray(rw.marginals(u+rw.field_f(M,1.25),1.25).mean(1)); H,Gg=jnp.tile(h,(REP,1)),jnp.tile(g,(REP,1))
        with eng.patched(True,True):
            def go(k): k,prog,st,keep,inv,n=pool.program(k,M,K,H,Gg); return F.sample_with_observation(k,prog,F.SamplingSchedule(GAP,RD,GAP),st,[],None,Sum(keep))[1]
            tr=np.asarray(jax.jit(go)(jax.random.key(int(ch)*1000+int(K*100)+{"soft":0,"final":500000,"lut":900000}[t])))
        np.savez_compressed(f,tr=tr.reshape(RD,REP,N),PK=PK,P1=P1,y=y); q=tr[RD//2:].mean(0).reshape(REP,N).mean(0)/M; print(a,f"max|field| {abs(p).max():.2f} sd P1 {P1.std():.3f} late mean-exact {(q-PK).mean():+.4f} rms {np.sqrt(((q-PK)**2).mean()):.4f} {time.time()-t1:.0f}s",flush=True)
