import numpy as np,json,sys; from pathlib import Path; P=Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); sys.path[:0]=[str(P/"experiments/w2e/sim9_v1")]; O=P/".tmp/tracks7/P5"
import lut,jax.numpy as jnp; from sim import rw
M,GAP=32,4; Ks=(0.,.5,.75,1.,1.25); x=np.linspace(-9,9,1801); G={K:np.asarray(rw.marginals(jnp.tile(jnp.asarray(x,jnp.float32)[:,None],(1,M))+rw.field_f(M,K),K).mean(1),float) for K in Ks}
lo=lambda p:np.log(p/(1-p))
def L(K,p): return p if K==1.25 else np.interp(lo(p),lo(G[K]),G[1.25])
def met(z,K,idx):
    n=len(idx)*M; q=z["tr"][idx].astype(float).mean(0)/M; q=np.clip(q,.5/n,1-.5/n); ref=L(K,z["PK"]); Q=L(K,q)
    sd=np.sqrt(Q.var(0,ddof=1).mean()); m=Q.mean(0); sl=np.polyfit(ref,m,1)[0]; rm=np.sqrt(((Q-ref)**2).mean()); r1=np.sqrt(((Q-z["P1"])**2).mean())
    b=np.polyfit(q.mean(0),z["P1"],1)[0]; lin=np.sqrt(q.var(0,ddof=1).mean())*abs(b)          # linear calibration to the K=1.25 scale
    return dict(eq=sd/sl,rms=rm,rms1=r1,bias=(m-ref).mean(),absb=np.sqrt(max(((m-ref)**2).mean()-sd**2/len(Q),0)),slope=sl,lin=lin,raw=np.sqrt(q.var(0,ddof=1).mean()),corr=np.mean([np.corrcoef(a,ref)[0,1] for a in Q]))
sel=lambda B,W:np.arange(W//GAP-1,B//GAP)                                                  # read i happens at sweep 4(i+1)
WS={256:(4,8,16,32,64,96,128,160,192),1408:(4,8,16,32,64,128,192,256,384,512,768)}
if __name__=="__main__":
    print("resting slope x32 (variance of the count):",{K:round(32*float((G[K][905]-G[K][895])/(x[905]-x[895])),1) for K in Ks}); out={}
    for t in sys.argv[1:] or ("soft","final"):
        Z={(K,q):np.load(O/f"tr_{t}_{K}_{q}.npz") for K in Ks for q in (99,100,101,102)}; Z={k:{a:v[a] for a in v} for k,v in Z.items()}
        for B in (256,1408):
            print(f"\n== {t}, {B} sweeps, reads every 4 | eq = equivalent noise on tests 100,101,102")
            for K in Ks:
                W=min(WS[B],key=lambda W:met(Z[K,99],K,sel(B,W))["rms"]); H=min(WS[B],key=lambda W:np.mean([met(Z[K,q],K,sel(B,W))["eq"] for q in (100,101,102)])); r=[met(Z[K,q],K,sel(B,W)) for q in (100,101,102)]; h=[met(Z[K,q],K,sel(B,H))["eq"] for q in (100,101,102)]; out[t,B,K]=(r,h); r0,h0=out[t,B,0.]
                a=lambda n,r=r:np.mean([v[n] for v in r]); print(f"K {K:4} burn {W:4} reads {len(sel(B,W)):3} eq",*[f"{v['eq']:.4f}" for v in r],"ratio",*[f"{v['eq']/u['eq']:.2f}" for v,u in zip(r,r0)],f"| rms {a('rms'):.4f} bias {a('bias'):+.4f} pairbias {a('absb'):.4f} slope {a('slope'):.3f} corr {a('corr'):.4f} | lin ratio {a('lin')/a('lin',r0):.2f} rms ratio {a('rms')/a('rms',r0):.2f} | hindsight burn {H} ratio {np.mean(h)/np.mean(h0):.2f}")
        print(f"-- {t}: per read, 8 reads; (burn, gap)")
        for nm,sch in (("256 sweeps",{0.:(32,32),.5:(32,32),.75:(32,32),1.:(32,32),1.25:(32,32)}),("1408 sweeps",{0.:(512,128),.5:(512,128),.75:(512,128),1.:(512,128),1.25:(512,128)}),("own shortest",{0.:(8,8),1.25:(512,128)})):
            b=None
            for K,(w,g) in sch.items():
                i=(w+g*np.arange(8))//GAP-1; r=[met(Z[K,q],K,i) for q in (100,101,102)]; b=b or r; print(f"{nm:12} K {K:4} ({w},{g}) eq {np.mean([v['eq'] for v in r]):.4f} ratio",*[f"{v['eq']/u['eq']:.2f}" for v,u in zip(r,b)],f"rms {np.mean([v['rms'] for v in r]):.4f} bias {np.mean([v['bias'] for v in r]):+.4f}")
        print(f"-- {t}: sweeps K=0 (burn 8, gap 4) needs to equal the chain's best rms at 1408 sweeps; K=0 read every 8 instead of 4")
        c=np.mean([v["rms"] for v in out[t,1408,1.25][0]]); f=lambda B,st=1:np.mean([met(Z[0.,q],0.,sel(B,8)[::st])["rms"] for q in (100,101,102)]); print("chain rms",round(c,4),{B:round(f(B),4) for B in (64,128,256,384,512,768,1024,1408)},"| gap 8:",{B:round(f(B,2),4) for B in (256,1408)})
        v=Z[1.25,100]["tr"].astype(float)[128:]; 
        for K in Ks:
            y=np.concatenate([Z[K,q]["tr"][100:].astype(float) for q in (100,101,102)],2); y=y-y.mean((0,1)); v0=(y*y).mean(); ac=[(y[:-l]*y[l:]).mean()/v0 for l in range(1,120)]; k=next((i for i,a in enumerate(ac) if a<.02),119); print(f"K {K} count variance {v0:.1f} integrated autocorrelation time {GAP*(1+2*sum(ac[:k])):.0f} sweeps")
