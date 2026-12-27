# independent numpy audit: no import of core.py / evaluate.py
import numpy as np, sys
from pathlib import Path
from scipy.optimize import brentq
P=Path(r"C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/experiments/w2e"); R=P/"context_rows_v1/runs"
Z=[np.load(R/f"eval_test_s{i}.npz") for i in range(3)]
A=lambda k:np.stack([z[k] for z in Z]).mean(0)
g=np.random.default_rng(99); I=g.integers(0,300,(5000,300)); S=g.integers(0,3,(5000,3))
ci=lambda x:np.percentile(x[I].mean(1),(2.5,97.5)).round(4)
def hier(f):  # resample seeds too
    return np.percentile([f[s][:,i].mean() for s,i in zip(S,I)],(2.5,97.5)).round(4)
G=lambda t:np.stack([z[f"valley {t}|v2"] for z in Z])
m=A("valley sampled K1.25|v2"); print("V2",m.mean().round(4),ci(m),"seed+pair",hier(G("sampled K1.25")),"pairs>0",(m>0).mean())
for t in ("sampled K0","exact K0 host average"):
    d=m-A(f"valley {t}|v2"); print("V3",t,d.mean().round(4),ci(d),"seed+pair",hier(G("sampled K1.25")-G(t)))
e=A("valley exact K1.25|v2"); r=m[I].mean(1)/e[I].mean(1); print("V5",(m.mean()/e.mean()).round(4),np.percentile(r,(2.5,97.5)).round(4))
print("minima random arm",np.mean(Z[0]["sampled random K1.25|minima"]>=2),"K0",[np.mean(z["sampled K0|minima"]>=2).round(3) for z in Z],"names random",Z[0]["sampled random K1.25|names differ"].mean())
# raw rows
LSB=2.**-13; vz=np.load(P/"sgns_vocab5k_v1/runs/data/vocab.npz"); cnt=vz["count"]; V=5000; idf=np.log(cnt[:V].sum()/cnt[:V]); idf5=idf
t=np.load(P/"sgns_distill_v1/runs/teacher.npz"); ok=t["gnews_ok"][:V]&t["v3_ok"][:V]; use=np.zeros(65536,bool); use[100:V]=ok[100:]
_t=np.load(R/"test_train_x.npz"); _o=np.argsort(_t["pair"],kind="stable"); tx=dict(pair=_t["pair"][_o],ctx=_t["ctx"][_o]); ex=np.load(R/"test_eval_x.npz"); key=np.load(R/"test_eval_key_SCORE_ONLY.npz"); pid=ex["pair"].astype(int); side=key["side"]; cand=key["cand"].astype(int)
far=np.load(R/"far_test.npz")
def pool(T,c):
    out=np.zeros((len(c),T.shape[1]),np.float32); m=np.zeros(len(c),np.float32)
    for k in range(c.shape[1]):
        u=use[c[:,k]]; w=np.where(u,c[:,k],0).astype(int); q=(idf[w]*u).astype(np.float32); out+=q[:,None]*T[w]; m+=q
    return out/np.maximum(m,1e-9)[:,None]
def logZ(u,K):
    a=np.zeros(u.shape[:-1]); b=u[...,0]*1.
    for i in range(1,u.shape[-1]): a,b=np.logaddexp(a+K,b-K),np.logaddexp(a-K,b+K)+u[...,i]
    return np.logaddexp(a,b)
def f_(K):
    def mp(f):
        e=1e-5; u=np.full(16,f); return sum((logZ(u+e*np.eye(16)[i],K)-logZ(u-e*np.eye(16)[i],K))/(2*e) for i in range(16))/16-1/6
    return brentq(mp,-8,3,xtol=1e-9)
FF={K:f_(K) for K in (0.,1.25)}
def L(h,x,K):
    u=np.log1p(np.tanh(1.)*np.tanh(h)*np.tanh(x)); u=u.reshape(*u.shape[:-1],16,3).sum(-1); return logZ(u+FF[K],K)-logZ(np.full(16,FF[K]),K)
un=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
pairs=__import__("json").loads((R/"test_pairs_SCORE_ONLY.json").read_text()); ban=np.array([p["rank"] for p in sorted(pairs,key=lambda p:p["pair"])]).ravel()
fit=np.flatnonzero(ok&(np.arange(V)>=100)&~np.isin(np.arange(V),ban)); n_ev=np.bincount(pid,minlength=300); pm=lambda x:np.bincount(pid,x,300)/n_ev; I_=np.arange(len(pid))
def sel_tools(E,K,lab):
    rn=np.linalg.norm(E[fit]-E.mean(0),axis=1).mean(); Gt=pool(E,tx["ctx"]); mu=Gt.mean(0); cs=np.zeros((300,2,48),np.float32); pr=tx["pair"].astype(int)
    for k in (0,1):
        q=lab==k; c=np.bincount(pr[q],minlength=300); cs[:,k]=np.stack([np.bincount(pr[q],Gt[q,d],300) for d in range(48)],1)/np.maximum(c,1)[:,None]
    cs=un(cs-mu)*rn; gx=lambda w:un(pool(E,w)-mu)*rn
    return cs,gx
def rows(K,sd,kind="rows"): return (np.load(R/f"rows_test_{kind}_K{K}_s{sd}.npy")*LSB).reshape(300,2,48)
def tab(K,sd): return np.load(P/f"sgns_distill_v1/runs/final_reads_K{K}_J1.0_gnews+v3_s{sd}.npy").astype(np.float32)*LSB
def valley(H,E,K,cs,gx,Ks,scale=2,bias=True,detail=False):
    sg=np.where(H>=0,1.,-1.); at=sg*np.arctanh(1-1e-6); dep=np.stack([[L(H[:,j],at[:,k],K) for k in (0,1)] for j in (0,1)]); b=np.zeros((2,300))
    if bias:
        for _ in range(200): q=np.logaddexp(*(dep+b[:,None])); b-=.5*(q-q.mean(0))
    ct=un(E)[cand[:,:20]]; nm=np.stack([np.einsum("nd,nkd->nk",un(sg)[pid,k],ct).argmax(1)<10 for k in (0,1)],1)
    def post(w): 
        g=gx(w); l=np.stack([L(cs[pid,k],scale*g,Ks) for k in (0,1)]); return l-np.logaddexp(*l)
    lp0=post(ex["ctx"]); dd=lp0+b[:,pid]; val=np.logaddexp(*(dd[:,None]+dep[:,:,pid])); ch=val.argmax(0); right=nm[I_,ch]; true=pm(right)
    out=dict(true=true.mean()); perm=[np.random.default_rng(100+i).permutation(len(pid)) for i in range(5)]; sh=[]
    for p in perm: l=lp0[:,p]*0; 
    # shuffled contexts need re-evaluation against own word
    for p in perm: l=post(ex["ctx"][p])+b[:,pid]; sh.append(pm(nm[I_,np.logaddexp(*(l[:,None]+dep[:,:,pid])).argmax(0)]))
    out["v2"]=true.mean()-np.mean(sh)
    if detail:
        gap=np.abs(val[0]-val[1]); out.update(ch_is_host=(ch==dd.argmax(0)).mean(),names_differ=(nm[:,0]!=nm[:,1]).mean(),acc_when_differ=right[nm[:,0]!=nm[:,1]].mean(),gap_q=np.percentile(gap,(10,25,50,75,90)).round(2),pmax_med=np.median(np.exp(lp0.max(0))),b_abs=np.median(np.abs(b[0]-b[1])))
        rng=[right[(gap>=lo)&(gap<hi)].mean().round(3) for lo,hi in ((0,.5),(.5,1),(1,2),(2,4),(4,99))]; out["acc_by_gap"]=rng; out["purity"]=None
    return out
if __name__=="__main__":
    print("f",FF)
    for sd in (0,1,2):
        lab=np.load(R/f"clusters_test_s{sd}.npy"); E=tab(1.25,sd); t1=sel_tools(E,1.25,lab); H=rows(1.25,sd); print(sd,"K1.25 raw",valley(H,E,1.25,*t1,1.25,detail=True),flush=True)
        if sd==0: print("   no bias",valley(H,E,1.25,*t1,1.25,bias=False),flush=True)
        E0=tab(0.0,sd); t0=sel_tools(E0,0.,lab); H0=rows(0.0,sd); print(sd,"K0 raw",valley(H0,E0,0.,*t0,0.,detail=True),flush=True)
        if sd==0:
            for s in (1,4,8): print("   scale",s,"K1.25",valley(H,E,1.25,*t1,1.25,s)["v2"],"K0",valley(H0,E0,0.,*t0,0.,s)["v2"],flush=True)
            print("   K0 rows, selector K1.25 table",valley(H0,E0,0.,*t1,1.25)); print("   K1.25 rows, selector K0 table",valley(H,E,1.25,*t0,0.))
            print("   K1.25 rows read+selected at K=0",valley(H,E,0.,*t1,0.),flush=True)
    iw=key["in_window"]; print("in window true/other/topic",iw[:,:10].any(1).mean(),iw[:,10:20].any(1).mean())
    # cluster purity
    ks=np.load(R/"test_train_key_SCORE_ONLY.npz")["side"][_o]; pr=tx["pair"]; pu=[]
    for i in range(300): q=pr==i; a=np.array([[(lab[q]==k)[ks[q]==s].mean() for k in (0,1)] for s in (0,1)]); pu.append(max(a[0,0]+a[1,1],a[0,1]+a[1,0])/2)
    print("balanced purity",np.mean(pu),np.percentile(pu,(10,50,90)))
