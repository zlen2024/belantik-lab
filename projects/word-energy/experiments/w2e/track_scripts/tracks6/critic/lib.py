"""critic probes: DEV + teacher fidelity only. Never touches the nine sets."""
import sys, json, time; from pathlib import Path; import numpy as np; from scipy.stats import spearmanr
P=Path("C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy"); S9=P/"experiments/w2e/sim9_v1"; R=S9/"runs"; O=P/".tmp/tracks6/critic"
sys.path[:0]=[str(S9)]
un=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
cen=lambda E:un(E-E.mean(0))
def held(a,b): lo,hi=np.minimum(a,b).astype(np.uint64),np.maximum(a,b).astype(np.uint64); return ((lo*np.uint64(2654435761)^hi*np.uint64(40503)*np.uint64(97))*np.uint64(11400714819323198485)>>np.uint64(40))%np.uint64(10)==0
class Ev:
    def __init__(s,T,words):
        s.T=cen(T.astype(np.float32)); s.N=len(T); ix={w:i for i,w in enumerate(words)}; s.dv=[]
        for n in("mturk287","simverb"):
            q=[l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()]
            s.dv.append(tuple(map(np.array,zip(*[(ix[a],ix[b],float(g)) for a,b,g in q if a in ix and b in ix]))))
        s.q=np.random.default_rng(3).choice(min(s.N,4500),400,replace=False); s.m=[]
        for i in s.q:
            m=held(np.full(s.N,i),np.arange(s.N)); m[i]=0; s.m.append(np.flatnonzero(m))
    def dev(s,f):   # f(i,j)->score
        return [100*spearmanr(f(a,b),g).statistic for a,b,g in s.dv]
    def fid(s,f):   # f(i,js)
        a,b,c=[],[],[]
        for i,m in zip(s.q,s.m):
            t=s.T[m]@s.T[i]; x=f(np.full(len(m),i),m); a.append(spearmanr(x,t).statistic); b.append(len(set(np.argsort(-x)[:10])&set(np.argsort(-t)[:10]))/10); k=np.argsort(-t)[:len(t)//20]; c.append(spearmanr(x[k],t[k]).statistic)
        return np.mean(a),np.mean(b),np.mean(c)
    def rep(s,n,f):
        d=s.dev(f); r=s.fid(f); dt=[100*spearmanr(f(a,b),(s.T[a]*s.T[b]).sum(1)).statistic for a,b,_ in s.dv]
        o=dict(n=n,mturk=d[0],simverb=d[1],dev=np.mean(d),rho=r[0],r10=r[1],top5=r[2],devT_m=dt[0],devT_v=dt[1]); print(f"{n:34s} DEV {d[0]:5.1f} {d[1]:5.1f} {np.mean(d):5.2f} | rho {r[0]:.3f} r10 {r[1]:.3f} top5% {r[2]:.3f} | vs teacher on DEV pairs {dt[0]:.1f} {dt[1]:.1f}",flush=True); return o
cos=lambda E:(lambda X:lambda i,j:(X[i]*X[j]).sum(1))(cen(E))
def pca(T,D,p=1.): X=cen(T); X=X-X.mean(0); e,v=np.linalg.eigh(X.T@X); return X@v[:,::-1][:,:D]*np.maximum(e[::-1][:D],1e-9)**((p-1)/2)
