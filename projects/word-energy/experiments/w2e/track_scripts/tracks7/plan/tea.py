"""Teacher candidates from sources on this laptop. DEV human score only (paired bootstrap against the default). Never reads the nine sets."""
import sys,json,time; t0=time.time(); sys.path.insert(0,"C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks6/critic"); from lib import *; from scipy.stats import rankdata; from safetensors import safe_open
z=np.load(R/"src.npz"); words=z["words"].tolist(); ix={w:i for i,w in enumerate(words)}; S={k:un(z[k].astype(np.float32)) for k in("gnews","v3","wide")}; V=len(words)
def fill(X,ok): W=S["wide"]; X=un(X.astype(np.float32)); X[~ok]=un(W[~ok]@np.linalg.solve(W[ok].T@W[ok]+np.eye(W.shape[1]),W[ok].T@X[ok])); return X
q=np.load(P/"experiments/w2e/corpus103/word2vec300_standard/word2vec300.npz"); at={w:i for i,w in enumerate(q["vocab"].tolist())}; ok=np.array([w in at for w in words]); X=np.zeros((V,300),np.float32); X[ok]=q["vectors"][[at[w] for w in words if w in at]]; S["sg"]=fill(X,ok); print("sgns cover",ok.mean().round(3))
D=Path.home()/".cache/huggingface/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c"; vb=json.loads((D/"vocab.json").read_text(encoding="utf8")); wm=json.loads((D/"model.safetensors.index.json").read_text())["weight_map"]; k=[a for a in wm if "embed_tokens" in a][0]; f=D/wm[k]
with open(f,"rb") as h: n=int.from_bytes(h.read(8),"little"); hd=json.loads(h.read(n))[k]
M=np.memmap(f,np.uint16,"r",8+n+hd["data_offsets"][0],tuple(hd["shape"])); id_=[vb.get("\u0120"+w,-1) for w in words]; ok=np.array(id_)>=0; X=np.zeros((V,hd["shape"][1]),np.float32); X[ok]=(np.asarray(M[np.array(id_)[ok]]).astype(np.uint32)<<16).view(np.float32).reshape(ok.sum(),-1); S["qe"]=fill(X,ok); print("qwen single-token cover",ok.mean().round(3),hd["dtype"],k,f"{time.time()-t0:.0f}s",flush=True)
rg=np.random.default_rng(0); dv=[]
for n_ in("mturk287","simverb"):
    r=[l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n_}.tsv").read_text(encoding="utf8").splitlines()]; a,b,g=map(np.array,zip(*[(ix[a],ix[b],float(g)) for a,b,g in r if a in ix and b in ix])); dv.append((a,b,g,np.vstack([np.arange(len(a)),rg.integers(0,len(a),(2000,len(a)))])))
def sc(s):
    o=[]
    for (a,b,g,I),x in zip(dv,s):
        x=rankdata(x[I],axis=1); y=rankdata(g[I],axis=1); x-=x.mean(1,keepdims=True); y-=y.mean(1,keepdims=True); o.append(100*(x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1)))
    return np.array(o)
def mix(w): return un(np.concatenate([cen(S[k])*v for k,v in w.items()],1))
def flat(X,k=300,p=.5): X=X-X.mean(0); e,v=np.linalg.eigh(X.T@X); v=v[:,::-1][:,:k]; s=np.sqrt(np.maximum(e[::-1][:k],1e-9)); return un((X@v)*(s/s[0])**(p-1))
ps=lambda X:[(cen(X)[a]*cen(X)[b]).sum(1) for a,b,_,_ in dv]
B=None
for n_,w in dict(default=dict(gnews=1,v3=1,wide=.7),qwen_embed=dict(qe=1),sgns=dict(sg=1),plus_q3=dict(gnews=1,v3=1,wide=.7,qe=.3),plus_q5=dict(gnews=1,v3=1,wide=.7,qe=.5),plus_q10=dict(gnews=1,v3=1,wide=.7,qe=1.),plus_sg=dict(gnews=1,v3=1,wide=.7,sg=.5),no_v3_q10=dict(gnews=1,wide=.7,qe=1.),no_v3=dict(gnews=1,wide=.7)).items():
    Y=flat(mix(w)); s=sc(ps(Y)); m=s.mean(0); 
    if B is None: B=m
    d=m-B; L=" ".join(f"{100*spearmanr(x,t).statistic:.1f}" for x,t in zip(ps(Y),TT)) if n_!="default" else ""; TT=ps(Y) if n_=="default" else TT
    print(f"{n_:12s} MTurk {s[0,0]:.1f} SimVerb {s[1,0]:.1f} mean {m[0]:.2f} | vs default {d[0]:+.2f} [{np.percentile(d[1:],2.5):+.2f},{np.percentile(d[1:],97.5):+.2f}] | agrees with default {L} {time.time()-t0:.0f}s",flush=True)
