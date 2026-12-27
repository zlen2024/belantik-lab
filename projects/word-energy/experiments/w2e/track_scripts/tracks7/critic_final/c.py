# DEV + non-benchmark pairs only; existing tables only
import numpy as np;from pathlib import Path;from scipy.stats import spearmanr
P=Path(__file__).resolve().parents[3];E=P/"experiments/w2e";R=E/"sim9_v1/runs";O=E/"sim9_final/runs"
un=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9);cen=lambda x:un(x-x.mean(0))
w=np.load(R/"src.npz")["words"].tolist();ix={a:i for i,a in enumerate(w)};T=cen(np.load(E/"sim9_v3/runs/teacher_v3.npz")["X"].astype(np.float32));V=len(T)
fs={"thrml":([R/f"fin_K0.0_J1.0_D96_p56M_s{s}.npy" for s in(1,2,3)],2.**-17),"lut":([O/f"lut_s{s}.npy" for s in(1,2,3)],1),"chain":([O/f"spin_s{s}.npy" for s in(1,2,3)],1),"w2v.35":([O/f"w2vlr35_s{s}.npy" for s in(1,2,3)],1),"w2v.25":([O/"w2vlr25_s1.npy"],1),"w2v.18":([O/"w2vlr18_s1.npy"],1),
"thrml28 oldteacher":([R/"lut_K0.0_J1.0_D96_p28M_s1.npy"],2.**-17)}
dev=[]
for n in("mturk287","simverb"):
    q=[l.split("\t") for l in (P/f"data/similarity_v4/clean/dev_{n}.tsv").read_text(encoding="utf8").splitlines()];dev.append(tuple(map(np.array,zip(*[(ix[a],ix[b],float(g)) for a,b,g in q if a in ix and b in ix]))))
b=np.load(O/"banned_final.npy").astype(np.int64);ban=np.unique(b.min(1)*V+b.max(1));r=np.random.default_rng(5)
q=r.integers(0,V,1500);S=T[q]@T.T;S[np.arange(1500),q]=-9;nn=np.argsort(-S,1)[:,:300];a=np.repeat(q,20);c=np.take_along_axis(nn,r.integers(0,300,(1500,20)),1).ravel();a2=r.integers(0,V,30000);c2=r.integers(0,V,30000)
def ok(a,c):m=(a!=c)&~np.isin(np.minimum(a,c)*V+np.maximum(a,c),ban);return a[m],c[m]
near,rand=ok(a,c),ok(a2,c2);mix=tuple(np.concatenate(x) for x in zip(near,rand));cs=lambda X,p:(X[p[0]]*X[p[1]]).sum(1);sp=lambda x,y:100*spearmanr(x,y)[0]
def row(X):return [np.mean([sp(cs(X,d),cs(T,d)) for d in dev]),np.mean([sp(cs(X,d),d[2]) for d in dev]),sp(cs(X,near),cs(T,near)),sp(cs(X,rand),cs(T,rand)),sp(cs(X,mix),cs(T,mix))]
print("columns: DEV teacher, DEV human, near-pair teacher, random-pair teacher, mix")
K={}
for k,(f,l) in fs.items():
    h=[np.load(x).astype(np.float32)*l for x in f];X=[cen(x) for x in h];K[k]=X;print(f"{k:20s}",np.round(np.mean([row(x) for x in X],0),2),"| seed1",np.round(row(X[0]),2),"| rms h",round(float(np.sqrt(np.mean(h[0]**2))),3),"|h|>1.5:",round(float((abs(h[0])>1.5).mean()),4),"mean-vector share",round(float(np.linalg.norm(h[0].mean(0))**2/np.mean((h[0]**2).sum(1))),3))
    if len(f)==3:print("   3 seeds concatenated  ",np.round(row(cen(np.concatenate(X,1))),2)," tanh(h) read",np.round(np.mean([row(cen(np.tanh(x))) for x in h],0),2))
for s in range(3):
    print("seed",s+1,"thrml vs lut pair cosines (near, rand)",round(sp(cs(K["thrml"][s],near),cs(K["lut"][s],near)),1),round(sp(cs(K["thrml"][s],rand),cs(K["lut"][s],rand)),1),"| lut s vs lut s+1",round(sp(cs(K["lut"][s],near),cs(K["lut"][(s+1)%3],near)),1),"| thrml row vs lut row mean cosine",round(float((K["thrml"][s]*K["lut"][s]).sum(1).mean()),3),"| lut seeds",round(float((K["lut"][s]*K["lut"][(s+1)%3]).sum(1).mean()),3))
