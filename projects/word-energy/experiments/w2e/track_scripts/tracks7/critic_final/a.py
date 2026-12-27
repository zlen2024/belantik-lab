import json,hashlib,numpy as np;from pathlib import Path;from scipy.stats import spearmanr
P=Path(__file__).resolve().parents[3];E=P/"experiments/w2e";R=E/"sim9_v1/runs";O=E/"sim9_final/runs"
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
z=np.load(R/"src.npz");w=z["words"].tolist();t=np.load(E/"sim9_v3/runs/teacher_v3.npz");print("words same order",(t["words"]==z["words"]).all(),len(w),len(set(w)),"teacher sha",sha(E/"sim9_v3/runs/teacher_v3.npz")[:8])
b=np.load(O/"banned_final.npy");p=np.load(R/"payload_fin.npz");old=np.load(R/"banned_pairs.npy")
print("payload keys",p.files,"X equal",np.array_equal(p["X"],t["X"]),"ban equal",np.array_equal(p["banned"],b),b.shape,"sha ban",sha(O/"banned_final.npy")[:8])
ix={a:i for i,a in enumerate(w)};B={tuple(sorted(map(int,q))) for q in b};OB={tuple(sorted(map(int,q))) for q in old};print("old subset",OB<=B)
G={};F={}
for n in("simverb","mturk771","rw"):
    r=[l.split("\t") for l in (P/f"data/similarity_v4/clean/final_{n}.tsv").read_text(encoding="utf8").splitlines()];q=[(ix[a],ix[c],float(g)) for a,c,g in r if a in ix and c in ix];F[n]=tuple(map(np.array,zip(*q)))
    print(n,len(r),len(q),"all banned",all(tuple(sorted(x[:2])) in B for x in q),"self",sum(x[0]==x[1] for x in q),"dup",len(q)-len({tuple(sorted(x[:2])) for x in q}),"gnews missing rows",int((~z["gnews_found"][F[n][0]]|~z["gnews_found"][F[n][1]]).sum()),"rows>=base",int(((F[n][0]>=int(z["base"]))|(F[n][1]>=int(z["base"]))).sum()),"manifest sha ok",sha(P/f"data/similarity_v4/clean/final_{n}.tsv")==json.load(open(P/"data/similarity_v4/clean/manifest.json"))["final_"+n]["clean_sha256"])
def x2(b): V=len(w);b=b.astype(np.int64);return hashlib.sha256(np.asarray(t["X"],np.float32).tobytes()+np.unique(b.min(1)*V+b.max(1)).tobytes()).hexdigest()
print("teacher+ban sha (new ban)",x2(b)[:12],"(old ban)",x2(old)[:12])
fs={"spin THRML":[R/f"fin_K0.0_J1.0_D96_p56M_s{s}.npy" for s in(1,2,3)],"same, exact formula":[O/f"lut_s{s}.npy" for s in(1,2,3)],"chain, exact formula":[O/f"spin_s{s}.npy" for s in(1,2,3)],"Word2Vec same pairs":[O/f"w2vlr35_s{s}.npy" for s in(1,2,3)]}
res=json.load(open(E/"sim9_final/result.json"))
for k,v in fs.items():
    for s,f in zip((1,2,3),v):
        i=json.load(open(f.with_suffix(".json")));print(k,s,i["seed"]==s,"trained",i["pairs_trained"],"tsha",i.get("teacher_sha256","-")[:12],"sha ok",sha(f)==res["record"]["files"][k][s-1],"upd",i["update"],i["s"],i["b"],i["lr"],i["max_field"])
un=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def cen(X):X=X.astype(np.float64);return un(X-X[np.abs(X).sum(1)>0].mean(0))
def pca(T,p):X=cen(T);X=X-X.mean(0);U,s,_=np.linalg.svd(X,full_matrices=False);return U[:,:96]*s[:96]**p
M={k:[cen(np.load(f)) for f in v] for k,v in fs.items()};g=z["gnews"].astype(np.float32);M["Google News"]=[un(g.astype(np.float64))];M["Google News, centred"]=[cen(g)];M["teacher"]=[cen(t["X"].astype(np.float32))];M["PCA-96 p1 of teacher"]=[cen(pca(t["X"].astype(np.float32),1.))];M["PCA-96 p1.5 of teacher"]=[cen(pca(t["X"].astype(np.float32),1.5))]
worst=0;S={}
for k,v in M.items():
    m=[]
    for n,(a,c,y) in F.items():
        q=[(X[a]*X[c]).sum(1) for X in v];S[k,n]=q;s=[100*spearmanr(x,y).statistic for x in q];worst=max(worst,*(abs(u-r) for u,r in zip(s,res["per_seed"][k][n])));m.append(np.mean(s))
    print(f"{k:26s}",np.round(m,2),round(np.mean(m),2))
print("worst per-seed difference from result.json",worst)
np.save(P/".tmp/tracks7/critic_final/S.npy",dict(S=S,F=F),allow_pickle=True)
