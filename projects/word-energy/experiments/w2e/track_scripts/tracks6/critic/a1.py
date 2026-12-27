from lib import *
z=np.load(R/"teacher_default.npz"); T=z["X"].astype(np.float32); ev=Ev(T,z["words"].tolist()); out=[]
for D,p in((96,1.),(96,1.5),(48,1.)): out.append(ev.rep(f"PCA-{D} p{p}",cos(pca(T,D,p))))
out.append(ev.rep("teacher",cos(T))); v4=np.load(R/"src.npz")["v4"].astype(np.float32); out.append(ev.rep("v4 centred",cos(v4))); del v4
def tab(n,s):
    f=R/f"{n}_s{s}.npy"; i=json.loads(f.with_suffix(".json").read_text()); return np.load(f).astype(np.float32)*(2.**i["lr"] if i["integer"] else 1)
for n in("exact_spin","exact_lut","exact_w2v","exact_nochain","exact_own","final_K1.25_J1.0_D96_p28M","final_K0.0_J1.0_D96_p28M"):
    for s in range(3):
        if (R/f"{n}_s{s}.npy").exists(): out.append(ev.rep(f"{n}_s{s}",cos(tab(n,s))))
json.dump([{k:(v if isinstance(v,str) else float(v)) for k,v in o.items()} for o in out],open(O/"a1.json","w"))
for n in("exact_spin","exact_lut","exact_w2v","exact_nochain"):
    E=tab(n,0); print(n,"sd %.2f max %.2f |tanh|>.9: %.3f; mean-vector share %.3f"%(E.std(),abs(E).max(),(abs(np.tanh(E))>.9).mean(),(E.mean(0)**2).sum()/(E**2).sum(1).mean()))
    X=cen(E); X=X-X.mean(0); e=np.linalg.eigvalsh(X.T@X)[::-1]; print("   spectrum: participation %.1f, top10 share %.2f"%(e.sum()**2/(e**2).sum(),e[:10].sum()/e.sum()))
    ev.rep(n+" tanh",cos(np.tanh(E)))
    lr=lambda i,j,E=np.tanh(E):np.log1p(np.tanh(1.)*E[i]*E[j]).sum(1)
    if n!="exact_w2v": ev.rep(n+" native log_R",lr)
    for p in(.5,1.5): ev.rep(n+f" spectrum power {p}",cos(pca(E,96,p)))
