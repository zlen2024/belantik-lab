from lib import *
z=np.load(R/"teacher_default.npz"); T=cen(z["X"].astype(np.float32)); ev=Ev(T,z["words"].tolist()); w=z["words"]
def S(f): E=cen(np.load(f).astype(np.float32)); return [(E[a]*E[b]).sum(1) for a,b,_ in ev.dv]
g={n:[S(R/f"{n}_s{s}.npy") for s in range(3)] for n in("exact_spin","exact_nochain","exact_lut","final_K1.25_J1.0_D96_p28M","final_K0.0_J1.0_D96_p28M")}
g["spin0"]=[g["exact_spin"][0]]; g["lut0"]=[g["exact_lut"][0]]; g["spin_new0"]=[S(O/"spin30_s12_lr8.npy")]; g["lut_new0"]=[S(O/"lut30_s12_lr8.npy")]
Tt=[(T[a]*T[b]).sum(1) for a,b,_ in ev.dv]; rng=np.random.default_rng(0); I=[[rng.integers(0,len(t),len(t)) for t in Tt] for _ in range(2000)]
sc=lambda x,tg,idx:np.mean([np.mean([100*spearmanr(s[k][idx[k]],tg[k][idx[k]]).statistic for k in(0,1)]) for s in x]); gold=[t[2] for t in ev.dv]; al=[np.arange(len(t)) for t in Tt]
for a,b in(("exact_spin","exact_nochain"),("final_K1.25_J1.0_D96_p28M","final_K0.0_J1.0_D96_p28M"),("exact_spin","exact_lut"),("spin_new0","spin0"),("spin_new0","lut_new0")):
    for nm,t in(("human DEV",gold),("teacher agreement",Tt)):
        q=[sc(g[a],t,i)-sc(g[b],t,i) for i in I[:1000]]; print(a,"-",b,nm,"%.2f [%.2f, %.2f]"%(sc(g[a],t,al)-sc(g[b],t,al),*np.quantile(q,(.025,.975))),flush=True)
