from c1 import *
E=table(2)
for n in ("r1","sh","shuf"):
    H=train(E,seed=2,steps=400,**J[n]); np.save(O/f"H_{n}_s2_400.npy",H); F,K=(S_sh,0.) if n=="sh" else (S_lad,1.25); ev(f"s2 {n}",H,E,F,K,ctx=("true","shuf","none","swap") if n=="r1" else ("true","shuf"))
E=table(0)
for lr in (1.,4.): ev(f"s0 count rule (linear, sgd lr {lr})",train(E,seed=0,steps=400,sgd=1,beta=1e-3,lr=lr),E,ctx=("true","shuf","none"))
u=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9); sk=np.array([(p==j).sum() for j in range(NP)])
allR={k:[] for k in ("r1","shufT","none","sh","shuf")}; ad={}
for sd in range(3):
    E=table(sd); L=lambda n:np.load(O/f"H_{n}_s{sd}_400.npy"); m=lambda s_:metrics(D,s_[:,:30],orig=s_[:,30:]); h=L("r1")
    r=dict(r1=m(sc(h,E)),shufT=m(sc(h,E,ctx="shuf")),none=m(sc(h,E,ctx="none")),sh=m(sc(L("sh"),E,S_sh,0.)),shuf=m(sc(L("shuf"),E)))
    mu=E[ok].mean(0); g=u(pool(E,ec)-mu); c=u(E-mu)[cand]
    for nm,w in (("trained field",h),("mean field ORACLE",avgc(E)-mu)):
        for l in (.25,.5,1.,2.,1e6): ad.setdefault((nm,l),[]).append(m(np.einsum("nd,nkd->nk",u(w)[ep]+l*g,c)))
    for k in r: allR[k].append(r[k])
    print(f"seed {sd} r1 minus: "+"  ".join(f"{k} {q} {diff(r['r1'],r[k],q)}" for k in ("shufT","none","sh","shuf") for q in ("SENSE","M")),flush=True)
def av(l): return {k+"_pairs":np.mean([x[k+"_pairs"] for x in l],0) for k in ("SENSE","TOPIC","M","AB")}
for k,l in allR.items(): a=av(l); print(f"3-seed mean {k:8s}"," ".join(f"{q} {a[q+'_pairs'].mean():.3f}" for q in ("SENSE","TOPIC","M","AB")))
a=av(allR["r1"])
for k in allR: print("mean r1 -",k,*[f"{q} {diff(a,av(allR[k]),q)}" for q in ("SENSE","M","AB")])
for k,l in ad.items(): b=av(l); print(f"add {k[0]} lam {k[1]:g}"," ".join(f"{q} {b[q+'_pairs'].mean():.3f}" for q in ("SENSE","TOPIC","M","AB")),"| r1 - it: M",diff(a,b,"M"),"SENSE",diff(a,b,"SENSE"))
tk=np.load(P/".tmp/tracks4/C/dev_train_key_SCORE_ONLY.npz"); print("train key",{k:tk[k].shape for k in tk}); json.dump({k:a[k+"_pairs"].tolist() for k in ("SENSE","TOPIC","M","AB")},open(O/"r1_pairs.json","w"))
z=next(iter(tk.values())) if len(tk.files)==1 else tk[[k for k in tk.files if "side" in k or "orig" in k][0]]
if z.ndim==1: sh_=np.array([np.unique(z[p==j],return_counts=True)[1].max()/2000 for j in range(NP)]); sq=sh_>.6; print("balanced pairs SENSE,M",[a[k+"_pairs"][~sq].mean().round(3) for k in("SENSE","M")],"skewed",[a[k+"_pairs"][sq].mean().round(3) for k in("SENSE","M")],int(sq.sum()))
