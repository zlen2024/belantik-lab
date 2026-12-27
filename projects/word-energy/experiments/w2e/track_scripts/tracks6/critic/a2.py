from lib import *
r=json.load(open(S9/"result.json"))["all"]; a={o["n"]:o for o in json.load(open(O/"a1.json"))}
m={"spin exact":"exact_spin","lookup exact":"exact_lut","Word2Vec same pairs":"exact_w2v","no chain tuned exact":"exact_nochain","own rule exact":"exact_own","spin THRML":"final_K1.25_J1.0_D96_p28M","no chain tuned THRML":"final_K0.0_J1.0_D96_p28M"}
rows=[]
for k,n in m.items():
    v=[a[x] for x in a if x.startswith(n+"_s")]; rows.append((k,r["mean"][k]["mean9"],*[np.mean([o[q] for o in v]) for q in("dev","mturk","simverb","rho","r10","top5","devT_m","devT_v")]))
S=list(rows)
for k,n in(("PCA-96 p1 of teacher","PCA-96 p1.0"),("PCA-96 p1.5 of teacher","PCA-96 p1.5"),("teacher","teacher")): rows.append((k,r["mean"][k]["mean9"],*[a[n][q] for q in("dev","mturk","simverb","rho","r10","top5","devT_m","devT_v")]))
for x in rows: print(f"{x[0]:24s}",*(f"{v:7.3f}" for v in x[1:]))
for nm,T in(("7 students",S),("+PCA, teacher",rows)):
    M=np.array([x[1:] for x in T]); print(nm,"corr with nine-mean: "+" ".join(f"{q} {np.corrcoef(M[:,0],M[:,i+1])[0,1]:+.2f}" for i,q in enumerate(("dev","mturk","simverb","rho","r10","top5","devT_m","devT_v"))))
# shared random start of the two seed-0 bug checks
i0=np.random.default_rng([0,1]).normal(0,.1,(30168,96))
for n in("final_K1.25_J0.0_D96_p4.67M_s0","final_K1.25_J1.0_shuf_D96_p4.67M_s0"):
    j=json.loads((R/f"{n}.json").read_text()); E=np.load(R/f"{n}.npy")*2.**j["lr"]; print(n,"corr with random start %.3f"%np.corrcoef(E.ravel(),i0.ravel())[0,1],"sd %.3f"%E.std(),{k:j[k] for k in("pairs_trained","max_field","seconds","device")})
j=json.loads((R/"final_K1.25_J1.0_D96_p28M_s0.json").read_text()); print(j)
print(json.load(open(S9/"budget.json")))
# G1a leave-one-set-out, from published per-set points
A,B,L,X=[r["mean"][k] for k in("spin THRML","no chain tuned THRML","lookup exact","spin exact")]
s=[k for k in A if k!="mean9"]; d=np.array([A[k]-B[k] for k in s]); e=np.array([X[k]-L[k] for k in s]); print("G1a leave one set out",{k:round((d.sum()-v)/8,2) for k,v in zip(s,d)}); print("G1b leave one set out",{k:round((e.sum()-v)/8,2) for k,v in zip(s,e)})
for k in("spin THRML","lookup exact","Word2Vec same pairs","PCA-96 p1 of teacher","teacher"):
    q=r["mean"][k]; mx=lambda b:sum(q[n]>max(r["mean"][b][n],r["mean"][b+", centred"][n]) for n in s); print(k,"above stronger v4",mx("v4"),"GNews",mx("Google News"),"localW2V",mx("Word2Vec 300 local"),"published localW2V",sum(q[n]>r["mean"]["Word2Vec 300 local"][n] for n in s))
print({k:v for k,v in json.load(open(S9/"result.json"))["all"]["ci_pair"]["spin THRML"].items()})
