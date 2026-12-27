s=open("common.py").read()
# clean panel override, placed before the mixture vectors are built
new='''import os
if os.environ.get("PANEL")=="C":
    sys.path.insert(0,str(OUT.parent/"C")); from load import dev as devC, metrics
    DC=devC(); pairs=[tuple(p["rank"]) for p in DC["pairs"]]; nocc=np.array([p["n_train"] for p in DC["pairs"]])
    good=lambda c:(c>=100)&(c<V)&ok[np.minimum(c,V-1)]
    t=DC["tr"]; q_=np.random.default_rng(0); keep=np.concatenate([q_.choice(np.flatnonzero(t["pair"]==i),400,replace=False) for i in range(len(pairs))]); x_=t["ctx"][keep].astype(int); g_=good(x_)
    ctxs=np.zeros_like(x_); [ctxs[j].__setitem__(slice(0,g_[j].sum()),x_[j][g_[j]]) for j in range(len(x_))]; cw=t["pair"][keep].astype(int); origin=np.full(len(cw),-1)
    e_=DC["ev"]["ctx"].astype(int); L_dev=[r[good(r)] for r in e_]; pw=DC["ev"]["pair"].astype(int); Cd=DC["key"]["cand"].astype(int); s=DC["key"]["orig"][:,0].astype(int); perm=q_.permutation(len(pw))
    def show(name,sc,sub=None):
        m=metrics(DC,sc); print(f"{name:42s} SENSE {m['SENSE'][0]:.3f} [{m['SENSE'][1]:.3f},{m['SENSE'][2]:.3f}] TOPIC {m['TOPIC'][0]:.3f} M {m['M'][0]:.3f}",flush=True); return np.stack([m["SENSE_pairs"],m["TOPIC_pairs"]],1)
frac=nocc/nocc.sum(1,keepdims=True)
'''
s=s.replace("frac=nocc/nocc.sum(1,keepdims=True)\n",new,1); open("common.py","w").write(s)
s=open("student.py").read()
# trained vector addition control: score = a(h.v + lam g.v), lam learned
s=s.replace('def purity(','def vecF(hh,gc,h2,g,K): return ((h2+.1*gc)*(g-EM)).sum(-1)\nEM=0.\ndef purity(',1)
s=s.replace('fn=ladF if mode=="lad" else sharedF','fn=dict(lad=ladF,shared=sharedF,vec=vecF)[mode]')
open("student.py","w").write(s)
r=open("runs.py").read()
r=r.replace('q=show(f"{n}",sc(gd))','full=sc(gd); np.save(OUT/f"sc_{n}.npy",full); q=show(f"{n}",full)').replace('json.loads(j)','json.loads(j)'); open("runs.py","w").write(r)
