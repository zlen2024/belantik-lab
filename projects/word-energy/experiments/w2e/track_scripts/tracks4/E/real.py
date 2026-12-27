"""Real words of prereg.json with the PRESENT table (distilled, sampled seed 0). Every word is shown."""
import sys,json; from pathlib import Path; H=Path(__file__).parent; sys.path.insert(0,str(H)); from valley import *; from panel import *
Wd=json.loads((H/"prereg.json").read_text())["words"]; ix={x:i for i,x in enumerate(words.tolist())}; bad=np.flatnonzero(~ok); mu=E.mean(0); un=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9); V0=un(E0); W_=list(Wd)
def table(name,f):
    r=[]; print("==",name); 
    for w in W_:
        c=[np.array([ix[x] for x in q["ctx"]]) for q in Wd[w]]; A=[[ix[x] for x in q["anchors"]] for q in Wd[w]]; ban=np.unique(np.r_[bad,ix[w],c[0],c[1]]); h=E[[ix[w]]*3].astype(float); g=np.stack([pool(E,[c[0]])[0],pool(E,[c[1]])[0],0*mu]); SC=f(h,g); R=word_valleys(SC,nn[:,:10],[ban]*3)
        d=sim[:,A[0]].mean(1)-sim[:,A[1]].mean(1); lo=SC.copy(); lo[:,ban]=-1e9; top=lo.argmax(1); q=[R[j][R[j]>=0] for j in range(3)]; val=[len(np.unique(x)) for x in q]; frac=[(d[x]>0).mean() for x in q]
        aa=[[v for v in a if v not in ban] for a in A]; m=[SC[j][aa[0]].mean()-SC[j][aa[1]].mean() for j in range(3)] if min(map(len,aa)) else [np.nan]*3
        r.append((top[0]!=top[1],(d[top[0]]>0)+0.,(d[top[1]]<0)+0.,frac[0]-frac[1],m[0]-m[1])); print(f"{w:7s} valleys {val} | lowest: none={words[top[2]]}, sentence1={words[top[0]]} ({'right' if d[top[0]]>0 else 'WRONG'}), sentence2={words[top[1]]} ({'right' if d[top[1]]<0 else 'WRONG'}) | starts in sense-1 valleys: {frac[0]:.2f} v {frac[1]:.2f} | anchor preference moves {m[0]-m[1]:+.3f}")
    r=np.array(r,float); print(f"  lowest valley word changes {int(r[:,0].sum())}/{len(r)}; right sense {int(r[:,1:3].sum())}/{2*len(r)} (a context-blind model gets {len(r)}); BOTH sentences right {int((r[:,1]*r[:,2]).sum())}/{len(r)}; start share moves the right way {int((r[:,3]>0).sum())}/{len(r)}, mean {r[:,3].mean():+.3f}; anchors move the right way {int((r[:,4]>0).sum())}/{int((~np.isnan(r[:,4])).sum())}")
table("ladder K=1.25 context x3, present table",lambda h,g:score_words(h,3*g,E,1.25)); table("ladder K=0",lambda h,g:score_words(h,3*g,E,0.)); table("shared hub K=0 x3",lambda h,g:score_words(h,3*g,E,0.,"shared"))
table("vector addition .25",lambda h,g:((un(h-mu)+.25*un(np.where(abs(g).sum(1,keepdims=True)>0,g-mu,0)))@V0.T).astype(np.float32))
h=np.stack([E[ix[w]] for w in W_]).astype(float); c=lambda j:3*np.stack([pool(E,[np.array([ix[x] for x in Wd[w][j]["ctx"]])])[0] for w in W_]).astype(float); a,b=valley(h,c(0)),valley(h,c(1))
print("spin definition: same minimum under both sentences",int(sum((np.sign(h[i])[None]*np.r_[a["spin"][i],b["spin"][i]])[:,h[i]!=0].min()>0 for i in range(len(h)))),"/",len(h)); print("hub definition: lowest state, wheels on (sentence 1, 2):",[(int((a["hub_ground"][i,1::2]>0).sum()),int((b["hub_ground"][i,1::2]>0).sum())) for i in range(len(h))])
