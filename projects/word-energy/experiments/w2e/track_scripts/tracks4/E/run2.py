"""word-graph valleys on the DEV panel. python run2.py ORACLE|average"""
import sys,time,json; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from valley import *; from panel import *; t0=time.time(); kind=sys.argv[1]
p=panel(); n=len(p["s"]); G=3*pool(E,p["ctx"]); s,o=p["s"],p["o"]; h=fields(p,kind).astype(float); mu=E.mean(0); un=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9); bad=np.flatnonzero(~ok); perm=p["perm"]; me=np.arange(n)
# exact check: h == 0 explains the spin states that differ from sign(h)
e=descend_spin(h,G.astype(float),starts(16,48),1.25); print("spin states differing from sign(h): all at |h| <",abs(np.broadcast_to(h[:,None],e.shape)[e!=np.where(h>0,1.,-1.)[:,None]]).max(initial=0))
def name(v,j):   # nearest of the 30 candidates in TEACHER cosine: 0 true, 1 other, 2 context-only
    return sim[v][:,p["cand"][j]].argmax(1)//10
def run(tag,SC,ctx,k=10,show=True):
    ban=[np.r_[bad,s[j],o[j],ctx[j]].astype(int) for j in range(n)]; R=word_valleys(SC,nn[:,:k],ban); L=np.zeros((n,3)); B=np.zeros((n,3)); cnt_=[]; both=[]; roots=[]
    for j in range(n):
        q=R[j][R[j]>=0]; v,c=np.unique(q,return_counts=True); m=name(v,j); L[j,m[SC[j][v].argmax()]]=1; np.add.at(B[j],m,c/len(q)); big=c/len(q)>=.01; cnt_.append((len(v),big.sum())); both.append((m[big]==0).any() and (m[big]==1).any()); roots.append((frozenset(v[big]),v[SC[j][v].argmax()]))
    dl,db=L[:,0]-L[:,1],B[:,0]-B[:,1]; f=lambda x:"%+.3f [%+.3f,%+.3f]"%boot(x,p["grp"])
    if show: a=np.array(cnt_); print(f"{tag:32s} valleys {a[:,0].mean():.0f}, >=1% of starts {a[:,1].mean():.1f} | both senses have a valley {np.mean(both):.2f} | LOWEST true {L[:,0].mean():.3f} other {L[:,1].mean():.3f} ctx {L[:,2].mean():.3f} diff {f(dl)} | STARTS true {B[:,0].mean():.3f} other {B[:,1].mean():.3f} ctx {B[:,2].mean():.3f} diff {f(db)}",flush=True)
    return dl,db,roots,L
ctx=p["ctx"]; sc=[ctx[i] for i in perm]; no=[ctx[i] for i in me]; R={}; print(kind,"graph = 10 nearest teacher neighbours, every word is a start; own context words, s and o banned")
for tag,g,c,K,kd in (("ladder context",G,ctx,1.25,"ladder"),("ladder shuffled",G[perm],sc,1.25,"ladder"),("ladder none",0*G,no,1.25,"ladder"),("ladder K=0 context",G,ctx,0.,"ladder"),("shared hub K=0 context",G,ctx,0.,"shared"),("shared hub K=0 shuffled",G[perm],sc,0.,"shared")):
    SC=score_words(h,g.astype(float),E,K,kd); R[tag]=run(tag,SC,c)
    if tag=="ladder context":
        CS=np.take_along_axis(SC,p["cand"],1); auc=((CS[:,:10,None]>CS[:,None,10:20])).mean((1,2)); print("   check: SENSE AUC on panel candidates %.3f [%.3f,%.3f] (plan .641 for ORACLE)"%boot(auc,p["grp"]))
    print(f"   {time.time()-t0:.0f}s",flush=True)
    if tag in("ladder context","ladder shuffled"):
        for k in (() if kind=='average' else (5,20)): dl,db,*_=run(tag,SC,c,k); 
V0=un(E0)
for tag,q,c in (("addition .25 context",ctx,ctx),("addition .25 shuffled",sc,sc)): R[tag]=run(tag,(un(un(h-mu)+.25*un(pool(E,q)-mu))@V0.T).astype(np.float32),c)
f=lambda x:"%+.3f [%+.3f,%+.3f]"%boot(x,p["grp"])
for a,b in (("ladder context","ladder shuffled"),("shared hub K=0 context","shared hub K=0 shuffled"),("addition .25 context","addition .25 shuffled"),("ladder context","shared hub K=0 context"),("ladder context","addition .25 context")): print(f"PAIRED {a} - {b}: LOWEST {f(R[a][0]-R[b][0])} STARTS {f(R[a][1]-R[b][1])}")
for a in ("ladder context","ladder shuffled","ladder K=0 context"):
    x,y=R[a][2],R["ladder none"][2]; print(f"{a} v none: lowest word changes {np.mean([i[1]!=j[1] for i,j in zip(x,y)]):.3f}; lowest SENSE changes {(R[a][3].argmax(1)!=R['ladder none'][3].argmax(1)).mean():.3f}; overlap (Jaccard) of the valley sets {np.mean([len(i[0]&j[0])/max(len(i[0]|j[0]),1) for i,j in zip(x,y)]):.3f}")
print("done",round(time.time()-t0))
