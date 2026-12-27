# builds panel (copy of probe3 DEV panel) + unlabeled training occurrences for each pseudo-word from tok_train
import sys,time; from pathlib import Path; t0=time.time()
P=Path(__file__).resolve().parents[3]; O=Path(__file__).resolve().parent
src=(P/".tmp/tracks4/plan/probe3.py").read_text(encoding="utf8").replace("sys.argv[1]","'x'").split("E0=E-E.mean(0)")[0]
exec(compile(src.replace("Path(__file__).resolve().parents[3]","P"),"p3","exec"))
s=np.array([x[0] for x in rows]); o=np.array([x[1] for x in rows]); Cd=np.stack([np.r_[nn[x[0]],nn[x[1]],x[3]] for x in rows])
def pad(ls,n=16): a=np.full((len(ls),n),-1,np.int16); [a.__setitem__((i,slice(len(l))),l) for i,l in enumerate(ls)]; return a
dl=pad([x[2] for x in rows]); pr=np.array(pairs); pid=np.zeros(V,int)-1; pid[pr[:,0]]=np.arange(len(pr)); pid[pr[:,1]]=np.arange(len(pr))
T=np.memmap(W/"sgns_vocab5k_v1/runs/data/tok_train.bin",np.uint16,"r"); print("train tokens",len(T))
good=np.zeros(65536,bool); good[100:V]=ok[100:V]; ism=np.zeros(65536,int)-1; ism[:V]=pid
pos=np.concatenate([np.flatnonzero(ism[np.asarray(T[i:i+5_000_000]).astype(int)]>=0)+i for i in range(0,len(T),5_000_000)]); pos=pos[(pos>8)&(pos<len(T)-9)]; r.shuffle(pos)
w=np.stack([np.asarray(T[pos+k]) for k in list(range(-8,0))+list(range(1,9))],1).astype(int); c=np.asarray(T[pos]).astype(int); q=ism[c]
okm=good[w]&(ism[w]!=q[:,None]); keep=okm.sum(1)>=4; w,c,q,okm=w[keep],c[keep],q[keep],okm[keep]
N=3000; occ=np.full((len(pr),N,16),-1,np.int16); true=np.full((len(pr),N),-1,np.int8); n_=np.zeros(len(pr),int)
for j in range(len(pr)):
    i=np.flatnonzero(q==j)[:N]; n_[j]=len(i); x=np.where(okm[i],w[i],-1); occ[j,:len(i)]=np.take_along_axis(x,np.argsort(x<0,1,kind="stable"),1); true[j,:len(i)]=(c[i]==pr[j,1])
np.savez_compressed(O/"data.npz",pairs=pr,s=s,o=o,Cd=Cd,dl=dl,occ=occ,n=n_,true_SCORING_ONLY=true,cnt=cnt,ok=ok)
sh=np.array([true[j,:n_[j]].mean() for j in range(len(pr))]); print("occ per pseudo-word",np.percentile(n_,[0,10,50,90,100]),"minor share",np.percentile(np.minimum(sh,1-sh),[0,10,25,50,75,100]).round(2),"E range",np.percentile(E,[0,5,50,95,100]).round(2),"s",time.time()-t0)
