"""Track G shared code. Panel = byte-identical construction to plan/probe3.py. True identities are used only in PANEL scoring and to BUILD the corpus/mixture (a pseudo-word must be made of something); no per-occurrence label leaves occ()."""
import sys,time; from pathlib import Path; t0=time.time()
P=Path(__file__).resolve().parents[3]; W=P/"experiments/w2e"; OUT=Path(__file__).resolve().parent; sys.path[:0]=[str(W/"sgns_distill_v1"),str(W/"landscape_v1")]
from landscape import *; import refs, distill as d
jax.config.update("jax_enable_x64",False)
unit=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9); V=5000
def lad(hc,gc,h,g,K):
    M=h.shape[-1]//C; f=rw.field_f(2*M,K); a=rw.log_R(hc,gc,C); b=rw.log_R(h,g,C)
    u=lambda x: jnp.stack(jnp.broadcast_arrays(a,x),-1).reshape(*jnp.broadcast_shapes(a.shape,b.shape)[:-1],2*M)+f
    return rw.logZ(u(b),K)-rw.logZ(u(jnp.zeros_like(b)),K)
def shared(hc,gc,h,g,K):
    M=h.shape[-1]//C; f=rw.field_f(M,K); a=rw.log_R(hc,gc,C); b=rw.log_R(h,g,C); a=jnp.broadcast_to(a,b.shape); return rw.logZ(a+b+f,K)-rw.logZ(a+f,K)
def table(seed): E=np.load(W/f"sgns_distill_v1/runs/final_reads_K1.25_J1.0_gnews+v3_s{seed}.npy").astype(np.float32); return E*(2.**-13 if abs(E).max()>50 else 1)
X,ok=d.rows("gnews+v3",V); X=d.unit(X-X[ok].mean(0))*ok[:,None]; z=np.load(W/"sgns_vocab5k_v1/runs/data/vocab.npz"); words=z["words"][:V]; cnt=z["count"][:V]
def panel():
    S=np.asarray(np.memmap(W/"sgns_vocab5k_v1/runs/data/tok_dev.bin",np.uint16,"r")).astype(int)
    r=np.random.default_rng(0); mid=[i for i in range(300,3000) if ok[i] and len(words[i])>3]; nn=np.argsort(-(X@X.T)-0,1)[:,1:11]
    cN=np.bincount(S[S<V],minlength=V); cand=[i for i in mid if cN[i]>=8]; r.shuffle(cand); pairs=[]
    while len(cand)>1 and len(pairs)<150:
        a=cand.pop(); j=next((k for k in range(len(cand)-1,-1,-1) if X[a]@X[cand[k]]<.05 and not set(nn[a])&set(nn[cand[k]])),None)
        if j is None: continue
        pairs.append((a,cand.pop(j)))
    where={}; [where.setdefault(x,[]).append(i) for i,x in enumerate(S) if x<V]; rows=[]
    for a,b in pairs:
        for s,o in ((a,b),(b,a)):
            for p in r.permutation(where[s])[:4]:
                w=S[max(0,p-8):p+9]; l=[x for x in w if 100<=x<V and ok[x] and x not in(s,o)]
                if len(l)<3: continue
                l=np.array(l); near=np.setdiff1d(nn[l[np.argsort(-idf(l))[:3]]].ravel(),np.r_[nn[s],nn[o],s,o]); near=r.permutation(near)[:10]
                if len(near)<10: continue
                rows.append((s,o,l,near))
    return pairs,rows,nn,r.permutation(len(rows))
idf=lambda c: np.log(cnt.sum()/cnt[c])
pairs,rows,nn,perm=panel(); first={a:i for i,(a,_) in enumerate(pairs)}; first2={b:i for i,(_,b) in enumerate(pairs)}
s=np.array([x[0] for x in rows]); o=np.array([x[1] for x in rows]); Cd=np.stack([np.r_[nn[x[0]],nn[x[1]],x[3]] for x in rows]); pw=np.array([first.get(x,first2.get(x)) for x in s])
def pool(T,L): return np.stack([(idf(l)[:,None]*T[l]).sum(0)/idf(l).sum() for l in L]).astype(np.float32)
L_dev=[x[2] for x in rows]
def per(sc):
    """(pairs, 2): SENSE, TOPIC per pseudo-word pair"""
    g,b_,c_=sc[:,:10,None],sc[:,None,10:20],sc[:,None,20:]; A=((g>b_)+.5*(g==b_)).mean((1,2)); B=((g>c_)+.5*(g==c_)).mean((1,2)); u=np.unique(pw); return np.array([[A[pw==i].mean(),B[pw==i].mean()] for i in u])
def show(name,sc,sub=None):
    q=per(sc); q=q if sub is None else q[sub]; m=q.mean(0); print(f"{name:58s} SENSE {m[0]:.3f} ±{q[:,0].std()/len(q)**.5:.3f}  TOPIC {m[1]:.3f}  M {m.mean():.3f}",flush=True); return q
def ci(a,b,k=None):
    x=(a-b).mean(1) if k is None else (a-b)[:,k]; r=np.random.default_rng(0); m=x[r.integers(0,len(x),(4000,len(x)))].mean(1); return f"{x.mean():+.3f} [{np.quantile(m,.025):+.3f},{np.quantile(m,.975):+.3f}]"
def occ(cap=300,balanced=False,seed=0):
    """raw training occurrences of each pseudo-word, both originals merged and shuffled. Returns list per word of context id lists, and the hidden origin (SCORING ONLY)."""
    f=OUT/f"occ_{cap}_{int(balanced)}.npz"
    if not f.exists():
        S=np.memmap(W/"sgns_vocab5k_v1/runs/data/tok_train.bin",np.uint16,"r"); r=np.random.default_rng(seed); al=np.array([x for p in pairs for x in p]); lab=np.full(65536,-1); lab[al]=np.arange(len(al)); pos=[[] for _ in al]
        for st in range(0,len(S),4_000_000):
            t=lab[np.asarray(S[st:st+4_000_000])]; i=np.flatnonzero(t>=0); 
            for k,j in zip(t[i],i): pos[k].append(st+j)
        ctx=[];w_=[];org=[]; n=np.array([len(p) for p in pos])
        for i,(a,b) in enumerate(pairs):
            na,nb=n[2*i],n[2*i+1]; fr=.5 if balanced else na/(na+nb); ka=min(round(cap*fr),na); kb=min(cap-round(cap*fr),nb)
            for k,q in ((0,ka),(1,kb)):
                for p in r.choice(pos[2*i+k],q,replace=False):
                    l=[x for x in np.asarray(S[max(0,p-8):p+9]).astype(int) if 100<=x<V and ok[x] and x not in(a,b)]
                    if len(l)>=3: ctx.append(np.array(l+[0]*(17-len(l)))); w_.append(i); org.append(k)
        q=r.permutation(len(ctx)); np.savez(f,ctx=np.array(ctx)[q].astype(np.int32),w=np.array(w_)[q],origin=np.array(org)[q],n=n.reshape(-1,2))
    u=np.load(f); return u["ctx"],u["w"],u["origin"],u["n"]
z0=np.load(W/"sgns_distill_v1/runs/teacher.npz"); okg=z0["gnews_ok"][:V]; XT=unit(z0["gnews"][:V].astype(np.float32)); XT=unit(XT-XT[okg].mean(0))*okg[:,None]
r0=np.random.default_rng(3); a_,b_=r0.choice(np.flatnonzero(okg),(2,200000)); SD=float((XT[a_]*XT[b_])[a_!=b_].sum(1).std())
ctxs,cw,origin,nocc=occ()
import os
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
Mx=unit(np.stack([frac[i,0]*XT[a]+frac[i,1]*XT[b] for i,(a,b) in enumerate(pairs)])) # the ONLY teacher vector a pseudo-word has
def neigh(k): sc=Mx@XT.T; sc[:,~okg]=-9; [sc[i].__setitem__([a,b],-9) for i,(a,b) in enumerate(pairs)]; return np.argsort(-sc,1)[:,:k]
def attn(i,q,k,beta,NN):
    """neighbour attention: words near the mixture, reweighted by fit to the context; returns a unit vector"""
    if len(i)>2000: return np.concatenate([attn(i[j:j+2000],q[j:j+2000],k,beta,NN) for j in range(0,len(i),2000)])
    N=NN[i][:,:k]; a=np.einsum("nkd,nd->nk",XT[N],q)/SD*beta; a=np.exp(a-a.max(1,keepdims=True)); a/=a.sum(1,keepdims=True); return unit(np.einsum("nk,nkd->nd",a,XT[N]))
