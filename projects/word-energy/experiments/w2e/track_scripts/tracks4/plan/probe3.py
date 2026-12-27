import sys,os,json,time,itertools; from pathlib import Path; t0=time.time()
P=Path(__file__).resolve().parents[3]; W=P/"experiments/w2e"; sys.path[:0]=[str(W/"sgns_distill_v1"),str(W/"landscape_v1")]
from landscape import *; import refs, distill as d
jax.config.update("jax_enable_x64",False)
def lad(hc,gc,h,g,K):   # interleaved ladder: even hubs = word vs context, odd hubs = word vs candidate / t
    M=h.shape[-1]//C; f=rw.field_f(2*M,K); a=rw.log_R(hc,gc,C); b=rw.log_R(h,g,C)
    u=lambda x: jnp.stack(jnp.broadcast_arrays(a,x),-1).reshape(*jnp.broadcast_shapes(a.shape,b.shape)[:-1],2*M)+f
    return rw.logZ(u(b),K)-rw.logZ(u(jnp.zeros_like(b)),K)
def shared(hc,gc,h,g,K):  # same hub carries both evidences
    M=h.shape[-1]//C; f=rw.field_f(M,K); a=rw.log_R(hc,gc,C); b=rw.log_R(h,g,C); a=jnp.broadcast_to(a,b.shape); return rw.logZ(a+b+f,K)-rw.logZ(a+f,K)
if sys.argv[1]=="enum":
    r=np.random.default_rng(0); D=6; h,g1,g2=[jnp.asarray(r.normal(0,1.2,D),jnp.float32) for _ in range(3)]; T=np.array(list(itertools.product([-1,1],repeat=D)),np.float32); v=r.normal(0,1,D); tv=np.tanh(v); pr=np.prod((1+tv*T)/2,1)
    def brute(gc,t,K,J=1.):   # every hub state; s summed: wheel weight is e^f prod(1+tanhJ tanh h tanh x) when y=+1, else 1
        M=2; f=rw.field_f(4,K); R=lambda x: np.prod((1+np.tanh(J)*np.tanh(np.asarray(h))*x).reshape(M,3),1); a,b=R(np.tanh(np.asarray(gc))),R(t); z=n=0
        for y in itertools.product([-1,1],repeat=4):
            w=np.exp(K*sum(y[i]*y[i+1] for i in range(3))); wn=w
            for i in range(4):
                if y[i]>0: w*=np.exp(f)*(a if i%2==0 else b)[i//2]; wn*=np.exp(f)*(a[i//2] if i%2==0 else 1)
            z+=w; n+=wn
        return -np.log(z/n)
    big_t=lambda K,gc: np.array([brute(gc,t,K) for t in T])
    for K in (0.,1.25):
        E1,E2=big_t(K,g1),big_t(K,g2); J0=np.array([brute(g1,t,K,0.) for t in T])
        code=-np.asarray(lad(h[None],g1[None],h[None],jnp.asarray(np.arctanh(T*(1-1e-7))),K))
        ev=float(lad(h[None],g1[None],h[None],jnp.asarray(v,jnp.float32)[None],K)[0]); lin=np.c_[np.ones(64),T]; dE=E1-E2; res=dE-lin@np.linalg.lstsq(lin,dE,rcond=None)[0]
        print(f"K={K} |code-brute| {abs(code-E1).max():.1e}  log mean_v e^-E {np.log((pr*np.exp(-E1)).sum()):.5f} vs evidence {ev:.5f}  mean e^-E {np.exp(-E1).mean():.5f}  max|E(ctx1)-E(ctx2)| {abs(dE).max():.4f}  part of the change that is not a tilt {res.var()/max(dE.var(),1e-30):.3f}  max|E| at J=0 {abs(J0).max():.1e}")
    # product of experts on SAME t and hubs: F depends only on eta sum and kappa sum
    sys.exit()
E=np.load(W/"sgns_distill_v1/runs/final_reads_K1.25_J1.0_gnews+v3_s0.npy").astype(np.float32); E=E*(2.**-13 if abs(E).max()>50 else 1); V=5000
X,ok=d.rows("gnews+v3",V); X=d.unit(X-X[ok].mean(0))*ok[:,None]; z=np.load(W/"sgns_vocab5k_v1/runs/data/vocab.npz"); words=z["words"][:V]; cnt=z["count"][:V]
S=np.memmap(W/"sgns_vocab5k_v1/runs/data/tok_dev.bin",np.uint16,"r"); S=np.asarray(S).astype(int)
r=np.random.default_rng(0); mid=[i for i in range(300,3000) if ok[i] and len(words[i])>3]; nn=np.argsort(-(X@X.T)-0,1)[:,1:11]
cN=np.bincount(S[S<V],minlength=V); cand=[i for i in mid if cN[i]>=8]; r.shuffle(cand); pairs=[]
while len(cand)>1 and len(pairs)<150:
    a=cand.pop(); j=next((k for k in range(len(cand)-1,-1,-1) if X[a]@X[cand[k]]<.05 and not set(nn[a])&set(nn[cand[k]])),None)
    if j is None: continue
    pairs.append((a,cand.pop(j)))
where={}; [where.setdefault(x,[]).append(i) for i,x in enumerate(S) if x<V]
idf=lambda c: np.log(cnt.sum()/cnt[c]); rows=[]
for a,b in pairs:
    for s,o in ((a,b),(b,a)):
        for p in r.permutation(where[s])[:4]:
            w=S[max(0,p-8):p+9]; l=[x for x in w if 100<=x<V and ok[x] and x not in(s,o)]
            if len(l)<3: continue
            l=np.array(l); ctx=l; near=np.setdiff1d(nn[l[np.argsort(-idf(l))[:3]]].ravel(),np.r_[nn[s],nn[o],s,o]); near=r.permutation(near)[:10]
            if len(near)<10: continue
            rows.append((s,o,l,near))
print("pseudo-word pairs",len(pairs),"occurrences",len(rows),flush=True)
E0=E-E.mean(0); pca=refs.pca(X.astype(np.float64),48,.5).astype(np.float32); pca*=E0.std()/pca.std()
s=np.array([x[0] for x in rows]); o=np.array([x[1] for x in rows]); Cd=np.stack([np.r_[nn[x[0]],nn[x[1]],x[3]] for x in rows]); perm=r.permutation(len(rows))
pool=lambda T: np.stack([(idf(x[2])[:,None]*T[x[2]]).sum(0)/idf(x[2]).sum() for x in rows]).astype(np.float32)
grp=np.array([min(x[0],x[1]) for x in rows])
def rep(name,sc):
    g,b_,c_=sc[:,:10,None],sc[:,None,10:20],sc[:,None,20:]; A=((g>b_)+.5*(g==b_)).mean((1,2)); B=((g>c_)+.5*(g==c_)).mean((1,2)); u=np.unique(grp); M=lambda q:np.array([q[grp==i].mean() for i in u]); a,b=M(A),M(B); print(f"{name:46s} right vs other sense {a.mean():.3f} ± {a.std()/len(u)**.5:.3f} | vs context-only words {b.mean():.3f} | mean {(a.mean()+b.mean())/2:.3f}",flush=True)

n=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9); LF=jax.jit(lad,static_argnums=4); SF=jax.jit(shared,static_argnums=4)
f=lambda F,w,G,K: np.asarray(F(jnp.asarray(w[:,None]),jnp.asarray(G[:,None]),jnp.asarray(w[:,None]),jnp.asarray(E[Cd]),K))
first=np.array([a for a,_ in pairs]); isA=np.isin(s,first)

def per(sc):
    g,b_,c_=sc[:,:10,None],sc[:,None,10:20],sc[:,None,20:]; q=(((g>b_)+.5*(g==b_)).mean((1,2))+((g>c_)+.5*(g==c_)).mean((1,2)))/2; return np.array([q[grp==i].mean() for i in np.unique(grp)])
mask=np.repeat(np.arange(16)<8,3); g=pool(E); R={}
def add(name,sc): rep(name,sc); R[name]=per(sc)
for tn,T in (("spin",E0),("PCA",pca)):
    A=np.where(isA[:,None],T[s],T[o]); B=np.where(isA[:,None],T[o],T[s]); w=np.where(mask,A,B); gg=pool(T); c=n(T[Cd])
    add(tn+" halves add .25",np.einsum("nd,nkd->nk",n(w)+.25*n(gg),c))
    pa,pb=(n(w*mask)*n(gg*mask)).sum(-1),(n(w*~mask)*n(gg*~mask)).sum(-1)
    for be in (2,5,20):
        q=1/(1+np.exp(-be*(pa-pb)))[:,None]; add(f"{tn} halves, host two-block softmax beta={be}",np.einsum("nd,nkd->nk",2*(q*w*mask+(1-q)*w*~mask),c))
    pa,pb=(n(A)*n(gg)).sum(-1),(n(B)*n(gg)).sum(-1)
    for be in (2,5,20): q=1/(1+np.exp(-be*(pa-pb)))[:,None]; add(f"{tn} TWO full vectors per word (2x table), beta={be}",np.einsum("nd,nkd->nk",q*n(A)+(1-q)*n(B),c))
A=np.where(isA[:,None],E[s],E[o]); B=np.where(isA[:,None],E[o],E[s]); w=np.where(mask,A,B)
for K in (0.,1.25): add(f"ladder K={K} x3",f(LF,w,3*g,K))
add("shared K=0 x3",f(SF,w,3*g,0.)); add("ladder K=1.25 x3 context SHUFFLED",f(LF,w,3*g[perm],1.25))
b0=R["ladder K=1.25 x3"]
for k,v in R.items(): dd=b0-v; print(f"  ladder - {k:50s} {dd.mean():+.3f}  pair SD {dd.std():.3f}")
# same t, same hubs: product of experts = adding natural parameters
D=6;q=np.random.default_rng(1);T6=np.array(list(itertools.product([-1,1],repeat=D)),float); J_=np.tanh(1.); a=J_*np.tanh(q.normal(0,1,(2,D))); fl=rw.field_f(2,1.25)
ll=np.log1p(a[:,None]*T6).sum(0).reshape(64,2,3).sum(-1); eta=np.arctanh(a).sum(0); kap=(.5*np.log1p(-a**2)).sum(0).reshape(2,3).sum(-1); l2=(eta*T6).reshape(64,2,3).sum(-1)+kap
LZ=lambda u: np.log(sum(np.exp(1.25*x*y+u[:,0]*(x>0)+u[:,1]*(y>0)) for x in(-1,1) for y in(-1,1)))
print("same-t same-hub model minus (eta,kappa)-addition, max abs",abs(LZ(ll+fl)-LZ(l2+fl)).max())
