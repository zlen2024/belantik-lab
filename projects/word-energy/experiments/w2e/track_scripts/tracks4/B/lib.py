import sys,os,json,time; from pathlib import Path
P=Path(__file__).resolve().parents[3]; W=P/"experiments/w2e"; HERE=Path(__file__).resolve().parent; sys.path[:0]=[str(W/"sgns_vocab5k_v1"),str(W/"sgns_count_v1"),str(W/"sgns_scale_v1"),str(P/"scripts")]
import big, eng, rw, rw_fast as F, jax, jax.numpy as jnp, numpy as np, equinox as eqx
c=3; V=5000
def data(N,seed,ctx,M,mult=1.):
    """word w, pooled TRAIN-side dev-token context, v+ (table neighbour of w), v- (table neighbour of a random word). No labels, no senses."""
    r=np.random.default_rng(seed); E=np.load(W/"sgns_distill_v1/runs/final_reads_K1.25_J1.0_gnews+v3_s0.npy").astype(np.float32)*2.**-13
    cnt=np.load(W/"sgns_vocab5k_v1/runs/data/vocab.npz")["count"][:V]; S=np.fromfile(W/"sgns_vocab5k_v1/runs/data/tok_dev.bin",np.uint16).astype(int); idf=np.log(cnt.sum()/cnt)
    X=E-E.mean(0); X/=np.linalg.norm(X,axis=1,keepdims=True); pos=np.flatnonzero((S>=300)&(S<3000)); w=[];G=[]
    while len(w)<N:
        p=r.choice(pos); q=S[max(0,p-8):p+9]; l=np.array([x for x in q if 100<=x<V and x!=S[p]],int)
        if len(l)<3: continue
        w.append(S[p]); G.append((idf[l,None]*E[l]).sum(0)/idf[l].sum())
    w=np.array(w); G=np.array(G,np.float32)*ctx; nb=lambda a: np.argsort(-(X[a]@X.T),1)[:,1:11][np.arange(N),r.integers(0,10,N)]
    vp=nb(w); vn=nb(r.integers(300,3000,N)); h,p,n,z=E[w]*mult,E[vp]*mult,E[vn]*mult,np.zeros((N,48),np.float32); G=G*mult
    if M==16: return h,dict(pos=p,neg=n)
    il=lambda a,b: np.stack([a.reshape(N,16,c),b.reshape(N,16,c)],2).reshape(N,96)      # even wheel = context, odd wheel = candidate
    return il(h,h),dict(pos=il(G,p),neg=il(G,n),null=il(G,z))
def exact(h,g,K):
    M=h.shape[1]//c; f=rw.field_f(M,K); P_=np.asarray(rw.marginals(rw.log_R(jnp.asarray(h),jnp.asarray(g),c)+f,K)); a,b,t=np.tanh(h),np.tanh(g),np.tanh(1.); z=1+t*a*b
    return P_,np.concatenate([(a+t*b)/z-a,(b+t*a)/z-b],1)
class Trace(F.Count):
    def init(self): return ()
    def __call__(self,prog,sf,sc,carry,it): return carry,jnp.concatenate([sf[i] for i in self.which])
def trace(key,h,g,K,samples,gap,warm=0):
    """hub states every `gap` sweeps from the same start as big.hub_reads. (samples, M, N) bool"""
    M=h.shape[1]//c; _,E,w,col,_=rw.graph(c,2,M,K); D=M*c; f=rw.node_fields(c,2,M,K,h,g).T; hubs=set(range(5*D,5*D+M))
    prog,bl=F.build(jax.random.fold_in(key,1),E.tolist(),w,col.tolist(),f,hubs,32,"xoshiro"); k=jax.random.split(key,len(bl)+1)
    st=[jax.random.bernoulli(q,jax.nn.sigmoid(2*f[np.array(b)])) for q,b in zip(k,bl)]; keep=tuple(j for j,b in enumerate(bl) if b[0] in hubs); obs=Trace(keep,())
    _,y=F.sample_with_observation(k[-1],prog,F.SamplingSchedule(warm,samples,gap),st,[],obs.init(),obs); return y[:,np.argsort(np.concatenate([bl[j] for j in keep]))]
def slope(x,y,cl=None):
    """regress sampled y on exact x (centred). SE by jackknife over 16 groups of the first axis."""
    f=lambda x,y: (lambda a,b:(a*b).sum()/(a*a).sum())(x-x.mean(),y-y.mean()); n=len(x); i=np.arange(n)*16//n; J=np.array([f(x[i!=k],y[i!=k]) for k in range(16)]); return float(f(x,y)),float(((J-J.mean())**2).sum()*15/16)**.5
corr=lambda x,y: float(np.corrcoef(x.ravel(),y.ravel())[0,1])
