# TEST-2 post-hoc: exact expected read, uncoupled host comparison, sign-only, PCA rivals; plus bit-exact rerun of seed-0 pick (THRML) with "rerun"
import sys, time; from pathlib import Path; T0=time.time(); X_=Path(__file__).resolve().parents[3]/"experiments/w2e/context_rows_v1"; sys.path.insert(0,str(X_)); av=sys.argv[1:]; sys.argv=["rword.py","none","dev"]
from rword import *; sys.path.insert(0,str(W/"spin_read_v1")); import readout as ro
P=RP("test2"); I=P.ev; N=len(I); i=np.arange(N); sd=int(av[0]); E=table("reads",1.25,sd); lab=P.clusters(sd)
U_=lambda x:(n(x)*.8*48**.5).astype(np.float32); Gt=pool(E,P.ctx); mu=Gt.mean(0); f=lambda c:U_(pool(E,c)-mu); L_,R_,F_=f(P.Lf),f(P.Rt),f(P.Fr)
H2=np.load(RUN/f"rows_rword2_rows_K1.25_s{sd}.npy")*LSB; C=U_(P.cm(Gt,lab)-mu).reshape(-1,48); Hr=U_(H2).reshape(-1,48); saved=np.load(RUN/f"spinreal_test2_s{sd}_thrml.npz")
def U(S): dg=np.diag(S)[:,None]; u=(((dg>S)+.5*(dg==S))*P.same).sum(1)/P.same.sum(1); return np.bincount(I,u,P.NP)/np.bincount(I,minlength=P.NP)
rng=np.random.default_rng(7)
def bits(h,m): return (2*rng.binomial(m,1/(1+np.exp(-2*h.astype(np.float64))))-m)            # spin sums of m independent samples
if av[1]=="post":
    th=np.tanh; sg=lambda x:np.sign(x+1e-9)
    def arm(pa,pb,sa,sb,g=L_): k=(np.einsum("nd,nd->n",pa(C)[2*I+1],pb(g))>np.einsum("nd,nd->n",pa(C)[2*I],pb(g))).astype(int); return k,U(sa(Hr)[2*I+k]@sb(R_).T)
    k0,u0=arm(th,th,th,th); print(f"seed {sd} saved THRML {saved['rows'].mean():.4f} | exact expected read {u0.mean():.4f}")
    k,u=arm(n,n,n,n); print(f"  plain cosine {u.mean():.4f}")
    k,u=arm(sg,n,sg,n); print(f"  row by sign only {u.mean():.4f}")
    # uncoupled spins: s ~ row field, t ~ other field, independent; host counts agreements s_i==t_i sample by sample
    for mp,ms in ((1024,256),(64,16),(16,4)):
        def agree(a,b,m): p=.5*(1+th(a.astype(np.float64))*th(b.astype(np.float64))); return rng.binomial(m,p).sum(-1)
        k=(agree(C[2*I+1],L_,mp)>agree(C[2*I],L_,mp)).astype(int); S=np.full((N,N),np.nan)
        x,y=np.nonzero(P.same|np.eye(N,dtype=bool)); S[x,y]=np.concatenate([agree(Hr[2*I[x[q:q+20000]]+k[x[q:q+20000]]],R_[y[q:q+20000]],ms) for q in range(0,len(x),20000)]); S=np.where(np.isnan(S),0,S); print(f"  uncoupled, host compares bits, {mp}/{ms} samples: U {U(S).mean():.4f} same pick as exact {np.mean(k==k0):.3f}",flush=True)
    c2=n(P.cm(P.G200,lab)-P.m200); q=np.einsum("nd,nkd->nk",n(pool(p200,P.Lf)-P.m200),c2[I]).argmax(1); w1=n(pca[P.w]); P2=P.protos(pca,lab,w1); m2=pool(pca,P.ctx).mean(0); Rn=n(pool(pca,P.Rt)-m2); g=n(pool(pca,P.Lf)-m2)
    print(f"  two vectors pca48 {P.U(P2[I,q],Rn).mean():.4f} context only pca48 {P.U(g,Rn).mean():.4f} context+two {P.U(g+.5*P2[I,q],Rn).mean():.4f}")
    z=(Hr[2*I+k0]); print(f"  spin table: context {P.U(n(L_),n(R_)).mean():.4f} + valley x.25/.5/1", [round(P.U(n(L_)+a*n(z),n(R_)).mean(),4) for a in(.25,.5,1)])
else:
    key=jax.random.key(900+sd); t=time.time(); x=ro.sampled(jax.random.fold_in(key,1),C,L_,np.r_[2*I,2*I+1],np.r_[i,i],1024); k=(x[N:]>x[:N]).astype(int); m=np.bincount(I,k,P.NP)/np.bincount(I,minlength=P.NP); print("THRML pick rerun",round(time.time()-t),"s; dtype",x.dtype,"ties",(x[N:]==x[:N]).sum(),"of",N,"| minority equal to saved:",np.array_equal(np.minimum(m,1-m),saved["rows|minority"]),flush=True)
    e=ro.exact(C,L_,np.r_[2*I,2*I+1],np.r_[i,i]); print("agreement of sampled pick with exact expected",np.mean(k==(e[N:]>e[:N])))
    a,b=np.nonzero(P.same|np.eye(N,dtype=bool)); s=ro.sampled(jax.random.fold_in(key,2),Hr,R_,2*I[a]+k[a],b,256).astype(float); S=np.full((N,N),np.nan); S[a,b]=s; dg=np.diag(S)[:,None]; print("tied comparisons",np.nansum((dg==S)*P.same)/P.same.sum()); S=np.where(np.isnan(S),0,S); u=U(S); print("U rerun",u.mean(),"max diff to saved",abs(u-saved["rows"]).max(),round(time.time()-t),"s")
