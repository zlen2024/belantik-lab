"""Valleys of ONE word under ONE sentence, hub ladder of W2E_CONTEXT_PLAN section 1.  Reusable:  valley(fields, contexts, ...)
 fields   (n, D) fields h_w, D = 48, 3 per wheel;   contexts (n, D) host-pooled context fields g_c (already scaled; zeros = no context)
Three definitions, all exact energies of the same model (J = 1):
 spin  E_{w|c}(t) over the 48 context spins, single-spin-flip steepest descent from fixed common starts
 hub   E_{w|c}(y) over the 32 hub spins (t and word spins summed out), same descent. Valley = which wheels are on
 word  E_{w|c}(v) = -S(v|w,c) over vocabulary words, moves only to one of k teacher neighbours. Valley = word with no lower neighbour
[proof] spin: -E = logZ(u(t)) - const, u_d(b) = f + sum_i log(1 + tanhJ tanh h_i t_i), d logZ/d u_d(b) = P(hub on) > 0, so flipping t_i to sign(h_i)
always lowers E. For EVERY context, K and M there is exactly one local minimum, t* = sign(h_w): it cannot move."""
import sys; from pathlib import Path; import numpy as np
P=Path(__file__).resolve().parents[3]; sys.path[:0]=[str(P/"experiments/w2e/sgns_scale_v1")]
import rw; TJ=float(np.tanh(1.)); C=3
def logZ(u,K):  # numpy float64, (..., M)
    a=np.zeros(u.shape[:-1]); b=u[...,0].copy()                    # log weight of hub = -1, +1
    for i in range(1,u.shape[-1]): a,b=np.logaddexp(a+K,b-K),np.logaddexp(a-K,b+K)+u[...,i]
    return np.logaddexp(a,b)-K*(u.shape[-1]-1)
def hub_p(u,K):  # P(hub on), forward-backward
    M=u.shape[-1]; F=np.zeros(u.shape+(2,)); B=np.zeros(u.shape+(2,)); F[...,0,1]=u[...,0]
    for i in range(1,M): a,b=F[...,i-1,0],F[...,i-1,1]; F[...,i,0]=np.logaddexp(a+K,b-K); F[...,i,1]=np.logaddexp(a-K,b+K)+u[...,i]
    for i in range(M-2,-1,-1): a,b=B[...,i+1,0],B[...,i+1,1]+u[...,i+1]; B[...,i,0]=np.logaddexp(a+K,b-K); B[...,i,1]=np.logaddexp(a-K,b+K)
    s=F+B; return 1/(1+np.exp(s[...,0]-s[...,1]))
lr=lambda x: np.log1p(x).reshape(*x.shape[:-1],-1,C).sum(-1)
def u_of(h,g,d,K):  # ladder fields; d = evidence on candidate hubs
    M=h.shape[-1]//C; a=lr(TJ*np.tanh(h)*np.tanh(g)); a,d=np.broadcast_arrays(a,d); return np.stack([a,d],-1).reshape(*a.shape[:-1],2*M)+rw.field_f(2*M,K)
def E_spin(h,g,t,K): d=lr(TJ*np.tanh(h)*t); return logZ(u_of(h,g,np.zeros(d.shape),K),K)-logZ(u_of(h,g,d,K),K)
def starts(n,m,seed=11): s=np.random.default_rng(seed).choice([-1.,1.],(n,m)); s[0]=-1; s[1]=1; return s
def descend_spin(h,g,T,K,steps=200):
    """h, g (n,D), T (s,D) -> end states (n,s,D). One flip per step, the flip that lowers E most (exact deltas from hub marginals)."""
    a=(TJ*np.tanh(h))[:,None]; t=np.broadcast_to(T,(len(h),)+T.shape).copy(); up=0
    for _ in range(steps):
        p=np.repeat(hub_p(u_of(h[:,None],g[:,None],lr(a*t),K),K)[...,1::2],C,-1); gain=np.log1p(p*((1-a*t)/(1+a*t)-1)); i=gain.argmax(-1); m=np.take_along_axis(gain,i[...,None],-1)[...,0]>1e-13
        if not m.any(): break
        x,y=np.nonzero(m); t[x,y,i[m]]*=-1; up+=1
    return t
def U_hub(u,y,K): return -(K*(y[...,1:]*y[...,:-1]).sum(-1)+(u*(y>0)).sum(-1))
def descend_hub(u,Y,K,steps=200):
    y=np.broadcast_to(Y,(len(u),)+Y.shape).copy(); u=u[:,None]
    for _ in range(steps):
        n=np.zeros(y.shape); n[...,1:]+=y[...,:-1]; n[...,:-1]+=y[...,1:]; gain=-y*(2*K*n+u); i=gain.argmax(-1); m=np.take_along_axis(gain,i[...,None],-1)[...,0]>1e-12
        if not m.any(): break
        a,b=np.nonzero(m); y[a,b,i[m]]*=-1
    return y
def ground_hub(u,K):  # Viterbi: true lowest hub state
    n,M=u.shape; s=np.zeros((n,2)); s[:,1]=u[:,0]; bk=[]; W=K*np.array([[1.,-1.],[-1.,1.]])
    for i in range(1,M): q=s[:,:,None]+W; b=q.argmax(1); bk.append(b); s=q.max(1); s[:,1]+=u[:,i]
    y=np.zeros((n,M),int); y[:,-1]=s.argmax(1)
    for i in range(M-2,-1,-1): y[:,i]=bk[i][np.arange(n),y[:,i+1]]
    return 2.*y-1
def gibbs(h,g,K,sweeps=300,chains=32,seed=0,keep=1):
    """two-block Gibbs of (hubs, t) at beta = 1 with odd/even hub updates; returns last t (n,chains,D) and mean P(d hub on) over the second half"""
    r=np.random.default_rng(seed); h=h[:,None].astype(np.float32); a=TJ*np.tanh(h); f=np.float32(rw.field_f(2*h.shape[-1]//C,K)); ua=lr(a*np.tanh(g[:,None]))+f; n,M=len(h),h.shape[-1]//C
    y=np.broadcast_to(starts(chains,2*M)[None],(n,chains,2*M)).astype(np.float32).copy(); sg=lambda x: 1/(1+np.exp(-x)); ac=0
    for q in range(sweeps):
        on=np.repeat(y[...,1::2]>0,C,-1); t=np.where(r.random(on.shape,np.float32)<.5*(1+a*on),1,-1).astype(np.float32); ud=lr(a*t)+f
        for z,uu in ((0,ua),(1,ud)):
            nb=np.zeros((n,chains,M),np.float32)
            if z==0: nb+=y[...,1::2]; nb[...,1:]+=y[...,1:-1:2]
            else: nb+=y[...,0::2]; nb[...,:-1]+=y[...,2::2]
            y[...,z::2]=np.where(r.random(nb.shape,np.float32)<sg(2*K*nb+uu),1,-1)
        if q>=sweeps//2: ac=ac+(y[...,1::2]>0)
    return t,(ac/(sweeps-sweeps//2)).mean(1)
def logZ_mult(w,K):
    """same as logZ(log w, K) up to the constant shared by numerator and denominator; w = list of M hub weights e^u, no logs inside the loop"""
    k=np.exp(K); r=w[0]; z=1.
    for x in w[1:]: q=k+r/k; z=z*q; r=x*(1/k+k*r)/q
    return np.log(z*(1+r))
def score_words(h,g,F,K,kind="ladder",chunk=20):
    """S(v|w,c) for every row of F (V,D) -> (n,V), exact"""
    tv=np.tanh(F); out=[]; M=h.shape[1]//C
    for o in range(0,len(h),chunk):
        a=TJ*np.tanh(h[o:o+chunk]); e=np.exp(lr(a*np.tanh(g[o:o+chunk])))[:,None]; b=[np.prod([1+a[:,None,C*m+i]*tv[None,:,C*m+i] for i in range(C)],0) for m in range(M)]; one=np.ones((len(a),1))
        if kind=="ladder": f=np.exp(rw.field_f(2*M,K)); mk=lambda b: [x for m in range(M) for x in (f*e[...,m],f*b[m])]
        else: f=np.exp(rw.field_f(M,K)); mk=lambda b: [f*e[...,m]*b[m] for m in range(M)]
        out.append((logZ_mult(mk(b),K)-logZ_mult(mk([one]*M),K)).astype(np.float32))
    return np.concatenate(out)
def word_valleys(S,nbr,ban):
    """S (n,V) scores (energy = -S), nbr (V,k) allowed moves, ban list of banned nodes per row -> root (n,V): valley reached from every start word, -1 banned"""
    out=np.empty(S.shape,np.int32); V=S.shape[1]; me=np.arange(V)
    for j,s in enumerate(S):
        s=s.copy(); s[ban[j]]=-1e9; q=s[nbr]; b=q.argmax(1); nx=np.where(q[me,b]>s,nbr[me,b],me)
        while True:
            n2=nx[nx]
            if (n2==nx).all(): break
            nx=n2
        nx[ban[j]]=-1; out[j]=nx
    return out
def valley(fields,contexts,K=1.25,words=None,nbr=None,ban=None,n_starts=16):
    """-> dict(spin=(n,s,D) end states, hub=(n,s,32) end states, hub_ground=(n,32), word=(n,V) valley root of every start word, S=(n,V))"""
    h,g=np.asarray(fields,float),np.asarray(contexts,float); M=h.shape[1]//C; u=u_of(h,g,np.zeros((len(h),M)),K)
    r=dict(spin=descend_spin(h,g,starts(n_starts,h.shape[1]),K),hub=descend_hub(u,starts(64,2*M),K),hub_ground=ground_hub(u,K))
    if words is not None: r["S"]=score_words(h,g,words,K); r["word"]=word_valleys(r["S"],nbr,ban if ban is not None else [[]]*len(h))
    return r
