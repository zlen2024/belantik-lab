from common import *
def main(name):
    z = np.load(O/f"tr_{name}.npz"); A,B,n,P,y = z["A"],z["B"].astype(float),int(z["n"]),z["P"],z["y"]; TT = len(A); s = A.sum(1).T; q = P.sum(1); N = len(q)   # s: (N,TT) mean hub sum
    r = np.random.default_rng(0); bi = r.integers(0,N,(2000,N)); sl = lambda a,b: (lambda x: (x*b[...]).sum(-1)/(x*x).sum(-1))(a-a.mean(-1,keepdims=True))
    C = B-s[:,:,None]*s[:,None,:]                    # within-pair covariance over time (biased by n/(n-1))
    C *= n/(n-1); print(f"== {name}: reps {n}, N {N}; SD over pairs of exact hub sum {q.std():.2f} of 32")
    c0 = C[:,22:,22:].mean(0); v = np.diag(c0).mean(); ac = [np.mean(np.diag(c0,k))/v for k in range(16)]; print("acf of hub sum at lag 32k:", np.round(ac[:13],3), "tau_int sweeps ~", round(32*(1+2*sum(a for a in ac[1:] if a>.02)),0) )
    hb = (A/1.-P.T[None]); 
    for t in (0,1,3,7,11,15,23,43): e = s[:,t]-q; b = [sl(q[i],s[i,t]) for i in bi]; print(f"  sweep {32*(t+1):5d}: bias/32 {e.mean()/32:+.4f} +- {e.std()/N**.5/32:.4f}  slope {sl(q,s[:,t]):.3f} +- {np.std(b):.3f}")
    for w,R,g in ((512,8,128),(512,4,128),(512,2,128),(256,8,128),(256,4,128),(256,2,128),(256,8,64),(512,8,64),(512,4,64),(256,4,64),(256,2,64),(128,4,64),(1024,1,32),(512,1,32),(256,1,32)):
        t = w//32-1+np.arange(R)*g//32; m = s[:,t].mean(1); V = C[:,t][:,:,t].mean((1,2)); b = np.array([sl(q[i],m[i]) for i in bi]); e = 8*m-32*y; x = 8*q-32*y; be = [(x[i]*e[i]).sum()/(x[i]**2).sum() for i in bi]; h = (A[t].mean(0).T-P).mean(0); hs = (A[t].mean(0).T-P).std(0)/N**.5
        rel = ((x**2).mean())/((x**2).mean()+64*V.mean()); print(f"  warm {w} reads {R} gap {g} sweeps {w+(R-1)*g:5d}: hub-sum slope {sl(q,m):.3f} +- {b.std():.3f} | error slope with target {(x*e).sum()/(x*x).sum():.3f} +- {np.std(be):.3f} corr {np.corrcoef(x,e)[0,1]:.4f} | bias {(m-q).mean()/32:+.4f} | hub max|bias| {abs(h).max():.4f} max|z| {abs(h/hs).max():.1f} | noise var / one ideal read {V.mean()/v:.3f} | 1-update reliability {rel:.3f}")
    print("  y mean", y.mean(), "error SD (hubs)", (q-4*y).std())
for a in sys.argv[1:]: main(a)
