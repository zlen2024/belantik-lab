"""inc.py '{"K":1.25,"J":1,"S":512,"sec":60,"kw":{...},"sc":1,"seed":0}' ...  : mean of pool.sampled over replicas against the exact pooled increment, same pairs."""
from common import *
def one(a):
    K,J,S,sec,kw,sc,seed = a.get("K",1.25),a.get("J",1.),a.get("S",512),a["sec"],a.get("kw",{}),a.get("sc",1),a.get("seed",0); rw.J = J; N,Rp = 256,4; D = 96
    f = np.load(O/"F96.npy")*sc; w,x,y,m = T(CF).draw(9,0); j = np.flatnonzero(m[0])[::max(1,m[0].sum()//N)][:N]; h,g,y = f[w[0][j]],f[x[0][j]],y[0][j]; t = lambda v: jnp.asarray(np.tile(v,(Rp,)+(1,)*(v.ndim-1))); hh,gg,yy = t(h),t(g),t(y)
    if J: e = np.asarray(exact_err(jnp.asarray(h),jnp.asarray(g),y,K)[1])
    else: e = np.full(N, np.nan)
    dx = np.asarray(exact_diff(jnp.asarray(h),jnp.asarray(g),S)); X = -e[:,None]*dx
    @jax.jit
    def go(k):
        r,d_,_ = pool.parts(k,hh,gg,yy,K,S,**kw); u = pool.sampled(k,hh,gg,yy,K,S,**kw); r = r.reshape(Rp,N).astype(jnp.float32); d_ = d_.reshape(Rp,N,-1).astype(jnp.float32)
        return r.sum(0),(r*r).sum(0),d_.sum(0),(d_*d_).sum(0),u.reshape(Rp,N,-1).astype(jnp.float32).sum(0),(u.reshape(Rp,N,-1).astype(jnp.float32)**2).sum(0),(u.reshape(Rp*N,-1)==-(r.reshape(-1,1)*d_.reshape(Rp*N,-1))).all()
    A = None; n = 0; q = 0; keys = jax.random.split(jax.random.key(700+seed),20000)
    with eng.patched(True,True):
        t0 = time.time()
        while time.time()-t0 < sec: v = [np.asarray(z,np.float64) for z in go(keys[q])]; assert v[-1]; A = v[:-1] if A is None else [p+z for p,z in zip(A,v)]; n += Rp; q += 1; t1 = t1 if q>1 else time.time()
    r,r2,dm,d2,u,u2 = [z/n for z in A]; cov = -(u + r[:,None]*dm)*n/(n-1); bi = np.random.default_rng(0).integers(0,N,(1000,N)); vr = (r2-r*r)*n/(n-1); vd = (d2-dm*dm)*n/(n-1)
    print(json.dumps(a),f"reps {n} s/call {(time.time()-t1)/max(q-1,1):.2f} int32 max|u| ok")
    pc = cov.mean(1)*0+(cov*np.sign(dx)).mean(1); nz = np.sqrt(vr[:,None]*vd).mean(); print(f"   err-count covariance (signed by d) as correlation {pc.mean()/nz:+.5f} z {pc.mean()/(pc.std()/N**.5):+.2f}; unsigned mean {cov.mean()/nz:+.5f} z {cov.mean()/(cov.mean(1).std()/N**.5):+.2f}")
    un_ = np.sqrt(((u2-u*u)*n/(n-1)).mean())
    if not J: print(f"   J=0: mean update {u.mean():+.3f}, noise-corrected RMS of the mean {np.sqrt(max((u*u).mean()-un_**2/n,0)):.2f} raw RMS {np.sqrt((u*u).mean()):.2f} expected from noise {un_/n**.5:.2f}; one-update SD {un_:.1f}; count diff mean {dm.mean():+.4f} of S={S}"); rw.J = 1.; return
    num,den = (X*u).sum(1),(X*X).sum(1); b = [num[i].sum()/den[i].sum() for i in bi]; nd,dd = (dx*dm).sum(1),(dx*dx).sum(1); bd = [nd[i].sum()/dd[i].sum() for i in bi]; be = [(e*r)[i].sum()/(e*e)[i].sum() for i in bi]
    c1 = np.corrcoef(X.ravel(),u.ravel())[0,1]; sv = (u*u).mean()-(u.mean())**2; rel = 1-un_**2/n/sv
    print(f"   update slope {num.sum()/den.sum():.4f} +- {np.std(b):.4f} corr {c1:.4f} (noise-corrected {c1/np.sqrt(rel):.4f}) | error slope {(e*r).sum()/(e*e).sum():.4f} +- {np.std(be):.4f} | count slope {nd.sum()/dd.sum():.4f} +- {np.std(bd):.4f} | exact RMS {np.sqrt((X*X).mean()):.1f} one-update SD {un_:.1f}")
    g1 = y>0; print("   slope y=0:", round(num[~g1].sum()/den[~g1].sum(),4), "y>0:", round(num[g1].sum()/den[g1].sum(),4), flush=True)
for a in sys.argv[1:]: one(json.loads(a))
