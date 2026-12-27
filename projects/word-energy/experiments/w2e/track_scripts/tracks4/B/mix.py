from lib import *; M,K,ctx,mult=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]) if len(sys.argv)>4 else 1.; t0=time.time(); rw.field_f(M,K)
out=dict(kind="mix",M=M,K=K,ctx=ctx,mult=mult)
with eng.patched(True,True):
    # stationary: long chains, integrated autocorrelation and effective number of 8 reads
    N=192; h,g=data(N,1,ctx,M,mult); Pr,_=exact(h,g["pos"],K); y=np.asarray(jax.jit(lambda k:trace(k,h,g["pos"],K,2048,4,2048))(jax.random.key(1))).astype(np.float32)   # thin 4: 8192 sweeps
    q=Pr.T[None]; z=y-q; v=(z*z).mean((0,2)); L=600; nf=4096; Fz=np.fft.rfft(z,nf,axis=0); ac=np.fft.irfft((Fz*Fz.conj()).real,nf,axis=0)[:L]/(2048-np.arange(L))[:,None,None]
    A=ac.mean(2)/v[None]                                   # rho per hub, exact mean removed
    def tau(r): 
        t=1.
        for l in range(1,L):
            t2=1+2*r[1:l+1].sum()
            if 4*l>=5*(t2*4-3)/1. or l==L-1: return 1+ (t2-1)*4, l*4
    R=A.mean(1); out["tau"],out["window"]=map(float,tau(R)); ta=np.array([tau(A[:,b])[0] for b in range(M)])
    if M==32: out["tau_even"],out["tau_odd"]=float(ta[::2].mean()),float(ta[1::2].mean())
    out["tau_max_hub"]=float(ta.max()); o=np.arange(8)
    for gap in (16,32,64,128,256): s=1+2*sum((1-j/8)*R[j*gap//4] for j in range(1,8)); out[f"neff8_gap{gap}"]=float(8/s)
    out["rho"]={str(l*4):round(float(R[l]),4) for l in (4,16,32,64,128,256)}; out["stationary_slope"]=slope(Pr,y.mean(0).T); out["t_stat"]=time.time()-t0
    # transient from the real start
    N=1024; h,g=data(N,2,ctx,M,mult); Pr,_=exact(h,g["pos"],K); fn=jax.jit(lambda k:trace(k,h,g["pos"],K,80,16)); s=sum(np.asarray(fn(jax.random.key(10+i))).astype(np.float32) for i in range(6))/6
    # snapshot j is after 16*(j+1) sweeps (THRML: first sample after warm-up, then every gap) -> checked in the text
    for w in (64,128,256,512,1024): m=s[w//16-2:w//16+3].mean(0).T; out[f"snap{w}"]=[*slope(Pr,m),float((m-Pr).mean())]
    for w,gp in ((128,128),(256,128),(512,64),(256,64)): m=s[[(w+gp*j)//16-1 for j in range(8) if (w+gp*j)//16-1<80]].mean(0).T; out[f"reads_w{w}_g{gp}"]=[*slope(Pr,m),float((m-Pr).mean())]
out["exact_sd"]=float(Pr.std()); out["mean_P"]=float(Pr.mean()); out["seconds"]=time.time()-t0; print(json.dumps(out)); open(HERE/"mix.jsonl","a").write(json.dumps(out)+"\n")
