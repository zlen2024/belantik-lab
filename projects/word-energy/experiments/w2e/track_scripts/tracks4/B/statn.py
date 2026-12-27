from lib import *; import contextlib; rw.field_f(32,1.25)
for M,pt in ((16,1),(16,0),(32,1),(32,0)):
    t0=time.time(); h,g=data(768,3,1.,M); Pr,_=exact(h,g["pos"],1.25)
    with (eng.patched(True,True) if pt else contextlib.nullcontext()): y=np.asarray(jax.jit(lambda k:trace(k,h,g["pos"],1.25,256,16,2048))(jax.random.key(5))).mean(0).T
    r=dict(kind="stat",M=M,engine="16-bit" if pt else "24-bit",slope=slope(Pr,y),bias=float((y-Pr).mean()),bias_se=float((y-Pr).mean(1).std()/768**.5),corr=corr(Pr,y),s=time.time()-t0); print(json.dumps(r),flush=True); open(HERE/"mix.jsonl","a").write(json.dumps(r)+"\n")
