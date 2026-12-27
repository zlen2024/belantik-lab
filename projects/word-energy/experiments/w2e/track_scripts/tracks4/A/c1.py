from clean import *
def wta(hh,g,v,key):   # recipe 3: two contiguous halves compete on the CONTEXT evidence; batch median = conscience, so both halves win half the time
    a=lib.lR(hh,jnp.tanh(g)); q=a[:8].sum(0)-a[8:].sum(0); win=q>jnp.median(q,-1,keepdims=True); m=jnp.asarray(mask); return hh*jnp.where(win[...,None],m,~m)
J=dict(ref=0,r1={},near=dict(near=16),wta=dict(near=16,wta=wta),far=dict(near=16,far=8),wta1=dict(wta=wta),sh=dict(F=S_sh,K=0.),shuf=dict(shuffle=1),hand={})
if __name__=="__main__":
    E=table(int(sys.argv[1])); sd=int(sys.argv[1]); st=int(sys.argv[2])
    for n in sys.argv[3:]:
        if n=="ref": ev("ORACLE hand split",handc(E),E); ev("ORACLE hand, shared K0",handc(E),E,S_sh,0.); ev("ORACLE mean field",avgc(E),E); ev("ORACLE one word only (A)",E[AB[:,0]],E,ctx=("true",)); continue
        kw=dict(J[n]); 
        if n=="hand": kw["H0"]=handc(E)
        H=train(E,seed=sd,steps=st,**kw); np.save(O/f"H_{n}_s{sd}_{st}.npy",H); F,K=(S_sh,0.) if n[:2]=="sh" and n!="shuf" else (S_lad,1.25); ev(n,H,E,F,K)
