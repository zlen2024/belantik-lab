s=open("student.py").read()
s=s.replace('''def purity(''','''def ladF(hh,gc,h2,g,K):
    """same as lad, but the no-candidate logZ is computed once per occurrence"""
    M=16; f=rw.field_f(2*M,K); a=rw.log_R(hh,gc,C); b=rw.log_R(h2,g,C); u=lambda a,x: jnp.stack([a,x],-1).reshape(*x.shape[:-1],2*M)+f
    return rw.logZ(u(jnp.broadcast_to(a,b.shape),b),K)-rw.logZ(u(a,jnp.zeros_like(a)),K)
def sharedF(hh,gc,h2,g,K):
    M=16; f=rw.field_f(M,K); a=rw.log_R(hh,gc,C); b=rw.log_R(h2,g,C); return rw.logZ(a+b+f,K)-rw.logZ(a+f,K)
def purity(''',1).replace('fn=lad if mode=="lad" else shared','fn=ladF if mode=="lad" else sharedF')
open("student.py","w").write(s)
