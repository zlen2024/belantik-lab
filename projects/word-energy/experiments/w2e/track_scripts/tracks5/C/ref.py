"""independent exact reference from the real edge list and fields: sum out s,t,a,b,c (32 states per dimension) and relays, then a float64 transfer matrix over hubs.  Compared with rw.marginals."""
from common import *; import itertools
K = 1.25; D, M = 96, 32; f = np.load(O/"F96.npy"); w,x,y,m = T(CF).draw(9, 0); w,x = w[0][:200], x[0][:200]
for sc in (1., 2.):
    h,g = f[w]*sc, f[x]*sc; names,E,W,_,_ = rw.graph(3,2,M,K); ix = {n:i for i,n in enumerate(names)}; F0 = np.asarray(rw.node_fields(3,2,M,K,jnp.asarray(h),jnp.asarray(g)), np.float64); A = {}
    for (u,v),q in zip(E,W): A[u,v] = A[v,u] = float(q)
    left = len(E); st = np.array(list(itertools.product([-1,1],repeat=5)), float); lw = np.stack([-F0[:,5*D:5*D+M], F0[:,5*D:5*D+M]],-1)
    for q in range(D):
        n = [ix[k+str(q)] for k in "stabc"]; Y = 5*D+q//3; e = F0[:,n]@st.T
        for i,j in itertools.combinations(range(5),2):
            if (n[i],n[j]) in A: e = e + A[n[i],n[j]]*st[:,i]*st[:,j]; left -= 1
        ey = sum(A.get((n[i],Y),0)*st[:,i] for i in range(5)); left -= sum((n[i],Y) in A for i in range(5))
        for s,v in enumerate((-1,1)): lw[:,q//3,s] += np.logaddexp.reduce(e+v*ey,1)
    H = [];
    for b in range(M-1): r = ix[f"r{b}_0"]; j1,j2 = A[5*D+b,r], A[r,5*D+b+1]; left -= 2; H.append(np.array([[2*np.cosh(j1*u+j2*v) for v in (-1,1)] for u in (-1,1)]))
    assert left == 0; p = np.exp(lw-lw.max(-1,keepdims=True)); fw = [p[:,0]]; bw = [np.ones((len(p),2))]
    for b in range(1,M): v = (fw[-1]@H[b-1])*p[:,b]; fw.append(v/v.sum(1,keepdims=True))
    for b in range(M-1,0,-1): v = (p[:,b]*bw[0])@H[b-1].T; bw.insert(0, v/v.sum(1,keepdims=True))
    q = np.stack(fw,1)*np.stack(bw,1); q = q[...,1]/q.sum(-1); r = np.asarray(exact_err(jnp.asarray(h),jnp.asarray(g),0,K)[0]); print("scale",sc,"max |edge-list exact - rw.marginals|", abs(q-r).max(), "P range", q.min(), q.max(), "SD over pairs of hub mean", q.mean(1).std())
