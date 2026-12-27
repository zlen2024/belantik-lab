# finite-chain THRML-like check (numpy block Gibbs, full gadget) for ring-of-wheels c=4 D=32 on trained embeddings, FIT-like pairs drawn from vocab
import sys;sys.path.insert(0,sys.argv[1]);sys.path.insert(0,sys.argv[2]);import numpy as np,compare as C
from data import OUT
K=float(sys.argv[3]);f=float(sys.argv[4]);e=np.load(sys.argv[5])['emb'];z=np.load(OUT);r=np.random.default_rng(3);n=300
pos=z['fit_pairs'][r.integers(0,len(z['fit_pairs']),n)];neg=r.choice(1000,n,p=z['noise']);lab=r.random(n)<1/6
h=e[0][pos[:,0]];g=e[1][np.where(lab,pos[:,1],neg)];D=32;c=4;M=8;Q=C.Q
R=np.log1p(C.T*np.tanh(h)*np.tanh(g)).reshape(n,M,c).sum(2)+f
import itertools
Y=np.array(list(itertools.product((1,0),repeat=M)));wall=(Y!=np.roll(Y,1,1)).sum(1)
lw=R@Y.T-2*K*wall;p=np.exp(lw-lw.max(1,keepdims=True));p/=p.sum(1,keepdims=True);Pb=p@Y
sp=lambda F:np.where(r.random(F.shape)<1/(1+np.exp(-2*np.clip(F,-200,200))),1.,-1.)
def chain(W,S,reps):
    H,G=np.repeat(h,reps,0),np.repeat(g,reps,0);N=len(H);y=np.repeat(np.where(r.random((N,1))<1/6,1.,-1.),M,1);cp=np.arange(D)//c;ev=np.arange(M)%2==0
    s,t=sp(H),sp(G);a=b=k=s*0;acc=0;base=f/2+c*(-.5*np.log(np.cosh(.5))+Q['yb'])
    for i in range(W+S):
        for q in(ev,~ev):
            ed=q[cp];yd=y[:,cp]
            a=np.where(ed,sp(Q['al']*(s+t)+Q['ay']*yd+Q['a0']),a);b=np.where(ed,sp(Q['al']*(s+t)-Q['ay']*yd-Q['a0']),b);k=np.where(ed,sp(Q['e']*(s-t)),k)
            F=Q['al']*(a+b);s2,t2=sp(H+F+Q['e']*k),sp(G+F-Q['e']*k)
            y2=sp(base+Q['ay']*(a-b).reshape(N,M,c).sum(2)+K*(np.roll(y,1,1)+np.roll(y,-1,1)))
            s=np.where(ed,s,s2);t=np.where(ed,t,t2);y=np.where(q,y,y2)
        if i>=W:acc=acc+(y>0)
    return (acc/S).reshape(n,reps,M)
l=lab[:,None]
for W,S in((16,32),(64,128)):
    q=chain(W,S,4);ex=(Pb-l)[:,None];est=q-l[:,None]
    pr=np.repeat(np.array([[1/6]]),n,0)[:,None]  # null: y ignores the pair
    dev=Pb-Pb.mean();print('K',K,'warm/samp',W,S,'slope coef %.3f'%((est*ex).sum()/(4*(ex**2).sum())),'| slope of P across pairs %.3f'%(((q.mean(1)-q.mean())*dev).sum()/(dev**2).sum()),'| noise rms %.3f'%np.sqrt(((q-Pb[:,None])**2).mean()),'sd(P) %.5f meanP %.4f allequal %.3f se %.3f'%(Pb.std(),Pb.mean(),(p*(wall==0)).sum(1).mean(),((q.mean(1)-q.mean())-(Pb-Pb.mean())).std()/Pb.std()/np.sqrt(n)),flush=True)
