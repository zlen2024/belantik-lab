# compare.ring_sim defects + tau at fixed K when all rings are even
import sys;sys.path.insert(0,sys.argv[1]);import numpy as np,compare as C,graphs as G
for D,c in((14,7),(28,7),(63,7),(64,4)):print('structure ring_of_y',D,c,G.structure(G.ring_of_y(D,c)))
r=np.random.default_rng(0);H=r.normal(0,.7,64);Gm=.3*H+r.normal(0,.6,64)
h,g=H[:14],Gm[:14];R=(1+C.T*np.tanh(h)*np.tanh(g)).reshape(-1,7).prod(1)
print('M=2,K=1 exact single edge',C.ring_exact(R,1.),'exact doubled edge',C.ring_exact(R,2.),'sim',C.ring_sim(h,g,7,1.))
for K in(.5,1.):
  for D in(16,32,64):
    R=(1+C.T*np.tanh(H[:D])*np.tanh(Gm[:D])).reshape(-1,4).prod(1);print('K',K,'D',D,'c4 exact',round(C.ring_exact(R,K),3),'sim,tau',C.ring_sim(H[:D],Gm[:D],4,K,900,200),flush=True)
