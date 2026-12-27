"""Hypothesis of the Lean lemma for the real gadget: sum over a,b,c = C exp(J s t) with y=+1, and constant with y=-1."""
from common import *
import itertools; q=rw.Q
for y in (1,-1):
    A={(s,t):sum(np.exp(q["a0"]*a-q["a0"]*b+q["al"]*(a+b)*(s+t)+q["ay"]*y*(a-b)+q["e"]*c*(s-t)) for a,b,c in itertools.product((1,-1),repeat=3)) for s in (1,-1) for t in (1,-1)}
    L={k:np.log(v) for k,v in A.items()}; m=np.mean(list(L.values())); print("y",y,"coupling",(L[1,1]+L[-1,-1]-L[1,-1]-L[-1,1])/4,"residual fields",(L[1,1]+L[1,-1]-L[-1,1]-L[-1,-1])/4,(L[1,1]+L[-1,1]-L[1,-1]-L[-1,-1])/4)
_,E,w,_,_=rw.graph(4,3,2,.5); D=8; S={tuple(sorted(x)) for x in E.tolist()}; ids={(i,2*D+3*i) for i in range(D)}|{(D+i,2*D+3*i+1) for i in range(D)}; print("s-a and t-b edges exist in placed graph:",ids<=S)
