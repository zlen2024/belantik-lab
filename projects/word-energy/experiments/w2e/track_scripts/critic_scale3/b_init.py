"""Chance level: J = 0 exact control (= untrained embedding) and shuffled control on OLD DEV, many seeds; K swap between training and readout."""
from common import *
for D in (8,32):
    g=np.array([gain(np.random.default_rng([s,1]).normal(0,.1,(2,1000,D)).astype(np.float32)) for s in range(24)])
    m=g.reshape(8,3).mean(1); print("init only D",D,"seed sd",g.std(ddof=1).round(4),"max|g|",abs(g).max().round(4),"seeds0-2",g[:3].round(4),"3-seed means",m.round(4),flush=True)
cf=[(0,.4),(1,.4),(2,.4)]; q=lambda *a,**k:None
e,_=TM.train_many(FIT,NOISE,cf,8,"wheel",J=0.,log=q); print("exact J=0 moved",abs(e[0]-np.random.default_rng([0,1]).normal(0,.1,(2,1000,8))).max())
for D,l in ((8,.4),(32,.28)):
    cf=[(s,l) for s in range(3)]
    e,_=TM.train_many(FIT,NOISE,cf,D,"wheel",shuffle=True,log=q); print("shuffled D",D,[round(gain(x),4) for x in e],flush=True)
    for K in (.5,0.):
        e,_=TM.train_many(FIT,NOISE,cf,D,"wheel",K=K,log=q); print("D",D,"lr",l,"train K",K,{f"read K{k}":[round(gain(x,K=k),4) for x in e] for k in (.5,0.)},flush=True)
