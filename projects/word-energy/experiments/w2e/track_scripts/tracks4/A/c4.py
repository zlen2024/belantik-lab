from c1 import *
E=table(0); H=np.load(O/"H_r1_s0_400.npy"); print("r1 |h| at clip",(abs(H)>2.39).mean(),"std",H.std())
for nm,kw in (("r1 loss, plain sgd lr 4",dict(lr=4.)),("0/1 weight (hinge), sgd lr 2",dict(lr=2.,beta=200.,margin=.1))):
    H=train(E,seed=0,steps=400,sgd=1,**kw); print("at clip",(abs(H)>2.39).mean()); ev(nm,H,E,ctx=("true","shuf"))
