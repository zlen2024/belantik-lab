import sys; sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from lib import *
E=table(0); show("ORACLE hand split",hand(E),E,ctl=True); show("ORACLE hand split all pairs",hand(E),E,half=None); show("ORACLE mean field",avg(E),E)
show("random",np.random.default_rng(0).normal(0,.5,(NP,48)).astype(np.float32),E)
h=train(E,steps=600,log=200); show("R1",h,E,ctl=True)
h=train(E,steps=600,log=200,H0=hand(E)); show("R1 from ORACLE hand split",h,E,ctl=True)
