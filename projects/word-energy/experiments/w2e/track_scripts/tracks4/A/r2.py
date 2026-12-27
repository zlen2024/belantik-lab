import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lib import *
E=table(0)
for nm,kw in (("R1",{}),("near R16",dict(near=16)),("near R16, wo=.3",dict(near=16,wo=.3)),("far R8 (dissimilar contexts)",dict(far=8)),("R1 from ORACLE hand",dict(H0=hand(E)))):
    show(nm,train(E,steps=600,**kw),E,ctl=True)
