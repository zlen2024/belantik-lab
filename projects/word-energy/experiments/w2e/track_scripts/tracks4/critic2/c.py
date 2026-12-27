import sys; src=open(r"C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks4/critic2/b.py").read(); sys.argv=["b","test"]
head,rest=src.split('if part=="test":'); body=rest.split("else:\n",1)[1].split("    for arm,tb,K,lrs")[0]; import textwrap
S=[int(x) for x in "012"]; A={}
exec(head)
for s_ in S:
    sd=s_; lab=P.clusters(sd); exec(textwrap.dedent("    "+body.lstrip()) if not body.startswith("    ") else textwrap.dedent(body))
    E=table("reads",1.25,sd); full=v2(ex2(j,E,1.25,"own",.8),E,1.25)
    for nm_,arm,lr in (("own","own",.4),("hostavg","hostavg",1.6)):
        H=ex2(j,E,0.,arm,lr); A.setdefault(nm_,[]).append(v2(H,E,0.)); 
        if nm_=="own": A.setdefault("own read K1.25",[]).append(v2(H,E,1.25))
    A.setdefault("full",[]).append(full); print(sd,{k:np.mean(v[-1]).round(4) for k,v in A.items()},round(time.time()-t0),flush=True)
F=np.mean(A["full"],0)
for k,v in A.items(): m=np.mean(v,0); print(k,*ci(m),"| full minus this",*ci(F-m))
