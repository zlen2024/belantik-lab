"""go.py jobsfile : one job per line (arm topo D lr seed pos [c] [nr] [S]); stops starting new jobs after 200 s."""
import sys,os,time; T=time.time(); sys.path[:0]=[os.path.dirname(os.path.abspath(__file__))]; import lib
for l in open(lib.P+"/"+sys.argv[1]):
    a=l.split()
    if not a or time.time()-T>float(sys.argv[2] if len(sys.argv)>2 else 180): continue
    lib.run(a[0],a[1],int(a[2]),float(a[3]),int(a[4]),int(a[5]),*[int(x) for x in a[6:]])
print("total",round(time.time()-T))
