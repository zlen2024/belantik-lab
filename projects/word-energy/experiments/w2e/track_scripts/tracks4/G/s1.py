from student import *
for k in ("att","and","add"): show("TARGET "+k,target_panel(k))
for kw in (dict(kind="att"),dict(kind="and"),dict(kind="att",oracle=True)):
    h,sc,gd=train(0,steps=int(sys.argv[1]),log=True,**kw); show(f"ladder {kw}",sc(gd)); show("   scored with shuffled context",sc(gd[perm])); show("   no context",sc(gd*0)); print("  ",purity(h,table(0),gd),"max",abs(h).max(),round(time.time()-t0),flush=True)
