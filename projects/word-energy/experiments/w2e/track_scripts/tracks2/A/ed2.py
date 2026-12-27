s=open("surr.py").read()
a=s.index('    if kind == "contr": v'); b=s.index('    out = base')
s=s[:a]+'''    F1, C1 = 1-mf**2, 1-ml**2      # coefficients = tau fitted on meas.log (D=24 trained + early)
    v = dict(contr=6.1*(F1+C1), contrcrn=2.6*(F1+C1), contrdir=6.2*F1+.65*C1, gate=mm*11*(1-mn**2+C1), gatemean=mm*10.5*(1-mn**2)+mm**2*.65*C1)[kind]/S
'''+s[b:]
s=s.replace('S = a[0]; co = float(name.split(":")[2])/100 if len(a) > 1 else 1.','S = a[0]').replace(".clip(-6)",".clip(-4)").replace("v = [train(nm, s, lr, int(mult)) for s in seeds]","v = [np.asarray(train(nm, s, lr, int(mult))) for s in seeds]")
s=s.replace("; print(f\"D={D} {name:22s}","; print(f\"D={D} s{sys.argv[2]} {name:22s}")
open("surr.py","w").write(s)
