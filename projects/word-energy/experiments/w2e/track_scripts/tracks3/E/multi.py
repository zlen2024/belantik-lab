import subprocess,sys,os; P=os.path.dirname(os.path.abspath(__file__))
for a in (["fin.py"],["lone.py","13","0","0","40"],["lone.py","14","0","0","60"],["lone.py","15","0","0","60"]):
    print("==",a,flush=True); subprocess.run([sys.executable,P+"/"+a[0],*a[1:]])
