import subprocess,sys,os
for a in ("hh 280 420 85","hrh 280 420 85","h 280 420 15"): print(a,flush=True); subprocess.run([sys.executable,os.path.join(os.path.dirname(__file__),"place2.py")]+a.split())
