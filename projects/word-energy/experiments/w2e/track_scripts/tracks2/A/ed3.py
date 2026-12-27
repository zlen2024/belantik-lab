s=open("surr.py").read()
s=s.replace("import sys, time, jax, jax.numpy as jnp, numpy as np, rw","import sys, time, traceback, chain, jax, jax.numpy as jnp, numpy as np, rw")
s=s.replace("        t = time.time(); v =","      try:\n        t = time.time(); v =")+"      except Exception: traceback.print_exc()\n"
open("surr.py","w").write(s)
