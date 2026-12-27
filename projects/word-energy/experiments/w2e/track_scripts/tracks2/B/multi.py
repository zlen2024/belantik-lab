"""argv: jobfile outfile. Runs several of this track's scripts in one process, stops cleanly before the slot limit."""
import sys, runpy, time, gc, traceback
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); t0 = time.time(); jobs = [l.split() for l in (H / sys.argv[1]).read_text().splitlines() if l.strip()]
out = open(H / sys.argv[2], "a", encoding="utf8"); sys.stdout = out
for j in jobs:
    if (H / (j[0] + ".ok")).exists(): continue
    if time.time() - t0 > 215: print("STOP before", j, flush=True); break
    t = time.time(); print("##", *j, flush=True); sys.argv = [str(H / j[1])] + j[2:]
    for m in ("lib", "t2"): sys.modules.pop(m, None)
    try: runpy.run_path(str(H / j[1]), run_name="__main__"); (H / (j[0] + ".ok")).write_text("ok")
    except Exception: traceback.print_exc(file=out)
    import jax; jax.clear_caches(); gc.collect(); print("## done", round(time.time() - t), "s", flush=True)
