"""Rebuild the container's folders from modal_sim.files() in a temporary folder and run one tiny arm there in a new process: shows that the sent list is enough and holds no words.
Uses Track C's pool.py if it is not yet beside modal_sim.py. Then times the full table (30,168 x 96) on this CPU with exact moments."""
import sys, os, shutil, tempfile, subprocess, json, time, runpy; from pathlib import Path; H = Path(__file__).resolve().parent; W = Path(tempfile.mkdtemp(prefix="simlayout")).resolve()
try:
    sys.argv = ["modal_sim.py", "--part", "final"]; import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): m = runpy.run_path(str(H / "modal_sim.py"), run_name="__main__")
    fs = m["files"]("final"); fs += [(H.parent / "C/pool.py", f"{m['ROOT']}/{m['E2']}/sim9_v1/pool.py")] * (not (H / "pool.py").exists())
    for f, r in fs: t = W / r.lstrip("/"); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, t)
    S = W / f"w/projects/word-energy/{m['E2']}/sim9_v1"; import numpy as np; z = dict(np.load(S / "payload.npz")); print("payload arrays", {k: (z[k].shape, str(z[k].dtype)) for k in z}, flush=True); np.savez(S / "tiny.npz", X=z["X"][:600], banned=z["banned"][(z["banned"] < 600).all(1)])
    code = f"import sys; sys.path[:] = [x for x in sys.path if 'word-energy' not in x or '.venv' in x]; sys.path.insert(0, r'{S}'); import sim, big, rw; assert all(r'{W}' in str(q.__file__) for q in (sim, big, rw)), rw.__file__; print({{k: v for k, v in sim.job('t', dict({m['BASE']!r}, K=1.25, lr=-18, seed=0, G=64, CH=2, pairs=256, k=50), r'{S / 'tiny.npz'}', r'{W / 'vol'}', 250, 'x', log=lambda *a, **k: 0).items() if k in ('status', 'update', 'D', 'max_field', 'pairs_trained', 'chunks')}})"
    e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}; t = time.time(); r = subprocess.run([sys.executable, "-c", code], cwd=W, env=e, capture_output=True, text=True); print("container layout:", r.stdout.strip() or r.stderr[-1500:], f"{time.time() - t:.0f} s", flush=True)
finally: shutil.rmtree(W)
import sim; z = np.load(H / "runs/payload_final.npz"); C = dict(sim.DEF); t = time.time(); T = sim.Teacher(z["X"], z["banned"], C); print(f"teacher tables {time.time() - t:.0f} s", flush=True); t = time.time(); d = [T.draw(0, q) for q in range(2)]; print(f"draw {(time.time() - t) / 2:.2f} s/chunk; banned pairs in the first {2 * 245760} draws that are masked: {sum(int(T.is_banned(a[0], a[1]).sum()) for a in d)}", flush=True)
for u, lr in (("pooled_exact", .4), ("w2v", .2)): p, i = sim.train(T, dict(C, update=u, lr=lr), stop_at=3, every=9, log=lambda *a, **k: 0); print(u, "median s/chunk", i["median_chunk_s"], "chunks", i["chunks"], f"-> {i['median_chunk_s'] * i['chunks'] / 60:.0f} min for 28M pairs", flush=True)
import ctypes, ctypes.wintypes as w
class M(ctypes.Structure): _fields_ = [("cb", w.DWORD), ("f", w.DWORD)] + [(n, ctypes.c_size_t) for n in ("peak", "ws", "a", "b", "c", "d", "e", "g")]
q = M(); q.cb = ctypes.sizeof(q); g = ctypes.windll.kernel32.GetCurrentProcess; g.restype = w.HANDLE; f = ctypes.windll.psapi.GetProcessMemoryInfo; f.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]; f(g(), ctypes.byref(q), q.cb); print("peak RAM", q.peak // 2 ** 20, "MB")
