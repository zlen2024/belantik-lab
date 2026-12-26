"""PAID (user approved, max USD 1): the remaining frozen sampled arms, one T4 container each, hard 720 s limit per run, no retries (worst case 7 x 720 s = USD 0.93).
Uploads code and the 5,000 teacher rows only. Judge lists stay on the laptop.   modal run --detach modal_distill.py --yes"""
import json, sys, time, hashlib; from pathlib import Path; import modal
USD_S = .000150 + 2 * .0000131 + 4 * .00000222; W = "/w/projects/word-energy/experiments/w2e"; app = modal.App("w2e-distill")
image = modal.Image.debian_slim(python_version="3.13").pip_install("jax[cuda12]==0.12.0.1", "equinox==0.13.8", "jaxtyping==0.3.11", "numpy==2.5.4", "scipy==1.18.1").run_commands("D=$(python -c 'import site;print(site.getsitepackages()[0])')/thrml-0.1.4.dist-info; mkdir -p $D; printf 'Metadata-Version: 2.1\\nName: thrml\\nVersion: 0.1.4\\n' > $D/METADATA")
if modal.is_local():
    H = Path(__file__).resolve().parent; X = H.parent; P = X.parents[1]; image = image.add_local_dir(P.parents[1] / "thrml/thrml", "/root/thrml", ignore=["**/__pycache__/**"]).add_local_file(P / "scripts/w2e_z1_layout.py", "/w/projects/word-energy/scripts/w2e_z1_layout.py").add_local_file(X / "sgns_count_v1/eng.py", f"{W}/sgns_count_v1/eng.py").add_local_file(X / "sgns_vocab5k_v1/big.py", f"{W}/sgns_vocab5k_v1/big.py").add_local_file(H / "distill.py", f"{W}/sgns_distill_v1/distill.py").add_local_file(H / "runs/teacher5k.npz", f"{W}/sgns_distill_v1/runs/teacher.npz")
    for f in ("rw.py", "rw_fast.py", "graphs.py", "blocks.py", "periodic_c3_L2.json"): image = image.add_local_file(X / "sgns_scale_v1" / f, f"{W}/sgns_scale_v1/{f}")

@app.function(image=image, gpu="T4", cpu=2, memory=4096, timeout=720, max_containers=7)
def train(name, c):
    t = time.time(); sys.path.insert(0, f"{W}/sgns_distill_v1"); import jax, distill as d, numpy as np; assert jax.default_backend() == "gpu"
    cf = dict(d.DEF, **c); X, ok = d.rows(cf["teacher"], cf["V"]); p, i = d.train(d.Teacher(X, ok, cf), cf); i["wall"] = round(time.time() - t, 1); return name, p.astype(np.int32).tobytes(), i

@app.local_entrypoint()
def main(yes: bool = False):
    assert yes; sys.path.insert(0, str(H)); import arms, numpy as np
    R = H / "runs"; todo = [(arms.name(c), c) for c in arms.SAMPLED if not (R / f"{arms.name(c)}.npy").exists()]; print("runs", [n for n, _ in todo], flush=True); tot = 0
    for r in train.starmap(todo, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception): print("FAILED", repr(r)[:300], flush=True); continue
        n, raw, i = r; f = R / f"{n}.npy"; g = R / f"modal_{n}.npy"; np.save(g, np.frombuffer(raw, np.int32).reshape(5000, 48)); i["sha256"] = hashlib.sha256(g.read_bytes()).hexdigest(); g.with_suffix(".json").write_text(json.dumps(i)); tot += (i["wall"] + 60) * USD_S; print("done", n, i["wall"], "s", i["device"], "total USD about", round(tot, 2), flush=True)
