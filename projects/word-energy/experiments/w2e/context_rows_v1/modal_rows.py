"""PAID (user: "guna modal ... autonomy on you"; phase cap USD 5). One T4 per arm, hard 720 s limit, no retries, at most 8 containers (ceiling about USD 1.1 for 8 rowarms).
Uploads code and integer jobs only; words, sentences and answers stay on the laptop.   modal run modal_rows.py --part dev --yes"""
import json, sys, time, hashlib; from pathlib import Path; import modal
USD_S = .000150 + 2 * .0000131 + 4 * .00000222; W = "/w/projects/word-energy/experiments/w2e"; app = modal.App("w2e-context-rows")
image = modal.Image.debian_slim(python_version="3.13").pip_install("jax[cuda12]==0.12.0.1", "equinox==0.13.8", "jaxtyping==0.3.11", "numpy==2.5.4", "scipy==1.18.1").run_commands("D=$(python -c 'import site;print(site.getsitepackages()[0])')/thrml-0.1.4.dist-info; mkdir -p $D; printf 'Metadata-Version: 2.1\\nName: thrml\\nVersion: 0.1.4\\n' > $D/METADATA")
if modal.is_local():
    H = Path(__file__).resolve().parent; X = H.parent; P = X.parents[1]; image = image.add_local_dir(P.parents[1] / "thrml/thrml", "/root/thrml", ignore=["**/__pycache__/**"]).add_local_file(P / "scripts/w2e_z1_layout.py", "/w/projects/word-energy/scripts/w2e_z1_layout.py").add_local_file(X / "sgns_count_v1/eng.py", f"{W}/sgns_count_v1/eng.py").add_local_file(X / "sgns_vocab5k_v1/big.py", f"{W}/sgns_vocab5k_v1/big.py").add_local_file(X / "sgns_distill_v1/distill.py", f"{W}/sgns_distill_v1/distill.py").add_local_file(H / "rowtrain.py", f"{W}/sgns_distill_v1/rowtrain.py")
    for f in ("rw.py", "rw_fast.py", "graphs.py", "blocks.py", "periodic_c3_L2.json"): image = image.add_local_file(X / "sgns_scale_v1" / f, f"{W}/sgns_scale_v1/{f}")
@app.function(image=image, gpu="T4", cpu=2, memory=4096, timeout=720, max_containers=8)
def train(name, K, seed, h, v, y, E):
    t = time.time(); sys.path.insert(0, f"{W}/sgns_distill_v1"); import jax, numpy as np, rowtrain as r; assert jax.default_backend() == "gpu"
    p, i = r.run(dict(h=h, v=v.astype(np.int32), y=y.astype(np.int32), E=E), K, seed); i["wall"] = round(time.time() - t, 1); return name, p.tobytes(), i
@app.local_entrypoint()
def main(part: str, yes: bool = False):
    assert yes; sys.path.insert(0, str(H)); import rowarms, numpy as np
    R = H / "runs"; Z = np.load(R / f"jobs_{part}.npz"); todo = [(k, a[1], a[2], *(Z[f"{k}|{x}"] for x in "hvyE")) for a in rowarms.ARMS[part] for k in [rowarms.name(part, a)] if not (R / f"rows_{k}.npy").exists()]; print("runs", [x[0] for x in todo], flush=True); tot = 0
    for r in train.starmap(todo, order_outputs=False, return_exceptions=True):
        if isinstance(r, Exception): print("FAILED", repr(r)[:300], flush=True); continue
        k, raw, i = r; f = R / f"rows_{k}.npy"; np.save(f, np.frombuffer(raw, np.int32).reshape(-1, 48)); i["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest(); i["usd_estimated"] = round((i["wall"] + 60) * USD_S, 4); f.with_suffix(".json").write_text(json.dumps(i)); tot += i["usd_estimated"]; print("done", k, i["seconds"], "s wall", i["wall"], i["device"], "max field", round(i["max_field"], 2), "total USD about", round(tot, 3), flush=True)
