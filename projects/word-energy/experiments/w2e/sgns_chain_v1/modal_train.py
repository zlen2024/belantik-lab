"""Trains one arm for several seeds x lrs on one Modal T4 (paid: needs the user's yes). From the repository's projects/word-energy:
  modal run --detach experiments/w2e/sgns_chain_v1/modal_train.py --arm sampled --d 8 --seeds 0,1,2 --lrs .2,.28,.4
Only fit_pairs and noise leave the laptop; dev_* and test_* stay. Scoring is local. Saves runs/many/<name>.npz/.json, never overwrites."""
import json, sys, time
from pathlib import Path
import modal

GPU, TIMEOUT = "T4", 3600
USD_S = .000150 + 2 * .0000131 + 4 * .00000222                  # modal.com/pricing, read 26 Dec 2026: T4 + 2 cores + 4 GiB
W = "/w/projects/word-energy"; EXP = f"{W}/experiments/w2e/sgns_scale_v1"; EXC = f"{W}/experiments/w2e/sgns_chain_v1"; app = modal.App("w2e-sgns-chain")
FILES = ("rw.py", "rw_fast.py", "graphs.py", "blocks.py", "periodic_c3_L2.json")
image = modal.Image.debian_slim(python_version="3.13").pip_install("jax[cuda12]==0.12.0.1", "equinox==0.13.8", "jaxtyping==0.3.11", "numpy==2.5.4", "scipy==1.18.1").run_commands("D=$(python -c 'import site;print(site.getsitepackages()[0])')/thrml-0.1.4.dist-info; mkdir -p $D; printf 'Metadata-Version: 2.1\\nName: thrml\\nVersion: 0.1.4\\n' > $D/METADATA")
if modal.is_local():
    HERE = Path(__file__).resolve().parent; P = HERE.parents[2]
    image = image.add_local_dir(P.parents[1] / "thrml/thrml", "/root/thrml", ignore=["**/__pycache__/**"])       # the same 0.1.4 source as on the laptop
    for f in FILES:
        image = image.add_local_file(HERE.parent / "sgns_scale_v1" / f, f"{EXP}/{f}")
    image = image.add_local_file(HERE / "chain.py", f"{EXC}/chain.py")
    image = image.add_local_file(P / "scripts/w2e_z1_layout.py", f"{W}/scripts/w2e_z1_layout.py")
vol = modal.Volume.from_name("w2e-sgns-spin-fast", create_if_missing=True)


@app.function(image=image, gpu=GPU, cpu=2, memory=4096, timeout=TIMEOUT, retries=0, max_containers=1, volumes={"/out": vol})
def train(fit, noise, name, kw):
    sys.path.insert(0, EXC); import io, jax, numpy as np
    assert jax.default_backend() == "gpu", "no GPU"
    from chain import train as train_many
    t = time.time(); emb, info = train_many(fit, noise, **kw); info["wall"] = time.time() - t; b = io.BytesIO(); np.savez(b, emb=emb)
    Path(f"/out/{name}_{int(t)}.npz").write_bytes(b.getvalue()); vol.commit()       # copy, in case the client disconnects
    return b.getvalue(), info


@app.local_entrypoint()
def main(d: int = 24, arm: str = "sampled", seeds: str = "0,1,2", lrs: str = ".28,.4", k: float = 1., j: float = 1., shuffle: bool = False, limit: int = 0):
    import hashlib, numpy as np
    out = HERE / "runs/many"; out.mkdir(exist_ok=True, parents=True)
    name = f"{arm}_D{d}_K{k}_J{j}" + "_shuf" * shuffle + f"_lr{lrs.replace(',', '-')}_s{seeds.replace(',', '')}" + f"_limit{limit}" * bool(limit); f = out / f"{name}.npz"
    assert not f.exists(), f"{f} exists; not overwriting"
    z = np.load(HERE.parent / "sgns_scale_v1/runs/data.npz"); configs = [(int(s), float(l)) for l in lrs.split(",") for s in seeds.split(",")]
    raw, info = train.remote(z["fit_pairs"], z["noise"], name, dict(configs=configs, D=d, arm=arm, K=k, J=j, shuffle=shuffle, limit=limit or None))
    f.write_bytes(raw); info["usd_estimate"] = (info["wall"] + 60) * USD_S; info["sha256"] = hashlib.sha256(raw).hexdigest()
    f.with_suffix(".json").write_text(json.dumps(info, indent=1)); print("saved", f, json.dumps(info))
