"""READY TO RUN, NOT RUN. Cheap schedule + persistent free chains on one Modal T4. PAID: needs the user's yes for each run.
From projects/word-energy:   modal run .tmp/tracks2/E/modal_cheap.py --d 24 --probe            (about USD .03, prints the measured cost of the full run)
                             modal run --detach .tmp/tracks2/E/modal_cheap.py --d 24 --yes      (full run)
--sched old uses the approved 1024/512/512 schedule with the same code. Only fit_pairs and noise leave the laptop. Never overwrites.
A copy of the embeddings is saved to the volume after every tenth of the run."""
import json, sys, time
from pathlib import Path
import modal
GPU, TIMEOUT = "T4", 3 * 3600
USD_S = .000150 + 2 * .0000131 + 4 * .00000222                 # as in sgns_chain_v1/modal_train.py (price read 26 Dec 2026)
W = "/w/projects/word-energy"; EXP = f"{W}/experiments/w2e/sgns_scale_v1"; EXC = f"{W}/experiments/w2e/sgns_chain_v1"; app = modal.App("w2e-sgns-cheap")
image = modal.Image.debian_slim(python_version="3.13").pip_install("jax[cuda12]==0.12.0.1", "equinox==0.13.8", "jaxtyping==0.3.11", "numpy==2.5.4", "scipy==1.18.1").run_commands("D=$(python -c 'import site;print(site.getsitepackages()[0])')/thrml-0.1.4.dist-info; mkdir -p $D; printf 'Metadata-Version: 2.1\\nName: thrml\\nVersion: 0.1.4\\n' > $D/METADATA")
if modal.is_local():
    HERE = Path(__file__).resolve().parent; P = HERE.parents[2]; X = P / "experiments/w2e"
    image = image.add_local_dir(P.parents[1] / "thrml/thrml", "/root/thrml", ignore=["**/__pycache__/**"])
    for f in ("rw.py", "rw_fast.py", "graphs.py", "blocks.py", "periodic_c3_L2.json"): image = image.add_local_file(X / "sgns_scale_v1" / f, f"{EXP}/{f}")
    image = image.add_local_file(X / "sgns_chain_v1/chain.py", f"{EXC}/chain.py").add_local_file(P / "scripts/w2e_z1_layout.py", f"{W}/scripts/w2e_z1_layout.py")
    for f in ("chain2.py", "eng.py"): image = image.add_local_file(HERE / f, f"{EXC}/{f}")
vol = modal.Volume.from_name("w2e-sgns-spin-fast", create_if_missing=True)

@app.function(image=image, gpu=GPU, cpu=2, memory=4096, timeout=TIMEOUT, retries=0, max_containers=1, volumes={"/out": vol})
def train(fit, noise, name, kw):
    sys.path.insert(0, EXC); import io, jax, numpy as np
    assert jax.default_backend() == "gpu", "no GPU"
    from chain2 import train as go
    def save(e, step): np.savez(f"/out/{name}_part.npz", emb=e, step=step); vol.commit()
    t = time.time(); emb, info = go(fit, noise, save=save, **kw); info["wall"] = time.time() - t; b = io.BytesIO(); np.savez(b, emb=emb); return b.getvalue(), info

@app.local_entrypoint()
def main(d: int = 24, seeds: str = "0,1,2", lrs: str = ".2", k: float = 1., j: float = 1., positives: int = 600_000, sched: str = "cheap", shuffle: bool = False, light: bool = True, probe: bool = False, yes: bool = False):
    import numpy as np
    assert probe or yes, "paid run: get the user's yes, then pass --yes (or --probe)"
    S = dict(cheap=None, mid=dict(S_on=512, S_off=256, S_free=256, warm_on=32, warm_off=0, warm_free=128), old=dict(S_on=1024, S_off=512, S_free=512, warm_on=32, warm_off=0, warm_free=256))[sched]
    z = np.load(X / "sgns_scale_v1/runs/data.npz"); configs = [(int(s), float(l)) for l in lrs.split(",") for s in seeds.split(",")]
    kw = dict(configs=configs, D=d, K=k, J=j, positives=positives, shuffle=shuffle, light=light, limit=300 if probe else None) | ({} if S is None else dict(sched=S))
    name = f"cheap_{sched}_D{d}_K{k}_J{j}" + "_shuf" * shuffle + f"_p{positives}_lr{lrs.replace(',', '-')}_s{seeds.replace(',', '')}" + "_probe" * probe + "_base" * (not light); out = HERE / "runs"; out.mkdir(exist_ok=True); f = out / f"{name}.npz"
    assert not f.exists(), f"{f} exists; not overwriting"
    raw, info = train.remote(z["fit_pairs"], z["noise"], name, kw); f.write_bytes(raw); info["usd_estimate"] = (info["wall"] + 60) * USD_S
    info["full_run_usd"] = (info["s_per_update"] * (positives // 256) + 120) * USD_S; f.with_suffix(".json").write_text(json.dumps(info, indent=1)); print("saved", f, json.dumps(info))
