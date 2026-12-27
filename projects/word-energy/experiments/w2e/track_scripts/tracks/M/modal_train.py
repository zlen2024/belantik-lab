"""NOT RUN. Several seeds x learning rates of the THRML-only wheel on one cheap Modal GPU. Needs the user's yes for each paid run.

  modal run .tmp/tracks/E/modal_train.py --d 8 --probe             # 60 updates: measures s/update, prints the cost of the full run
  modal run --detach .tmp/tracks/E/modal_train.py --d 8 --seeds 0,1,2 --lrs .28,.4

Only fit_pairs and noise are read from data.npz and sent; dev_* and test_* stay on the laptop. Scoring is done locally."""
import json, sys, time
from pathlib import Path
import modal

GPU, TIMEOUT = "T4", 3600                                       # hard stop: at most one hour of GPU per call
USD_S = {"T4": .000150, "L4": .000206, "A10": .000275}[GPU] + 2 * .0000131 + 4 * .00000222     # modal.com/pricing, read 26 Dec 2026: GPU + 2 cores + 4 GiB
W = "/w/projects/word-energy"; EXP = f"{W}/experiments/w2e/sgns_scale_v1"; app = modal.App("w2e-sgns-spin-fast")
image = modal.Image.debian_slim(python_version="3.13").pip_install("jax[cuda12]==0.12.0.1", "equinox==0.13.8", "jaxtyping==0.3.11", "numpy==2.5.4", "scipy==1.18.1").run_commands("D=$(python -c 'import site;print(site.getsitepackages()[0])')/thrml-0.1.4.dist-info; mkdir -p $D; printf 'Metadata-Version: 2.1\\nName: thrml\\nVersion: 0.1.4\\n' > $D/METADATA")
if modal.is_local():
    HERE = Path(__file__).resolve().parent; P = HERE.parents[2]; S = P / "experiments/w2e/sgns_scale_v1"
    image = image.add_local_dir(P.parents[1] / "thrml/thrml", "/root/thrml", ignore=["**/__pycache__/**"])       # the same 0.1.4 source as on the laptop
    for f in ("rw.py", "graphs.py", "periodic_c4_L3.json"):
        image = image.add_local_file(S / f, f"{EXP}/{f}")
    image = image.add_local_file(P / "scripts/w2e_z1_layout.py", f"{W}/scripts/w2e_z1_layout.py")
    for f in ("rw_fast.py", "train_many.py"):
        image = image.add_local_file(HERE / f, f"{EXP}/{f}")
vol = modal.Volume.from_name("w2e-sgns-spin-fast", create_if_missing=True)


@app.function(image=image, gpu=GPU, cpu=2, memory=4096, timeout=TIMEOUT, retries=0, max_containers=1, volumes={"/out": vol})
def train(fit, noise, configs, D, sched, limit=None):
    sys.path.insert(0, EXP); import io, jax, numpy as np
    assert jax.default_backend() == "gpu", "no GPU"
    from train_many import train_many
    t = time.time(); emb, info = train_many(fit, noise, configs, D, sched=sched, limit=limit); info["wall"] = time.time() - t
    if limit is None:                                           # keep a copy in case the local client disconnects
        d = Path(f"/out/D{D}_{int(t)}"); d.mkdir(); np.savez(d / "emb.npz", emb=emb); (d / "info.json").write_text(json.dumps(info)); vol.commit()
    b = io.BytesIO(); np.savez(b, emb=emb); return b.getvalue(), info


@app.local_entrypoint()
def main(d: int = 8, seeds: str = "0,1,2", lrs: str = ".28,.4", s_on: int = 1024, s_off: int = 512, s_free: int = 128, probe: bool = False):
    import numpy as np
    z = np.load(S / "runs/data.npz"); fit, noise = z["fit_pairs"], z["noise"]
    configs = [(int(s), float(l)) for l in lrs.split(",") for s in seeds.split(",")]; sched = dict(S_on=s_on, S_off=s_off, S_free=s_free)
    raw, info = train.remote(fit, noise, configs, d, sched, 60 if probe else None); up = 600_000 // 256
    full = info["first_chunk_s"] + info["s_per_update"] * up; info["usd_full_run_estimate"] = full * USD_S; print(json.dumps(info, indent=1))
    if full > TIMEOUT:
        print("WARNING: the full run would exceed the timeout; use fewer configs per call")
    if not probe:
        o = HERE / "modal_out"; o.mkdir(exist_ok=True); f = o / f"D{d}_{int(time.time())}.npz"; f.write_bytes(raw); f.with_suffix(".json").write_text(json.dumps(info, indent=1)); print("saved", f)
