"""SGNS d=50 LR grid (prereg W2E_CORPUS_SCALE_PREREG sec 9) on Modal T4, all three LRs on the same GPU backend."""
from pathlib import Path
import hashlib
import json

import modal


ROOT = Path(__file__).resolve().parents[1]
STAGED = ROOT / "experiments/w2e/corpus103/sgns_u100_train"  # frozen arrays10M subset (train_pairs, f_pair, nu); SHA in manifest
SEEDS = (17, 29, 43)
LRS = (0.001, 0.003, 0.01)
EPOCHS, EPOCH_LEN, ARM = 10, 1_000_000, "sgns_u50"
VOLUME = "word2energy-sgns-u50-lr"
TIMEOUT = 1800
MAX_GPU = 9

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("jax[cuda12]==0.12.0.1", "numpy==2.5.4", "optax==0.2.9", "pyarrow", "scipy==1.18.1")
    .env({"PYTHONPATH": "/root", "JAX_PLATFORMS": "cuda"})
    .add_local_file(ROOT / "word_energy/__init__.py", "/root/word_energy/__init__.py")
    .add_local_dir(ROOT / "word_energy/w2e", "/root/word_energy/w2e", ignore=["**/__pycache__/**"])
    .add_local_file(STAGED.with_suffix(".npz"), "/inputs/train.npz")
    .add_local_file(STAGED.with_suffix(".json"), "/inputs/manifest.json")
)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App("word2energy-sgns-u50-lr")


@app.function(image=image, gpu="T4", cpu=2, memory=8192, timeout=TIMEOUT, retries=0,
              volumes={"/results": volume}, max_containers=MAX_GPU)
def run_one(job):
    seed, lr = job
    import jax
    import numpy as np
    from word_energy.w2e import experiment, train

    if seed not in SEEDS or lr not in LRS or jax.default_backend() not in ("gpu", "cuda"):
        raise RuntimeError("Expected a registered seed/LR and CUDA GPU")
    source = Path("/inputs/train.npz")
    manifest = json.loads(Path("/inputs/manifest.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["sgns_u100_train.npz"]:
        raise ValueError("Staged training arrays failed SHA-256 verification")
    with np.load(source, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("train_pairs", "f_pair", "nu")}
    if arrays["train_pairs"].shape != (EPOCHS * EPOCH_LEN, 2) or len(arrays["nu"]) != 150_000:
        raise ValueError("Unexpected frozen training data shape")
    arrays["epoch_len"] = EPOCH_LEN
    out = Path("/results") / f"{ARM}_s{seed}_lr{lr:g}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    params, history, seconds = train.train(
        ARM, arrays, seed, EPOCHS, lr, ckpt=out / "ckpt.npz",
        log=lambda message: print(f"[lr{lr:g}] {message}", flush=True), on_checkpoint=volume.commit,
    )
    info = {
        "arm": ARM, "seed": seed, "lr": lr, "epochs": EPOCHS, "epoch_len": EPOCH_LEN,
        "history": history, "train_seconds": seconds, "jax": jax.__version__,
        "backend": jax.default_backend(), "device": jax.devices()[0].device_kind,
        "data_sha256": manifest["arrays10M.npz"],
    }
    experiment.save_params(out / "params.npz", params, info)
    (out / "done.json").write_text(json.dumps(info, indent=2) + "\n")
    volume.commit()
    return info


@app.function(image=modal.Image.debian_slim(python_version="3.13"), cpu=0.125, memory=256,
              timeout=2400, retries=0)
def dispatch():
    jobs = [(s, lr) for lr in LRS for s in SEEDS]
    return list(run_one.map(jobs, return_exceptions=True))


@app.local_entrypoint()
def main():
    call = dispatch.spawn()
    print(f"SGNS 50 LR dispatcher: {call.object_id}", flush=True)
    for result in call.get():
        print(json.dumps({k: v for k, v in result.items() if k != "history"}) if isinstance(result, dict) else repr(result), flush=True)
