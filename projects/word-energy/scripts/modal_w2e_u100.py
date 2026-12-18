"""Run the frozen SGNS 100 experiment on Modal T4, with per-epoch recovery."""
from pathlib import Path
import hashlib
import json

import modal


ROOT = Path(__file__).resolve().parents[1]
STAGED = ROOT / "experiments/w2e/corpus103/sgns_u100_train"
SEEDS = (17, 29, 43)
EPOCHS, EPOCH_LEN, LR = 10, 1_000_000, 0.01
VOLUME = "word2energy-sgns-u100"
TIMEOUT = 1800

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
app = modal.App("word2energy-sgns-u100")


@app.function(image=image, gpu="T4", cpu=2, memory=8192, timeout=TIMEOUT, retries=0,
              volumes={"/results": volume})
def run_seed(seed: int):
    import jax
    import numpy as np
    from word_energy.w2e import experiment, train

    if seed not in SEEDS or jax.default_backend() not in ("gpu", "cuda"):
        raise RuntimeError("Expected a registered seed and CUDA GPU")
    source = Path("/inputs/train.npz")
    manifest = json.loads(Path("/inputs/manifest.json").read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["sgns_u100_train.npz"]:
        raise ValueError("Staged training arrays failed SHA-256 verification")
    with np.load(source, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("train_pairs", "f_pair", "nu")}
    if arrays["train_pairs"].shape != (EPOCHS * EPOCH_LEN, 2) or len(arrays["nu"]) != 150_000:
        raise ValueError("Unexpected frozen training data shape")
    arrays["epoch_len"] = EPOCH_LEN
    out = Path("/results") / f"sgns_u100_s{seed}_lr{LR:g}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "ckpt.npz"
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text())
    params, history, seconds = train.train(
        "sgns_u100", arrays, seed, EPOCHS, LR, ckpt=checkpoint,
        log=lambda message: print(message, flush=True), on_checkpoint=volume.commit,
    )
    info = {
        "arm": "sgns_u100", "seed": seed, "lr": LR, "epochs": EPOCHS, "epoch_len": EPOCH_LEN,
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
    return list(run_seed.map(SEEDS))


@app.local_entrypoint()
def main():
    call = dispatch.spawn()
    print(f"SGNS 100 dispatcher: {call.object_id}", flush=True)
    for result in call.get():
        print(json.dumps(result), flush=True)
