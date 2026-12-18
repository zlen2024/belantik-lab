"""Train only on WT103 training IDs. WordNet remains on the local machine."""
from pathlib import Path
import json

import modal

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/w2e/corpus103/w2e_scale_train.npz"
image = (modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")  # Verified CUDA image from SGNS 100
         .add_local_file(ROOT / "word_energy/__init__.py", "/root/word_energy/__init__.py")
         .add_local_dir(ROOT / "word_energy/w2e", "/root/word_energy/w2e", ignore=["**/__pycache__/**"])
         .add_local_file(SOURCE, "/input/train.npz"))
volume = modal.Volume.from_name("word2energy-wt103-scale", create_if_missing=True)
app = modal.App("word2energy-wt103-scale")


@app.function(image=image, gpu="L4", cpu=2, memory=8192, timeout=2700, retries=0, volumes={"/results": volume})
def run(selector: bool):
    import jax
    import hashlib
    import numpy as np
    from word_energy.w2e import core, scale_independent as w, scale_selector

    if jax.default_backend() not in ("gpu", "cuda"):
        raise RuntimeError("CUDA GPU required")
    h = np.array([-.8, .12, .65]); v = np.array([.2, -.3, .9]); lam = np.array([.7, -.7, .7])
    expected = core.pair_score(h, np.zeros(2), v, np.zeros(2), lam) - np.log(np.cosh(lam)).sum()
    np.testing.assert_allclose(w.pair_score(h, v, lam), expected, atol=1e-10)
    checks = scale_selector.verify() if selector else {}
    if checks:
        print(f"Selector parity: {json.dumps(checks)}", flush=True)
    source = Path("/input/train.npz")
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    name = "selector_128" if selector else "j0_128"
    out = Path("/results") / f"{name}_s17_{digest[:12]}"
    print(f"GPU {jax.devices()[0].device_kind} data {digest} output {out}", flush=True)
    history = w.train(source, out, commit=volume.commit, selector=selector)
    info = {"arm": "selector_128_signed" if selector else "J0_128_signed", "seed": 17, "data_sha256": digest,
            "device": jax.devices()[0].device_kind, "jax": jax.__version__, "history": history, "checks": checks}
    (out / "done.json").write_text(json.dumps(info, indent=2))
    volume.commit()
    return info


@app.local_entrypoint()
def main(selector: bool = False):
    call = run.spawn(selector)
    print(f"Word2Energy function call: {call.object_id}", flush=True)
    print(json.dumps(call.get()), flush=True)
