"""Run matched batched THRML and exact continuation on one Modal L4."""
from pathlib import Path
import json
import modal

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"experiments/w2e/corpus103/w2e_scale_train.npz"
image=(modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")
       .pip_install("thrml==0.1.4","equinox==0.13.8","jax==0.12.0.1")
       .add_local_file(ROOT/"word_energy/__init__.py","/root/word_energy/__init__.py")
       .add_local_dir(ROOT/"word_energy/w2e","/root/word_energy/w2e",ignore=["**/__pycache__/**"])
       .add_local_file(SOURCE,"/input/train.npz"))
volume=modal.Volume.from_name("word2energy-wt103-scale")
app=modal.App("word2energy-thrml-scale")

@app.function(image=image,gpu="L4",cpu=2,memory=8192,timeout=2400,retries=0,volumes={"/results":volume})
def run(updates:int):
    import hashlib
    import jax
    from word_energy.w2e import thrml_scale
    if jax.default_backend() not in ("gpu","cuda"):
        raise RuntimeError("GPU unavailable")
    source=Path("/input/train.npz")
    checkpoint=Path("/results/selector_128_s17_295ca5d31b73/fields.npz")
    def digest(p):
        with p.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    if digest(source)!="295ca5d31b739e9c780ef356deef21c478ed50faf8817c17cf8051ee0c3cfee3":
        raise RuntimeError("Train hash mismatch")
    if digest(checkpoint)!="1a2572a94c0c46dcfbf5b4ec260298e0ffe0d467f4d87457ee3b7c65110fefb5":
        raise RuntimeError("Checkpoint hash mismatch")
    out=Path("/results")/f"thrml_rb_s1803_u{updates}"
    print("GPU",jax.devices()[0], "output",out,flush=True)
    return thrml_scale.train(source,checkpoint,out,volume.commit,updates)

@app.local_entrypoint()
def main(updates:int=2048):
    call=run.spawn(updates)
    print("FUNCTION_CALL",call.object_id,flush=True)
    print(json.dumps(call.get()),flush=True)
