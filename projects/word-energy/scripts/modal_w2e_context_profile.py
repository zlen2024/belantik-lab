"""Compute fixed 64-landmark exact energy response profiles on L4, without training."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"experiments/w2e/corpus103"
image=(modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")
       .add_local_file(ROOT/"word_energy/__init__.py","/root/word_energy/__init__.py")
       .add_local_dir(ROOT/"word_energy/w2e","/root/word_energy/w2e",ignore=["**/__pycache__/**"]))
volume=modal.Volume.from_name("word2energy-wt103-scale")
app=modal.App("word2energy-context-profile")

@app.function(image=image,gpu="L4",cpu=2,memory=8192,timeout=600,retries=0,volumes={"/results":volume})
def run(landmarks:list[int]):
    import hashlib,time
    import jax
    import numpy as np
    from word_energy.w2e.scale_selector import score
    from word_energy.w2e.scale_independent import LAMBDA
    root=Path("/results")
    out=root/"context_profiles_s1805"
    out.mkdir(exist_ok=True)
    paths={"v1":root/"selector_128_s17_295ca5d31b73/fields.npz",
           "s1":root/"thrml_rb_s1803_u2048/hybrid.npz",
           "s2":root/"thrml_rb_s1803_u65536/hybrid.npz"}
    def sha(path):
        with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
    compiled=jax.jit(lambda a,b:score(a[:,None,:],b[None,:,:],LAMBDA))
    result={"landmarks":landmarks,"seed":1805,"checkpoints":{}}
    for name,path in paths.items():
        started=time.monotonic()
        with np.load(path,allow_pickle=False) as f: fields=f["fields"]
        targets=fields[landmarks]
        profiles=np.empty((len(fields),len(landmarks)),dtype=np.float32)
        for i in range(0,len(fields),256):
            chunk=fields[i:i+256]
            if len(chunk)<256:
                chunk=np.pad(chunk,((0,256-len(chunk)),(0,0)))
            n=min(256,len(fields)-i)
            profiles[i:i+n]=np.asarray(compiled(chunk,targets))[:n]
        assert np.isfinite(profiles).all()
        np.save(out/f"{name}.npy",profiles,allow_pickle=False)
        result["checkpoints"][name]={"sha256":sha(path),"seconds":time.monotonic()-started}
        print(name,result["checkpoints"][name],flush=True)
    (out/"done.json").write_text(json.dumps(result,indent=2))
    volume.commit()
    return result

@app.local_entrypoint()
def main():
    import numpy as np
    with np.load(BASE/"w2e_scale_train.npz",allow_pickle=False) as f: count=f["count"]
    rng=np.random.default_rng(1805)
    eligible=np.flatnonzero(count>=20)
    groups=np.array_split(eligible[np.argsort(count[eligible],kind="stable")],4)
    landmarks=np.concatenate([rng.choice(g,16,replace=False) for g in groups]).tolist()
    call=run.spawn(landmarks)
    print("FUNCTION_CALL",call.object_id,flush=True)
    print(json.dumps(call.get()),flush=True)
