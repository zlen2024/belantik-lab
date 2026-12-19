"""Bounded three-arm exact continuation on the frozen Plan A data."""
import json
import sys
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/"experiments/w2e/objective_alignment_v1"
BASE=Path("/results/objective_alignment_v1")
A0=Path("/results/plan_a_v1/seed17/A0/final.npz")
SOURCE=Path("/results/plan_a_v1/seed17/manifest/pass1.npy")
image=(modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")
       .env({"OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"})
       .add_local_file(ROOT/"word_energy/__init__.py","/root/word_energy/__init__.py")
       .add_local_dir(ROOT/"word_energy/w2e","/root/word_energy/w2e",ignore=["**/__pycache__/**"]))
volume=modal.Volume.from_name("word2energy-wt103-scale")
app=modal.App("word2energy-objective-alignment")

@app.function(image=image,cpu=4,memory=8192,timeout=600,retries=0,volumes={"/results":volume})
def prepare():
    from word_energy.w2e import objective_alignment as O
    volume.reload()
    return O.prepare(SOURCE,BASE/"pairs",volume.commit)

@app.function(image=image,gpu="L4",cpu=2,memory=8192,timeout=1200,retries=0,volumes={"/results":volume})
def train(arm:str):
    import jax
    from word_energy.w2e import objective_alignment as O
    if jax.default_backend() not in ("gpu","cuda"):raise RuntimeError("GPU unavailable")
    volume.reload()
    return O.train(BASE/"pairs",A0,BASE/arm,arm,volume.commit)

@app.function(image=image,cpu=4,memory=8192,timeout=900,retries=0,volumes={"/results":volume})
def rank(arm:str,anchors:list[int]):
    import numpy as np
    from word_energy.w2e import objective_alignment as O,plan_a
    volume.reload()
    path=A0 if arm=="A0" else BASE/arm/"final.npz"
    expected=O.A0_SHA if arm=="A0" else json.loads((BASE/arm/"done.json").read_text())["checkpoint_sha256"]
    if plan_a.sha(path)!=expected:raise RuntimeError("Checkpoint SHA mismatch")
    with np.load(path,allow_pickle=False) as f: rows=f["fields"]
    result={"arm":arm,"anchors":anchors,"checkpoint_sha256":expected}
    for name,fn in (("joint",lambda:O.joint_similarity(rows,np.array(anchors))),
                   ("visible",lambda:plan_a.similarity(rows,np.array(anchors),128))):
        scores=fn()
        scores[np.arange(len(anchors)),anchors]=-np.inf
        ids=np.arange(len(rows))
        result[name]=[np.lexsort((ids,-x))[:10].tolist() for x in scores]
        print("RANKED",arm,name,flush=True)
    out=BASE/arm
    out.mkdir(exist_ok=True)
    plan_a.atomic_json(out/"rankings.json",result)
    volume.commit()
    return result

@app.local_entrypoint()
def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    manifest=prepare.remote()
    (LOCAL/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("MANIFEST",json.dumps(manifest),flush=True)
    calls={arm:train.spawn(arm) for arm in ("O0","O1","O2")}
    print("TRAIN_CALLS",json.dumps({a:c.object_id for a,c in calls.items()}),flush=True)
    errors={}
    for arm,call in calls.items():
        try:
            result=call.get()
            dest=LOCAL/arm
            dest.mkdir(exist_ok=True)
            (dest/"done.json").write_text(json.dumps(result,indent=2))
            print("DONE",arm,json.dumps(result),flush=True)
        except Exception as ex: errors[arm]=repr(ex)
    if errors:raise RuntimeError(json.dumps(errors))
    sys.path.insert(0,str(ROOT))
    from word_energy.w2e import big
    _,idx,panel=big.load_panel()
    anchors=[idx[p["anchor"]] for p in panel]
    calls={arm:rank.spawn(arm,anchors) for arm in ("A0","O0","O1","O2")}
    print("RANK_CALLS",json.dumps({a:c.object_id for a,c in calls.items()}),flush=True)
    for arm,call in calls.items():
        result=call.get()
        dest=LOCAL/arm
        dest.mkdir(exist_ok=True)
        (dest/"rankings.json").write_text(json.dumps(result,indent=2))
        print("RANKINGS_READY",arm,flush=True)
