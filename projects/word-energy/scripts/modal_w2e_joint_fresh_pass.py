"""Matched one-pass fresh continuation, then ranking on Modal."""
import json,sys
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/"experiments/w2e/joint_fresh_pass_v1"
BASE=Path("/results/joint_fresh_pass_v1")
A0=Path("/results/plan_a_v1/seed17/A0/final.npz")
SOURCE=ROOT/"experiments/w2e/corpus103/w2e_scale_train.npz"
image=(modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")
       .env({"OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"})
       .add_local_file(ROOT/"word_energy/__init__.py","/root/word_energy/__init__.py")
       .add_local_dir(ROOT/"word_energy/w2e","/root/word_energy/w2e",ignore=["**/__pycache__/**"])
       .add_local_file(SOURCE,"/input/train.npz"))
volume=modal.Volume.from_name("word2energy-wt103-scale")
app=modal.App("word2energy-joint-fresh-pass")

@app.function(image=image,cpu=4,memory=8192,timeout=600,retries=0,volumes={"/results":volume})
def prepare():
    from word_energy.w2e import joint_fresh_pass as F
    return F.prepare(Path("/input/train.npz"),BASE/"manifest",volume.commit)

@app.function(image=image,gpu="L4",cpu=4,memory=8192,timeout=1200,retries=0,volumes={"/results":volume})
def train(arm:str):
    import jax
    from word_energy.w2e import joint_fresh_pass as F
    if jax.default_backend() not in ("gpu","cuda"):raise RuntimeError("GPU unavailable")
    volume.reload()
    return F.train(BASE/"manifest",A0,BASE/arm,arm,volume.commit)

@app.function(image=image,cpu=4,memory=8192,timeout=900,retries=0,volumes={"/results":volume})
def rank(arm:str,anchors:list[int]):
    import numpy as np
    from word_energy.w2e import objective_alignment as O,plan_a
    volume.reload()
    root=BASE/arm
    path=root/"final.npz";info=json.loads((root/"done.json").read_text())
    if plan_a.sha(path)!=info["checkpoint_sha256"]:raise RuntimeError("Wrong checkpoint")
    with np.load(path,allow_pickle=False) as f: fields=f["fields"]
    result={"arm":arm,"anchors":anchors,"checkpoint_sha256":info["checkpoint_sha256"]}
    for name,score in (("joint",lambda:O.joint_similarity(fields,np.array(anchors))),
                       ("visible",lambda:plan_a.similarity(fields,np.array(anchors),128))):
        scores=score();scores[np.arange(len(anchors)),anchors]=-np.inf
        ids=np.arange(len(fields))
        result[name]=[np.lexsort((ids,-r))[:10].tolist() for r in scores]
        print("RANKED",arm,name,flush=True)
    plan_a.atomic_json(root/"rankings.json",result);volume.commit();return result

@app.local_entrypoint()
def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    manifest=prepare.remote()
    (LOCAL/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("MANIFEST",json.dumps(manifest),flush=True)
    calls={arm:train.spawn(arm) for arm in ("F0","F1")}
    print("TRAIN_CALLS",json.dumps({a:c.object_id for a,c in calls.items()}),flush=True)
    for arm,call in calls.items():
        info=call.get();dest=LOCAL/arm;dest.mkdir(exist_ok=True)
        (dest/"done.json").write_text(json.dumps(info,indent=2))
        print("DONE",arm,json.dumps(info),flush=True)
    sys.path.insert(0,str(ROOT))
    from word_energy.w2e import big
    _,idx,panel=big.load_panel();anchors=[idx[p["anchor"]] for p in panel]
    calls={arm:rank.spawn(arm,anchors) for arm in ("F0","F1")}
    print("RANK_CALLS",json.dumps({a:c.object_id for a,c in calls.items()}),flush=True)
    for arm,call in calls.items():
        result=call.get()
        (LOCAL/arm/"rankings.json").write_text(json.dumps(result,indent=2))
        print("RANKINGS_READY",arm,flush=True)
