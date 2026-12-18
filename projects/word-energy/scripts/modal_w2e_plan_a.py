"""Frozen Plan A manifest and three matched exact arms, one L4 per arm."""
import json
import sys
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"experiments/w2e/corpus103/w2e_scale_train.npz"
image=(modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")
       .env({"OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"})
       .add_local_file(ROOT/"word_energy/__init__.py","/root/word_energy/__init__.py")
       .add_local_dir(ROOT/"word_energy/w2e","/root/word_energy/w2e",ignore=["**/__pycache__/**"])
       .add_local_file(SOURCE,"/input/train.npz"))
volume=modal.Volume.from_name("word2energy-wt103-scale")
app=modal.App("word2energy-plan-a")
BASE=Path("/results/plan_a_v1")
LOCAL=ROOT/"experiments/w2e/plan_a_v1"

@app.function(image=image,cpu=4,memory=8192,timeout=1200,retries=0,volumes={"/results":volume})
def prepare(seed:int):
    from word_energy.w2e import plan_a
    result=plan_a.prepare(Path("/input/train.npz"),BASE/f"seed{seed}"/"manifest",seed,volume.commit)
    return result

@app.function(image=image,gpu="L4",cpu=4,memory=8192,timeout=2400,retries=0,volumes={"/results":volume})
def run_arm(arm:str,seed:int):
    import jax
    from word_energy.w2e import plan_a
    if jax.default_backend() not in ("gpu","cuda"):
        raise RuntimeError("GPU unavailable")
    volume.reload()
    root=BASE/f"seed{seed}"
    return plan_a.train(root/"manifest",root/arm,arm,seed,volume.commit)

@app.function(image=image,
              cpu=4,memory=8192,timeout=1800,retries=0,volumes={"/results":volume})
def rank_arm(arm:str,seed:int,anchors:list[int]):
    import numpy as np
    from word_energy.w2e import plan_a
    volume.reload()
    root=BASE/f"seed{seed}"/arm
    done=json.loads((root/"done.json").read_text())
    result={"arm":arm,"seed":seed,"anchors":anchors,"rankings":{}}
    for checkpoint in done["checkpoints"]:
        path=root/checkpoint["file"]
        if plan_a.sha(path)!=checkpoint["sha256"]:
            raise RuntimeError("Ranking checkpoint hash mismatch")
        with np.load(path,allow_pickle=False) as saved:
            scores=plan_a.similarity(saved["fields"],np.array(anchors),done["spins"])
        scores[np.arange(len(anchors)),anchors]=-np.inf
        ids=np.arange(scores.shape[1])
        top10=[np.lexsort((ids,-row))[:10].tolist() for row in scores]
        result["rankings"][checkpoint["name"]]={"sha256":checkpoint["sha256"],"top10":top10}
        print("RANKED",arm,checkpoint["name"],flush=True)
    plan_a.atomic_json(root/"rankings.json",result)
    volume.commit()
    return result

@app.local_entrypoint()
def main(seed:int=17):
    local=LOCAL/f"seed{seed}"
    local.mkdir(parents=True,exist_ok=True)
    manifest=prepare.remote(seed)
    (local/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("MANIFEST_READY",json.dumps(manifest),flush=True)
    arms=("A0","A1","A2")
    calls={arm:run_arm.spawn(arm,seed) for arm in arms}
    print("FUNCTION_CALLS",json.dumps({k:v.object_id for k,v in calls.items()}),flush=True)
    errors={}
    for arm,call in calls.items():
        try:
            result=call.get()
            (local/arm).mkdir(exist_ok=True)
            (local/arm/"done.json").write_text(json.dumps(result,indent=2))
            print("RESULT",arm,json.dumps(result),flush=True)
        except Exception as exc:
            errors[arm]=repr(exc)
            print("FAILED",arm,repr(exc),flush=True)
    if errors:
        raise RuntimeError(json.dumps(errors))
    # The train calls are finished before the evaluation panel is loaded locally.
    # Only anchor IDs are sent to inference-only workers; gold labels stay local.
    sys.path.insert(0,str(ROOT))
    from word_energy.w2e import big
    _,idx,panel=big.load_panel()
    anchors=[idx[p["anchor"]] for p in panel]
    eval_calls={arm:rank_arm.spawn(arm,seed,anchors) for arm in arms}
    print("RANKING_CALLS",json.dumps({a:c.object_id for a,c in eval_calls.items()}),flush=True)
    for arm,call in eval_calls.items():
        result=call.get()
        (local/arm/"rankings.json").write_text(json.dumps(result,indent=2))
        print("RANKINGS_READY",arm,flush=True)
