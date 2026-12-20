"""Train-only teachers on Modal, then checkpoint-only student inference."""
import json,sys
from pathlib import Path
import modal
ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/"experiments/w2e/joint_distill_v1"
BASE=Path("/results/joint_distill_v1")
A0=Path("/results/plan_a_v1/seed17/A0/final.npz")
image=(modal.Image.from_id("im-XBsJotZ03hrX4GP5jLMTWO")
       .env({"OPENBLAS_NUM_THREADS":"4","OMP_NUM_THREADS":"4","MKL_NUM_THREADS":"4"})
       .add_local_file(ROOT/"word_energy/__init__.py","/root/word_energy/__init__.py")
       .add_local_dir(ROOT/"word_energy/w2e","/root/word_energy/w2e",ignore=["**/__pycache__/**"]))
teacher_image=image.add_local_file(LOCAL/"teacher_vectors.npz","/input/teacher_vectors.npz")
volume=modal.Volume.from_name("word2energy-wt103-scale")
app=modal.App("word2energy-joint-distill")

@app.function(image=teacher_image,gpu="L4",cpu=4,memory=12288,timeout=2100,retries=0,volumes={"/results":volume})
def mine():
    import jax
    from word_energy.w2e import joint_distill as D
    if jax.default_backend() not in ("gpu","cuda"):raise RuntimeError("GPU unavailable")
    volume.reload()
    return D.mine(Path("/input/teacher_vectors.npz"),A0,BASE/"mining",volume.commit)

@app.function(image=image,gpu="L4",cpu=4,memory=8192,timeout=2100,retries=0,volumes={"/results":volume})
def train():
    import jax
    from word_energy.w2e import joint_distill as D
    if jax.default_backend() not in ("gpu","cuda"):raise RuntimeError("GPU unavailable")
    volume.reload()
    return D.train(BASE/"mining",A0,BASE/"student",volume.commit)

def top10(scores,anchors):
    import numpy as np
    scores[np.arange(len(anchors)),anchors]=-np.inf
    ids=np.arange(scores.shape[1])
    return [np.lexsort((ids,-v))[:10].tolist() for v in scores]

@app.function(image=image,cpu=4,memory=8192,timeout=900,retries=0,volumes={"/results":volume})
def rank_student(anchors:list[int]):
    import numpy as np
    from word_energy.w2e import objective_alignment as O,plan_a as A
    volume.reload()
    path=BASE/"student/student.npz";info=json.loads((BASE/"student/done.json").read_text())
    if A.sha(path)!=info["checkpoint_sha256"]:raise RuntimeError("Student checkpoint hash mismatch")
    # This function receives only anchor IDs and the student checkpoint; it does not load teachers or candidate lists.
    with np.load(path,allow_pickle=False) as f: rows=f["fields"]
    result={"checkpoint_sha256":info["checkpoint_sha256"],"anchors":anchors,
            "student":top10(O.joint_similarity(rows,np.array(anchors)),anchors),
            "visible":top10(A.similarity(rows,np.array(anchors),128),anchors)}
    A.atomic_json(BASE/"student/rankings.json",result);volume.commit();return result

@app.function(image=teacher_image,cpu=4,memory=8192,timeout=900,retries=0,volumes={"/results":volume})
def rank_teachers(anchors:list[int]):
    import numpy as np
    from word_energy.w2e import joint_distill as D,objective_alignment as O,plan_a as A
    volume.reload()
    if A.sha(A0)!=O.A0_SHA:raise RuntimeError("Wrong A0")
    common,w=D.teacher_load(Path("/input/teacher_vectors.npz"))
    manifest=json.loads((BASE/"mining/manifest.json").read_text())
    with np.load(A0,allow_pickle=False) as f: rows=f["fields"]
    a=O.joint_similarity(rows,np.asarray(anchors))
    lookup={int(word):i for i,word in enumerate(common)}
    if any(x not in lookup for x in anchors):raise RuntimeError("Teacher OOV anchor requires separate handling")
    wc=w[[lookup[x] for x in anchors]]@w.T
    scores=np.full((len(anchors),len(rows)),-np.inf,dtype=np.float64)
    scores[:,common]=wc
    scores[np.arange(len(anchors)),anchors]=-np.inf
    a[np.arange(len(anchors)),anchors]=-np.inf
    mix=.5*(D.softmax(a,manifest["T_A"])+D.softmax(scores,manifest["T_W"]))
    result={"anchors":anchors,"A0":top10(a,anchors),"word2vec":top10(scores,anchors),"mixture":top10(mix,anchors)}
    A.atomic_json(BASE/"teacher_rankings.json",result);volume.commit();return result

@app.local_entrypoint()
def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    m=mine.spawn();print("MINE_CALL",m.object_id,flush=True)
    manifest=m.get()
    (LOCAL/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print("MANIFEST",json.dumps(manifest),flush=True)
    t=train.spawn();print("TRAIN_CALL",t.object_id,flush=True)
    done=t.get()
    (LOCAL/"done.json").write_text(json.dumps(done,indent=2))
    print("DONE",json.dumps(done),flush=True)
    sys.path.insert(0,str(ROOT))
    from word_energy.w2e import big
    _,idx,panel=big.load_panel()
    anchors=[idx[p["anchor"]] for p in panel]
    s=rank_student.spawn(anchors);r=rank_teachers.spawn(anchors)
    print("RANK_CALLS",s.object_id,r.object_id,flush=True)
    (LOCAL/"student_rankings.json").write_text(json.dumps(s.get(),indent=2))
    (LOCAL/"teacher_rankings.json").write_text(json.dumps(r.get(),indent=2))
    print("RANKINGS_READY",flush=True)
