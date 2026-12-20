"""Stage common train vocabulary and normalized local Word2Vec vectors."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from word_energy.w2e.plan_a import sha
BASE=ROOT/"experiments/w2e/corpus103"
OUT=ROOT/"experiments/w2e/joint_distill_v1"
EXPECTED="fcbd3a6d8dee4930cf3dbf77b3661f336d31c80f78fa7affda44a146326a5b3d"
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    file=BASE/"word2vec300_standard/word2vec300.npz"
    if sha(file)!=EXPECTED:raise RuntimeError("Teacher checkpoint hash mismatch")
    vocab=json.loads((BASE/"vocab150k.json").read_text())
    with np.load(file,allow_pickle=False) as saved:
        widx={w:i for i,w in enumerate(saved["vocab"].tolist())}
        ids=np.array([i for i,w in enumerate(vocab) if w in widx],dtype=np.int32)
        vectors=np.ascontiguousarray(saved["vectors"][[widx[vocab[i]] for i in ids]],dtype=np.float32)
    norm=np.linalg.norm(vectors,axis=1,keepdims=True)
    if len(ids)!=149459 or not np.isfinite(vectors).all() or (norm<=0).any():
        raise RuntimeError("Unexpected common vocab or norm")
    vectors/=norm
    target=OUT/"teacher_vectors.npz";np.savez(target,ids=ids,vectors=vectors)
    info={"teacher_checkpoint_sha256":EXPECTED,"vocab_sha256":sha(BASE/"vocab150k.json"),
          "teacher_stage_sha256":sha(target),"common":len(ids),"missing":len(vocab)-len(ids)}
    (OUT/"teacher_stage.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(info),flush=True)
if __name__=="__main__":main()
