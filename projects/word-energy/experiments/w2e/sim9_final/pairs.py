"""Reads ONLY the two word columns of final_*. Prints counts, never words or scores. Writes runs/banned_final.npy = old banned pairs + every final pair inside the table."""
import sys, json, hashlib; from pathlib import Path; import numpy as np
H = Path(__file__).resolve().parent; P = H.parents[2]; R1 = H.parent / "sim9_v1/runs"; F = ("simverb", "mturk771", "rw")
def pairs(n): return [tuple(l.split("\t")[:2]) for l in (P / f"data/similarity_v4/clean/final_{n}.tsv").read_text(encoding="utf8").splitlines()]
if __name__ == "__main__":
    z = np.load(R1 / "src.npz"); w = z["words"].tolist(); ix = {a: i for i, a in enumerate(w)}; v4 = set(json.loads((P / "hf_release/word2energy-v4/vocab.json").read_text(encoding="utf8"))); old = np.load(R1 / "banned_pairs.npy"); K = {tuple(sorted(map(int, q))) for q in old}; new = set(); o = {}
    for n in F:
        q = pairs(n); t = [tuple(sorted((ix[a], ix[b]))) for a, b in q if a in ix and b in ix]; o[n] = dict(file=len(q), in_v4=sum(a in v4 and b in v4 for a, b in q), in_table=len(t), already_banned=sum(x in K for x in t), new_words_needed=len({x for p in q if p[0] in v4 and p[1] in v4 for x in p if x not in ix})); new |= set(t)
    a = np.array(sorted(K | new), np.int32); f = H / "runs/banned_final.npy"; assert not f.exists(); np.save(f, a); o["banned"] = dict(old=len(K), total=len(a), sha256=hashlib.sha256(f.read_bytes()).hexdigest()); (H / "coverage.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
