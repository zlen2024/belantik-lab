# independent overlap check: v3 training lists (positives, negatives) and Wiktionary positives against the final word columns
import sys,json,numpy as np;from pathlib import Path;P=Path(__file__).resolve().parents[3];sys.path[:0]=[str(P),str(P/"scripts")];import audit_gaussian_comparison as A;from word_energy.w2e import qwen_distill as Q,wikilex as W
w=[A.norm(x) for x in json.loads((P/"hf_release/word2energy-v3/vocab.json").read_text(encoding="utf8"))];d=W.load_stage(P/"experiments/w2e/wikilex_v1/wikilex_pairs.npz");q,c=Q.lists(json.loads((P/"experiments/w2e/qwen_distill_v1/fit_teacher.json").read_text()),d);k=lambda a,b:tuple(sorted((a,b)))
pos={k(w[a],w[b]) for a,r in zip(q,c) for b in r[:Q.POS]};neg={k(w[a],w[b]) for a,r in zip(q,c) for b in r[Q.POS:]};wik={k(w[int(a)],w[int(b)]) for a,b in d["fit_pos"]};anc={w[a] for a in q}
print("fit arrays",[x for x in d])
t=set(np.load(P/"experiments/w2e/sim9_v1/runs/src.npz")["words"].tolist())
for n in("simverb","mturk771","rw"):
    r=[l.split("\t")[:2] for l in (P/f"data/similarity_v4/clean/final_{n}.tsv").read_text(encoding="utf8").splitlines()];r=[k(*x) for x in r if x[0] in t and x[1] in t];print(n,len(r),"qwen pos",sum(x in pos for x in r),"qwen neg",sum(x in neg for x in r),"wiktionary",sum(x in wik for x in r),"pairs with a Qwen anchor word",sum(x[0] in anc or x[1] in anc for x in r))
