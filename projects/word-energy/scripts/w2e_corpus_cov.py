import json, sys, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from word_energy.w2e import corpus103 as C
out = Path(__file__).resolve().parents[1] / "experiments/w2e/corpus103"; out.mkdir(parents=True, exist_ok=True)
P = json.load(open(out.parent / "vocabcov/panel.json"))["panel"]
ex = C.wt2_train_titles()
counts, st = C.count_all(ex)
pickle.dump(dict(counts), open(out / "counts.pkl", "wb"))
cov = C.grid_coverage(P, counts)
g = np.array([counts[w] for p in P for w in p["gold"]])
ceil = {"gold_n": len(g), "ge1": float((g >= 1).mean()), "ge5": float((g >= 5).mean())}
res = {"corpus": st, "wt2_excluded_titles": len(ex), "ceiling": ceil, "coverage": cov}
(out / "coverage.json").write_text(json.dumps(res, indent=1))
print(st, ceil)
for V, r in cov["sizes"].items():
    print(V, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("available","min_count_at_V","gold_coverage_orig","anchors_in_vocab","anchors_eligible","eligible_per_tertile","gold_lt20_frac","gold_lt50_frac","gold_count_in_vocab_median")})
