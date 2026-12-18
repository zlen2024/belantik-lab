"""Vocabulary coverage audit (prereg notes/W2E_VOCAB_COVERAGE_PREREG.md). No training."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from word_energy.w2e import wn

out = Path(__file__).resolve().parents[1] / "experiments/w2e/vocabcov"
out.mkdir(parents=True, exist_ok=True)
syn = wn.parse_wordnet()
syns, nsyn = wn.lemma_synonyms(syn)
counts = wn.fit_counts()
panel, stats = wn.build_panel(syns, nsyn, counts)
cov = wn.coverage(panel, counts)
(out / "panel.json").write_text(json.dumps({"panel": panel, "stats": stats, "wn_sha256": wn.sha_file(wn.WN_TAR)}, indent=1))
(out / "coverage.json").write_text(json.dumps({"stats": stats, "coverage": cov, "n_fit_types": len(counts), "n_fit_tokens": sum(counts.values())}, indent=1))
print(json.dumps(stats)); print("types", len(counts), "tokens", sum(counts.values()))
for V, r in cov["sizes"].items(): print(V, json.dumps(r))
