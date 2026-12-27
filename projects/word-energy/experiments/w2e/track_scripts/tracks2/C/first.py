"""Finishes the token manifest (tokens.py stopped after writing its outputs, on deleting its temp file), then runs parity and coverage."""
import hashlib, json, runpy, numpy as np
from pipe import HERE
z = np.load(HERE / "vocab.npz"); c = z["count"]; N = 35567394; i = {}
for p, n in (("train", N), ("dev", 265928)):
    t = np.memmap(HERE / f"tok_{p}.bin", np.uint16, "r"); a = np.load(HERE / f"art_{p}.npy"); assert int((t != 65534).sum()) == n and a[-1] == len(t); i[p] = dict(article_texts=len(a) - 1, tokens=n, sha256=hashlib.sha256(t.tobytes()).hexdigest())
i["types"] = 302883; i["by_V"] = {V: dict(token_coverage=round(float(c[:V].sum() / N), 4), count_of_last_word=int(c[V - 1])) for V in (1000, 5000, 10000, 20000, 30000)}
(HERE / "manifest_tokens.json").write_text(json.dumps(i, indent=1)); print(json.dumps(i), flush=True)
runpy.run_path(str(HERE / "parity.py")); runpy.run_path(str(HERE / "coverage.py"))
