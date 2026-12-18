"""Phase A integration: CLI synthetic smoke (train, save, reload, query, evaluate, gate status)."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_cli_synthetic_smoke_end_to_end_and_query_parity():
    with tempfile.TemporaryDirectory(dir=ROOT / ".tmp" if (ROOT / ".tmp").exists() else None) as d:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/w2e_cli.py"), "synth-smoke", "--out", d], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        res = json.loads((Path(d) / "smoke.json").read_text())
        for arm in ("B", "J0", "sgns_u6"):
            assert np.isfinite(res[arm]["ce_T"]) and res[arm]["T"] > 0
            assert res[arm]["ce_T"] <= res[arm]["ce_T1"] + 1e-9  # T* is a minimiser, so it cannot be worse than T=1
        assert res["gate_status"]["H1"] == "INCONCLUSIVE"
        # stored scorer and CLI scorer agree: query(m=0) equals the full score matrix row
        q = subprocess.run([sys.executable, str(ROOT / "scripts/w2e_cli.py"), "query", "--run", str(Path(d) / "runs/B_s17_lr0.03"),
                            "--data", str(Path(d) / "data"), "--word", "w0", "--top", "3"], capture_output=True, text=True)
        assert q.returncode == 0, q.stderr[-1500:]
        top = [line.split("\t") for line in q.stdout.strip().splitlines() if "\t" in line]
        for (w, s), (w2, s2) in zip(top, res["query_top3"]):
            assert w == w2 and abs(float(s) - s2) < 1e-4
        assert len(res["query_ctx_top3"]) == 3
