"""A/B-2 descriptive analysis (prereg notes/W2E_PREREG_PHASE_AB2.md). Does not touch H1/H2 verdicts."""
import json
from pathlib import Path

import numpy as np

from word_energy.w2e import evaluate as E, experiment as X

BAND = 0.005


def label(ci):
    return "lebih_baik" if ci["U95"] < -BAND else ("lebih_buruk" if ci["L95"] > BAND else "sama")


def analyze(out: Path):
    sel = json.loads((out / "lr_selection.json").read_text())
    sel2 = json.loads((out / "lr_selection_ab2.json").read_text())
    allsel = {**sel, **sel2}
    arms = ("B", "sgns_t11", "sgns_u6", "B_signed", "sgns_sb11")
    ce = {a: np.stack([X._doc_ce(out, a, s, allsel[a]["lr"]) for s in X.SEEDS]) for a in arms}
    ce1 = {a: np.stack([X._doc_ce(out, a, s, allsel[a]["lr"], True) for s in X.SEEDS]) for a in arms}
    boot = lambda a, b: E.paired_bootstrap((ce[a] - ce[b]).mean(axis=0), key=X.BOOT_KEY)
    d = {"delta1_sb11_minus_t11": boot("sgns_sb11", "sgns_t11"), "delta2_Bsigned_minus_B": boot("B_signed", "B"),
         "sb11_minus_u6": boot("sgns_sb11", "sgns_u6"), "Bsigned_minus_u6": boot("B_signed", "sgns_u6")}
    for k in ("delta1_sb11_minus_t11", "delta2_Bsigned_minus_B"):
        d[k]["label"] = label(d[k])
    res = {"ce_T": {a: float(ce[a].mean()) for a in arms}, "ce_T1": {a: float(ce1[a].mean()) for a in arms},
           "per_seed_ce_T": {a: [float(ce[a][i].mean()) for i in range(3)] for a in arms}, "diffs": d,
           "selection": sel2, "T": {a: float(np.mean([json.loads((X.run_dir(out, a, s, allsel[a]["lr"]) / "done.json").read_text())["T"] for s in X.SEEDS])) for a in arms},
           "note": "descriptive control; H1 stays INCONCLUSIVE and H2 stays STOP"}
    (out / "ab2_analysis.json").write_text(json.dumps(res, indent=2))
    return res
