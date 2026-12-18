"""Run orchestration: train+evaluate one arm/seed, select lr, analyse, query, log to local MLflow."""
from __future__ import annotations

import json
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from word_energy.w2e import core, evaluate as E, gate, model as M, train as T

EPOCHS = 8
LR_GRID = (0.003, 0.01, 0.03, 0.1)
SEEDS = (17, 29, 43)
BOOT_KEY = 20261208
ARM_ORDER = ("B", "J0", "sharedJ", "J0K11", "sgns_u6", "sgns_u5", "sgns_t11")


def peak_rss_gib() -> float:
    """Peak working set of this process (Windows ctypes; resource.getrusage elsewhere)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return c.PeakWorkingSetSize / 2**30
    except Exception:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    except Exception:
        return float("nan")


def run_dir(out: Path, arm: str, seed: int, lr: float) -> Path:
    return out / f"{arm}_s{seed}_lr{lr:g}"


def save_params(path: Path, p, meta: dict):
    np.savez(path, meta=np.asarray(json.dumps(meta)), **{k: np.asarray(v) for k, v in p.items()})


def load_params(path: Path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        return {k: jnp.asarray(z[k]) for k in z.files if k != "meta"}, meta


def run_arm(arrays, manifest, out: Path, arm: str, seed: int, lr: float, epochs: int = EPOCHS, log=print):
    d = run_dir(out, arm, seed, lr)
    done = d / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    d.mkdir(parents=True, exist_ok=True)
    p, history, train_s = T.train(arm, arrays, seed, epochs, lr, ckpt=d / "ckpt.npz", log=log)
    meta = {"arm": arm, "seed": seed, "lr": lr, "epochs": epochs, "data_hashes": manifest["hashes"], "history": history}
    save_params(d / "params.npz", p, meta)
    t0 = time.perf_counter()
    r = E.evaluate_arm(arm, p, arrays)
    eval_s = time.perf_counter() - t0
    np.savez(d / "ce_doc.npz", ce_doc_T=r["ce_doc_T"], ce_doc_T1=r["ce_doc_T1"])
    summary = {"arm": arm, "seed": seed, "lr": lr, "epochs": epochs, "T": r["T"],
               "ce_T": float(r["ce_doc_T"].mean()), "ce_T1": float(r["ce_doc_T1"].mean()),
               "final_train_loss": history[-1]["train_loss"], "train_seconds_this_session": train_s, "eval_seconds": eval_s,
               "n_active_params": M.n_active_params(arm, p), "peak_rss_gib": peak_rss_gib()}
    done.write_text(json.dumps(summary, indent=2))
    return summary


def select_lr(out: Path, arms=ARM_ORDER, seed: int = SEEDS[0]):
    sel = {}
    for arm in arms:
        rows = [json.loads((run_dir(out, arm, seed, lr) / "done.json").read_text()) for lr in LR_GRID if (run_dir(out, arm, seed, lr) / "done.json").exists()]
        if len(rows) != len(LR_GRID):
            raise RuntimeError(f"tuning incomplete for {arm}: {len(rows)}/{len(LR_GRID)}")
        best = min(rows, key=lambda r: (r["ce_T"], r["lr"]))
        sel[arm] = {"lr": best["lr"], "ce_T": best["ce_T"], "grid": {str(r["lr"]): r["ce_T"] for r in rows},
                    "edge": best["lr"] in (LR_GRID[0], LR_GRID[-1])}
    (out / "lr_selection.json").write_text(json.dumps(sel, indent=2))
    return sel


def _doc_ce(out, arm, seed, lr, T1=False):
    z = np.load(run_dir(out, arm, seed, lr) / "ce_doc.npz")
    return z["ce_doc_T1" if T1 else "ce_doc_T"]


def analyze(arrays, manifest, out: Path, sel: dict, similarity=None):
    log_f = np.log(arrays["f_pair"])
    pairs, doc = arrays["dev_pairs"], arrays["dev_doc"]
    uni = E.unigram_ce(log_f, pairs, doc)
    ce = {a: np.stack([_doc_ce(out, a, s, sel[a]["lr"]) for s in SEEDS]) for a in ARM_ORDER}  # [seed, doc]
    ce1 = {a: np.stack([_doc_ce(out, a, s, sel[a]["lr"], True) for s in SEEDS]) for a in ARM_ORDER}
    # intervention on frozen B checkpoints: same T as B (primary), refit T (sensitivity)
    inter, inter_refit = [], []
    for s in SEEDS:
        p, meta = load_params(run_dir(out, "B", s, sel["B"]["lr"]) / "params.npz")
        T_B = json.loads((run_dir(out, "B", s, sel["B"]["lr"]) / "done.json").read_text())["T"]
        q = M.product_of_marginals_params(p)
        inter.append(E.evaluate_arm("B", q, arrays, T=T_B)["ce_doc_T"])
        inter_refit.append(E.evaluate_arm("B", q, arrays)["ce_doc_T"])
    inter, inter_refit = np.stack(inter), np.stack(inter_refit)
    ndoc = ce["B"].shape[1]
    uni_s = np.broadcast_to(uni, (len(SEEDS), ndoc))
    boot = lambda a, b: E.paired_bootstrap((a - b).mean(axis=0), key=BOOT_KEY)
    diffs = {
        "sgns_u6_vs_unigram": boot(ce["sgns_u6"], uni_s), "B_vs_unigram": boot(ce["B"], uni_s), "B_vs_sgns_u6": boot(ce["B"], ce["sgns_u6"]),
        "B_vs_sgns_u5_sensitivity": boot(ce["B"], ce["sgns_u5"]), "B_vs_sgns_t11": boot(ce["B"], ce["sgns_t11"]),
    }
    gains = {"J0_matched_K": boot(ce["J0"], ce["B"]), "shared_J": boot(ce["sharedJ"], ce["B"]),
             "J0_matched_params": boot(ce["J0K11"], ce["B"]), "product_of_marginals": boot(inter, ce["B"])}
    gains_refit = {"product_of_marginals_refit_T": boot(inter_refit, ce["B"])}
    se = float((ce["B"] - ce["sgns_u6"]).mean(axis=0).std(ddof=1) / np.sqrt(ndoc))
    power_ok = bool(2.487 * se <= gate.CE_MARGIN)
    cov = bool(manifest.get("coverage_threshold_90pct_met", False))
    sensitive = diffs["sgns_u6_vs_unigram"]["U95"] < 0
    per_seed = {a: {str(s): {"ce_T": float(ce[a][i].mean()), "ce_T1": float(ce1[a][i].mean())} for i, s in enumerate(SEEDS)} for a in ARM_ORDER}
    result = {
        "unigram_ce": float(uni.mean()), "ce_mean_T": {a: float(ce[a].mean()) for a in ARM_ORDER},
        "ce_mean_T1": {a: float(ce1[a].mean()) for a in ARM_ORDER}, "intervention_ce_sameT": float(inter.mean()),
        "intervention_ce_refitT": float(inter_refit.mean()), "per_seed": per_seed, "selection": sel,
        "diffs_ce_first_minus_second": diffs, "H2_gains_comparator_minus_B": gains, "H2_sensitivity": gains_refit,
        "ce_se_B_minus_sgns_u6_docs": se, "min_detectable_ce_diff_80pct": 2.487 * se, "power_ok": power_ok,
        "coverage_ok": cov, "similarity_available": similarity is not None, "benchmark_sensitive": bool(sensitive),
        "H1_ce_component": gate.h1_ce_component(diffs["sgns_u6_vs_unigram"], diffs["B_vs_unigram"], diffs["B_vs_sgns_u6"]),
        "H1": gate.h1_decision(diffs["sgns_u6_vs_unigram"], diffs["B_vs_unigram"], diffs["B_vs_sgns_u6"], similarity, cov, power_ok),
        "H2": gate.h2_decision(gains, sensitive_ok=bool(sensitive)),
        "H2_correlation_dependence_note": gate.correlation_dependence_note(gains["product_of_marginals"]),
        "n_docs": int(ndoc), "n_seeds": len(SEEDS), "bootstrap": {"draws": 10000, "key": BOOT_KEY, "one_sided": 0.95},
        "final_evaluation": "not_run: no blind split and no licensed similarity set",
    }
    (out / "analysis.json").write_text(json.dumps(result, indent=2))
    return result


def query(p, arm: str, vocab: list[str], word: str, cues: list[str], top: int = 10):
    """Rank every candidate v for centre `word` given cue tokens (context API). Ising arms only for m>0."""
    spec = M.ARMS[arm]
    idx = {w: i for i, w in enumerate(vocab)}
    w = idx[word]
    if not cues:
        row = np.asarray(M.g_matrix(arm, p))[w]
    else:
        if spec.kind != "ising":
            raise ValueError("context scoring is defined for Ising arms")
        import jax
        V = len(vocab)
        J = M.word_J(spec, p, jnp.arange(V))
        lam = M.lam_vec(p, spec.K, spec)
        c = jnp.asarray([idx[x] for x in cues])
        f = lambda hv, Jv: M.gamma(p) * core.context_score(p["h"][w], J[w], p["h"][c], J[c], hv, Jv, lam)
        row = np.asarray(jax.vmap(f)(p["h"], J))
    order = np.argsort(-row)[:top]
    return [(vocab[i], float(row[i])) for i in order]
