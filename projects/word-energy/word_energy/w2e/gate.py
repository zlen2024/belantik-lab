"""Frozen H1/H2 decision rules (plan §7). A NaN or missing mandatory input never yields GO or STOP."""
from __future__ import annotations

import math

GO, STOP, INCONCLUSIVE = "GO", "STOP", "INCONCLUSIVE"
CE_MARGIN, RHO_MARGIN, H2_MARGIN = 0.02, 0.03, 0.01


def _ok(*xs) -> bool:
    return all(x is not None and isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def h1_ce_component(sgns_vs_uni, b_vs_uni, b_vs_sgns, sensitive_ok=True):
    """CE-only part. Each argument is a dict with L95/U95 of CE(first)-CE(second)."""
    try:
        s_u, b_u, b_s = sgns_vs_uni["U95"], (b_vs_uni["L95"], b_vs_uni["U95"]), (b_vs_sgns["L95"], b_vs_sgns["U95"])
    except (KeyError, TypeError):
        return INCONCLUSIVE
    if not _ok(s_u, *b_u, *b_s) or not sensitive_ok:
        return INCONCLUSIVE
    if not s_u < 0:
        return INCONCLUSIVE  # baseline not sensitive: SGNS does not beat unigram
    if b_u[0] >= 0 or b_s[0] > CE_MARGIN:
        return STOP
    if b_u[1] < 0 and b_s[1] <= CE_MARGIN:
        return GO
    return INCONCLUSIVE


def h1_decision(sgns_vs_uni, b_vs_uni, b_vs_sgns, rho_diff, coverage_ok, power_ok):
    """Combined H1. rho_diff = CI of rho(B)-rho(SGNS) with L95/U95, or None when no licensed similarity set."""
    if not (coverage_ok is True and power_ok is True):
        return INCONCLUSIVE
    ce = h1_ce_component(sgns_vs_uni, b_vs_uni, b_vs_sgns)
    if rho_diff is None or not isinstance(rho_diff, dict) or not _ok(rho_diff.get("L95"), rho_diff.get("U95")):
        return INCONCLUSIVE
    if ce == STOP or rho_diff["U95"] < -RHO_MARGIN:
        return STOP
    if ce == GO and rho_diff["L95"] >= -RHO_MARGIN:
        return GO
    return INCONCLUSIVE


def h2_decision(gains: dict, sensitive_ok=True):
    """gains: name -> {L95,U95} of CE(comparator)-CE(B). All four comparisons must be present."""
    required = {"J0_matched_K", "shared_J", "J0_matched_params", "product_of_marginals"}
    if not sensitive_ok or set(gains) != required:
        return INCONCLUSIVE
    for g in gains.values():
        if not isinstance(g, dict) or not _ok(g.get("L95"), g.get("U95")):
            return INCONCLUSIVE
    if any(g["U95"] < H2_MARGIN for g in gains.values()):
        return STOP
    if all(g["L95"] >= H2_MARGIN for g in gains.values()):
        return GO
    return INCONCLUSIVE


def correlation_dependence_note(gain: dict):
    """Intervention with L95>0 but U95<margin: dependence on correlations below practical margin."""
    return bool(_ok(gain.get("L95"), gain.get("U95")) and gain["L95"] > 0 and gain["U95"] < H2_MARGIN)
