# Review round 2 (same Opus reviewer agent, 2026-12-01, repo HEAD 8db7352)

**Overall 8.6/10** (R1: 7.6). Sub-scores: problem 8.5; literature 8.3; references 8.5; technical 8.5; empirical/number fidelity 9.0; clarity 8.3; limitations 9.0. Cap 9.0 while G4 pending.

~120 numbers checked over two rounds; no unsourced or mismatched numbers beyond the minor imprecisions below. All R1 critical/major items verified as addressed.

## Applied after R2 (scripts/revise_r2.py + manual)
- M1 "k≤2" qualifier on host-computable posterior corrected everywhere (posterior host-computable for every k; k≤2 is from the degree bound).
- M2 Statements: critics described as non-independent; provenance "copied or computed by paper/scripts/".
- Minor 1 initialisation wording (σ(b), not exact marginal σ(2b)); 2 parameter-consistency claim narrowed; 3 P46 H/S thresholds separated; 6 P47 verdict names with prefix; 8 S1 caption provenance; 9 P45–P47 local; R5g 46 pass / 44 inconclusive / 0 fail added (source ISING_B_RESULTS.md:1668); Fig. 2 caption notes raw counts and near-coincident Bonferroni lines.

## Still open (next loop)
- M3 Add a Z1 placement panel (k=1 certificate: 22 sites, surplus edges dashed) and redraw Fig. 1b (overlapping auxiliaries, unlabelled leaves).
- Minor 4 cite NCE (Gutmann & Hyvärinen 2010; Mnih & Teh 2012) and sampled softmax (Jean et al. 2015) for normaliser avoidance.
- Minor 5a Fig. 2 legend overlaps histogram peak.
- Minor 7 optionally add Syozi (1951).
- Bib: niazi2024training volume/pages; jelincic2026efficient volume/article number; gaustad2001 venue label (student research workshop).
