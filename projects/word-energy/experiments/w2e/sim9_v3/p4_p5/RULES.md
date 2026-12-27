P5 rules, written before any P5 run (27 Dec 2026).
Trace: real THRML hub counts, read every 4 sweeps from sweep 4 to 1408, 256 pairs x 8 independent chains. Exact reference from rw.marginals.
Reader for K: mean hub count -> host lookup L_K (equal-evidence response of K -> response of K=1.25; identity at 1.25). Equal scale for all K.
Equivalent noise = sd over chains of the mapped reading / slope of its mean on L_K(exact P_K). Bias = mean over chains - L_K(exact P_K).
Budgets 256 and 1408 sweeps, all reads after burn-in used, every 4 sweeps. Burn-in per K, budget and table = lowest RMS error on a separate pair set (chunk 99); tested on chunks 100, 101, 102.
Tables: soft_K1.25 s1 (x 2^-17) and final_K1.25 s0 (x 2^lr). PASS for a K>0: equivalent noise at least 20% below K=0 in all 6 cells at a budget, and RMS error not higher than K=0. Otherwise close per sweep.
Sensitivity in favour of the chain: best burn-in in hindsight on the test cells. Second scale: linear calibration (no lookup). Per read: 8 evenly spaced reads.
