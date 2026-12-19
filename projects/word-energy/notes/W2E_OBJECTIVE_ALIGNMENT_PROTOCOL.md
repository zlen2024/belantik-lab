# Word2Energy — objective alignment and shared context pilot

Start from frozen tied A0 D128 seed17 final (MRR .126944, Hit 13/60). Historic S1 THRML .125575 and local W2V .181567. No new final panel or training labels from WordNet.

## hypothesis

The signed interaction score can optimize observed adjacency while lexical retrieval uses affinity of standalone energy landscapes. Try an objective directly matching a hardware-computable distribution affinity. Also test second-order context: words sharing a reliable neighbor may be semantically similar.

For word parameter vector θ=(h,J,a), let pθ(z)=exp(θ·T(z))/Z(θ), with z including 128 visible spins and 21 selectors. Joint (including selectors) log Bhattacharyya affinity is
L(θ,φ)=log Z((θ+φ)/2)−½ log Z(θ)−½ log Z(φ). It is nonpositive; same word gives 0. Gradient θ = ½(E_avg[T]−E_θ[T]), gradient φ analogous. All three distributions are standard 149-spin Ising stars with the same sparse topology. This differs from v1's visible-marginal affinity and from its signed pair score. Full joint affinity depends on latent gauge; preserve trainable selector signs within each model, measure visible-marginal retrieval as a fixed secondary diagnostic. Training uses classical exact reference before any THRML translation.

## controlled experiment, frozen before evaluation

Use remote volume Plan A seed17 pass1, SHA from manifest, 13,107,200 train positive events only. Build sparse center/context counts. For count≥2, define positive PMI max(log(n_wc*N/(n_w*n_c)),0), using all counts in denominators and float64 products. Remove nonpositive and diagonal edges. Choose a fixed 1,048,576 eligible directed events (w,c) uniformly without replacement from the frozen full pass with PPMI(w,c)>0 and at least one other positive PMI center linked to c. Sample one alternative center v≠w,c from c's PPMI-weighted incoming neighbors, via sampling exactly excluding w. Exclude self on first-order positives as well. For all arms same centers and fixed negatives inherited from that manifest, resample no negatives (false negatives retained and disclosed). Pair selection seed 1808, alternative sample deterministic. Fail closed on insufficient eligible events. Keep duplicated corpus events and fixed peers each pass. Record target frequency, hub concentration, coverage and IDs hashes; no evaluation vocabulary/gold involved in pair generation.

| Arm | Positive | Score during training |
|---|---|---|
| O0 | observed neighbor c | original signed partition score |
| O1 | observed neighbor c | joint log BC |
| O2 | peer v with common context c | joint log BC |

All tied D128 from exact A0 checkpoint, four passes over the same selected 1,048,576 examples (4,194,304 positives per arm), common shuffled order per pass with seed 1808, batch 2048, SGD .02 every pass, five negatives per positive. All arms use intercept calibrated on all 2048×6 logits of the fixed first 2048 training examples to match mean sigmoid 1/6, by bisection (no eval); record inherited A0 bias. Same optimizer, logits and embedding gradients exact. Record calibration, initial/final train loss and gradient/parameter checks. One L4 per job, 20 min hard timeout, aggregate 12.58M positives. No further scale without reviewing result. A0 untouched.

## metrics and gate

Rank all 150k candidates, same 60 development anchors, exclude self, tie by ID. Freeze primary joint log BC for every arm including pretrained A0 under that readout. Secondary visible BC for every arm, to compare legacy A0 .126944 and W2V .181567. Report MRR, Hit count, Recall, paired cluster central 95% intervals (.025/.975, 20k draws seed1807) conditional on one seed. Report O1−O0 and O2−O1 within joint readout, latter tests entire peer policy. Also report whether either new arm beats historic A0 and W2V in primary/secondary readout. Advance only if final primary MRR improves both O0 and frozen A0 joint by ≥.01 and hit count no worse than either. This is an exploratory advancement gate, no significance claim without intervals/replication. Otherwise do not scale unchanged. Targets .50 and 55/60 are aspirations. No blind panel opened.

Exact fixture: brute force full 7-spin module and independent free spin, compare logZ, logBC, autodiff gradient to enumeration, symmetry, self=0, nonpositive, tie and repeated-token scatter. Only then start GPU. Hardware feasibility remains conditional on graph mapping and sampler audit.

## Review and verification before launch

Astra independently reviewed the plan and confirmed the revised matched intercept, peer sampling and advancement gate. [Lean] Pinned Lean 4.36.0 / Mathlib fc4f59e, `lake env lean --stdin`, theorem `log_affinity`, exit 0, imports `Mathlib.Analysis.SpecialFunctions.Log.Basic` and `Mathlib.Tactic.Ring`, axioms `propext`, `Classical.choice`, `Quot.sound`. For arbitrary real logweights u,v on a nonempty finite set, the log affinity of normalized exponentials equals log Z of their averaged logweights minus half the two log normalizers. This establishes the value identity, and gradients were checked separately.

[Ukur] Local `JAX_PLATFORMS=cpu .venv/Scripts/python.exe scripts/w2e_objective_fixture.py` exited 0. On random and frozen A0 rows, exact score/gradient/readout maximum differences 1.24e-14 and 2.89e-15; float32 score errors 2.16e-6 and 2.75e-6. Repeated-token scatter fixture passed. Compute log affinity as sum of per-module differences to reduce float32 cancellation.
