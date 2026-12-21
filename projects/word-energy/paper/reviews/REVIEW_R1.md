# Review round 1 (Opus reviewer agent, 2026-12-01, repo HEAD d03b12b → 8db7352 during review)

**Overall 7.6/10.** Sub-scores: problem 7.0; literature 6.0; references 7.0; technical 8.0; empirical/number fidelity 8.8; clarity 7.0; limitations 8.5.

Number audit: ~95 numbers checked (all tables, abstract, §4, §7 text, Bonferroni thresholds, costs, timeline hashes): **no fabricated or mis-transcribed numbers**; equations all verified (incl. against `ising_selector_b.py`).

## Critical
- C1 For k ≤ 2 the host already computes the exact posterior (normaliser needs all emissions), so the sampler does no useful computational work; reframe RQ3 as a sampler-fidelity audit, say so in §1, §5.2, Limitations.

## Major
- M1 P46 finished (`736b427`, `p46_reduce_M3`) — replace placeholder; update HEAD.
- M2 "Everything preregistered before code/data" too strong: S1b post-hoc exploratory; PW-EVAL read in S1 build; G3 exact arm seen pre-run; critic diagnostics post hoc; programme-level adaptivity.
- M3 `G3Linear.lean` proves an algebraic identity (gradient error linear in posterior error), not unbiasedness.
- M4 Finite PT is not unbiased; say bias of gradient is linear in posterior bias.
- M5 Press & Wolf mis-attributed (they recommend tying in NNLMs; tying detrimental in word2vec).
- M6 Missing related work: sparse p-bit Ising machines (Aadit 2022, Niazi 2024, Camsari 2017), minor embedding (Choi 2008; Cai et al. 2014), physical RBM (Dumoulin 2014), decoration transformation (Syozi 1951; Fisher 1959), Hamiltonian replica exchange (Sugita & Okamoto 2000; Fukunishi 2002), chromatic Gibbs (Gonzalez 2011), Geweke 2004 / Talts 2018 (SBC), pseudoword critiques (Gaustad 2001; Pilehvar & Navigli 2014), word RBMs (Hinton & Salakhutdinov 2009; Dahl 2012), multi-sense (Reisinger & Mooney 2010; Camacho-Collados & Pilehvar 2018); uncited `pilehvar2019wic`.
- M7 Metric definitions (AUC_bal, SE in z, τ/ESS estimators, ladder {1,.7,.5,.35,.25}, DEO swaps, per-rung φ, C=32, warm, clip 5, CF at rung s uses sκ) needed in an appendix.
- M8 Fill TBDs: easy-tertile AUCs (derivable: IB2≈.583, B2≈.627, B2-d6≈.624 — must be taken from artifact), cost TBDs.
- M9 Figures needed: gadget/placement schematic, P40→P44 bias figure, S1 per-target Δ.
- M10 Title/abstract over-reach; "trained correctly" only for 5–8 steps; subtitle confusing; abstract ≤ 250 words.

## Minor (selection)
Overfull boxes (proof sketch, G1 table); float placement; "bit-for-bit" over-generalised; hedge "no full-state write" (84k chars unread); R5b wall-time 3.5–5.5×; R5c .999976; R5d 18/60 unresolvable; R5g 46 pass/44 inconclusive; cluster flip "related to" SW (Wolff 1989 closer); LLM critics not independent; drop cf. Li & Jurafsky on objective; report IID d_k spread; S1 power shortfall; MLflow snapshot date; cost-cap history (USD 5 at P44, raised to 10 after); Lean arcosh step not formalised; missing limitations (3 seeds, start from classical checkpoint, P44 minibatches include known hard windows, ~2k-cue vocab, O(|V|) host normaliser); `kidger2021equinox` type.

## Reference metadata corrections supplied by reviewer (web)
- amico2026thermalizing: Amico, Jelinčič, Nancarrow, Tyrpak, Roberts, Morton, Sakthivadivel, Gopal, Verdon (arXiv:2608.01615).
- verdon2026framework: Verdon, Tyrpak (Leo), Lockwood, Morton, Neagoe, Sugolov, MacCormack, Amico (arXiv:2608.01612).
- press2017using: EACL 2017 vol. 2 pp. 157–163 (E17-2025). arora2018linear TACL 6:483–495. neelakantan2014 pp. 1059–1069. bartunov2016 PMLR 51:130–138. athiwaratkun2017 pp. 1645–1656. bowman2016 pp. 10–21. li2015 pp. 1722–1732. mikolov2013 pp. 3111–3119. lecun2006 editors Bakır et al.
