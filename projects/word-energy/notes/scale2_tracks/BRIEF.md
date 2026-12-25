# Brief bersama: scale dan kurangkan kerja CPU (26 Disember 2026)

**Goal:** the next version of the strong-chain SGNS model that (1) removes as much host-CPU work as possible and (2) scales to a larger vocabulary, more text and larger D, still trained from THRML spin samples only.

**Read first (in projects/word-energy):** notes/W2E_CHAIN_RESULT.md, notes/W2E_CHAIN_CRITIC.md, notes/W2E_MEANING_RESULT.md, experiments/w2e/sgns_chain_v1/chain.py, and in experiments/w2e/sgns_scale_v1/: rw.py, rw_fast.py, data.py, modal_train.py. Earlier findings: notes/scale_tracks/TRACK_A..E.md (skim the one nearest to yours).

**Where we are (TEST-2, 3 seeds, gain = AUC - .5):** V=1000, 190 articles, 600k positives. D=24: samples .0568, exact .0587, K=0 .0486, Word2Vec .0629. D=48: .0596, .0614, .0489, .0642. Schedule on/off/free 1024/512/512, warm-up 32/32/256. Hub tau 72/80/88 at D=24/48/96. Usage similarity: on par with Word2Vec.

**What the host CPU still does:** writes fields h, g for each pair; reprograms couplings for each phase (three programs on one placement); subtracts the label from the hub count; multiplies that error by the difference of clamped moments; applies the lr and updates the embedding table; averages hubs (exact P(y)) when scoring; computes cosines.

**Hard rules**
- Start from random numbers. No pretrained model or old checkpoint as init, teacher or component of a training run. Trained embeddings in runs/many may be read for measurement only.
- Couplings must really be used; J=0 must fail. The final gradient must come from THRML samples; exact formulas are for checking. Say exactly what the host does.
- Any change that also helps Word2Vec must be given to Word2Vec and to the exact arm too.
- Development data: FIT and the OLD v1 DEV (../sgns_spin_v1/runs/data.npz, dev_*). NEVER open or score: dev_*/test_* in sgns_scale_v1/runs/data.npz, sgns_chain_v1/runs/test2.npz, v1 test_*, SemCor, holdout, GATE, PW-EVAL. The usage reference in meaning_v1 has been scored once: any new use is exploratory and must be labelled so.
- No Modal or other paid cloud, no downloads, no uploads, no installs, no git commands that change anything, no edits to existing files. Write only in .tmp/tracks2/<X>/ and notes/scale2_tracks/TRACK_<X>.md. Do not stop processes you did not start. Do not spawn agents.
- Shared laptop with under 1 GB free RAM. ALWAYS run Python through `bash .tmp/tracks2/slot.sh "<windows path to script.py>" args` from projects/word-energy (queue of 2 across all tracks, 300 s limit, runs from experiments/w2e/sgns_chain_v1; set the Bash timeout to 600000 ms). One job at a time, about a minute each, under ~400 MB. No full sampled training: hand over a ready config.
- Report failures and ties plainly. Label each number exact / THRML / surrogate / inference, with seeds. Simulator, not chip: no speed, energy or hardware claims. Facts about the real Z1 only with a source already in the repository; otherwise write "tidak diketahui".

**Report (TRACK_<X>.md, max ~120 lines, Bahasa Melayu with English technical terms):** one-line verdict; table of measurements; the single best recipe with exact parameters; what host work it removes or adds; compute cost relative to the current schedule; degree, two-colourability and Z1 placement impact; risks; what would falsify it. Finish within ~45 minutes. A clear negative result is useful.
