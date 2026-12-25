# Brief bersama untuk 5 track penyelidikan (26 Disember 2026)

**Goal:** a spin graph that stays placeable on the ideal Z1 grid as dimension D grows, on which SGNS embeddings can be TRAINED FROM THRML SPIN SAMPLES ONLY, reaching >= 90% of the gain (AUC - .5) of exact-gradient training and of plain Word2Vec with the same data, D and seed.

**Read first (in projects/word-energy):** notes/W2E_SCALE_GOAL.md, notes/W2E_SCALE_CRITIC2.md, notes/W2E_SCALE_PROTOCOL.md, experiments/w2e/sgns_scale_v1/rw.py, train.py, surrogate.py, eval_old.py.

**Where we are (D=8, seed 0, old DEV, 600k positives):** Word2Vec .0610 (lr .2); exact shared-error rule .0604 (lr .28), .0598 (lr .4); THRML samples only, schedule on/off/free = 512/128/64: .0535 (lr .4), .0522 (lr .28), i.e. 89%. Schedule 1024/512/128 is training now (seeds 0, 1), predicted ~96% by surrogate.py. Known: with hub +1 the s-a-t mediator (alpha 1.344 for J=1) has variance inflation 8.2; hub -1 is independent; hub tau in the free phase 27 (D=8) to 45 (D=64). Main noise = clamped +1 moments, then P-bar.
K=.5 chain coupling adds only ~+.0033 gain at D=32 over K=0; most sharing between wheels is done by the host averaging hub counts.

**Hard rules**
- Start from random numbers. No Word2Vec, Google News, RoBERTa, Qwen, Wiktionary or old checkpoint as init, teacher or component.
- Couplings must really be used; J=0 must fail. Gradient of the final method must come from THRML samples only (exact formulas are for checking). Say exactly what the host CPU does.
- Any change that also helps Word2Vec (optimizer, averaging, schedule, data) must be given to Word2Vec and the exact arm too.
- Only FIT and the OLD v1 DEV (../sgns_spin_v1/runs/data.npz, dev_*). NEVER open or score dev_*/test_* in sgns_scale_v1/runs/data.npz, v1 test_*, SemCor, holdout, GATE or PW-EVAL.
- No paid cloud, no uploads, no installs, no git commands that change anything, no edits to existing files. Write only in your folders: .tmp/tracks/<X>/ and notes/scale_tracks/TRACK_<X>.md. Do not stop processes you did not start. Do not spawn agents.
- Shared laptop (12 threads, little free RAM, two trainings running): one python process at a time, set OMP_NUM_THREADS=2 and XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2", keep each script around 1-2 minutes and under ~1 GB. Prefer exact transfer matrices, small enumeration and surrogate noise over long training. A full THRML training is 45+ min: do NOT run one; hand over a ready config instead.
- Python: projects/word-energy/.venv/Scripts/python.exe. Run from experiments/w2e/sgns_scale_v1 so that imports work.
- Report failures and ties plainly. Label each number: exact / THRML / surrogate / inference, with seeds.

**Report (TRACK_<X>.md, max ~120 lines, Bahasa Melayu with English technical terms):** verdict in one line; table of what was measured; the single best recipe with exact parameters; predicted gain and compute cost relative to the 1024/512/128 schedule; graph degree, two-colourability and Z1 impact; risks; what would falsify it. Finish within ~40 minutes; a clear negative result is useful.

**Running code:** always through `bash .tmp/tracks/slot.sh "<windows path to script.py>" args` (from projects/word-energy). It sets the working folder, threads and a queue of at most 2 scripts across all tracks; waiting there is normal, so set the Bash timeout to 600000 ms. Free RAM was 1.4 GB: load small arrays, batch, and stay under ~500 MB if you can.
