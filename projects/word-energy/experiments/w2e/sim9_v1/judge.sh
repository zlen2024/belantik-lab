#!/bin/bash
# frozen judge command (PROTOCOL.md); one run only, the lock is written by judge9.py
a() { n="$1"; shift; o=$(printf ',%s' "$@"); printf '%s=%s' "$n" "${o:1}"; }; R=runs
PYTHONUTF8=1 ../../../.venv/Scripts/python.exe judge9.py --out result.json --teacher $R/teacher_default.npz --pca 96:1 --pca 96:1.5 \
 --arm "$(a 'spin THRML' $R/final_K1.25_J1.0_D96_p28M_s{0,1,2}.npy)" --arm "$(a 'no chain tuned THRML' $R/final_K0.0_J1.0_D96_p28M_s{0,1,2}.npy)" \
 --arm "$(a 'J off' $R/final_K1.25_J0.0_D96_p4.67M_s0.npy)" --arm "$(a 'shuffled teacher' $R/final_K1.25_J1.0_shuf_D96_p4.67M_s0.npy)" \
 --arm "$(a 'spin exact' $R/exact_spin_s{0,1,2}.npy)" --arm "$(a 'no chain tuned exact' $R/exact_nochain_s{0,1,2}.npy)" --arm "$(a 'lookup exact' $R/exact_lut_s{0,1,2}.npy)" --arm "$(a 'Word2Vec same pairs' $R/exact_w2v_s{0,1,2}.npy)" \
 --arm "$(a 'own rule exact' $R/exact_own_s0.npy)" --arm "$(a 'spin exact, no v3' $R/exact_nov3_s0.npy)" \
 --contrast 'spin THRML|no chain tuned THRML' --contrast 'spin exact|lookup exact' --contrast 'spin THRML|spin exact' --contrast 'spin THRML|Word2Vec same pairs' --contrast 'spin THRML|v4' --contrast 'spin THRML|v4, centred' --contrast 'spin THRML|Google News, centred'
