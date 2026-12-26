#!/bin/bash
# SECOND LOOK at the nine sets (PROTOCOL.md, part 2). One run only; its own lock.
a() { n="$1"; shift; o=$(printf ',%s' "$@"); printf '%s=%s' "$n" "${o:1}"; }; R=runs; O=../sim9_v1/runs
PYTHONUTF8=1 ../../../.venv/Scripts/python.exe judge9.py --out result.json --teacher $O/teacher_default.npz --pca 96:1 --pca 96:1.5 \
 --arm "$(a 'soft spin THRML' $O/soft_K1.25_J1.0_D96_p28M_s{1,2,3}.npy)" --arm "$(a 'v1 spin THRML' $O/final_K1.25_J1.0_D96_p28M_s{0,1,2}.npy)" \
 --arm "$(a 'soft spin exact' $R/spin_s{1,2,3}.npy)" --arm "$(a 'soft lookup exact' $R/lut_s{1,2,3}.npy)" --arm "$(a 'soft no chain exact' $R/ncb_s{1,2,3}.npy)" --arm "$(a 'soft Word2Vec same pairs' $R/w2v_s{1,2,3}.npy)" \
 --contrast 'soft spin THRML|v1 spin THRML' --contrast 'soft spin THRML|soft spin exact' --contrast 'soft spin exact|soft lookup exact' --contrast 'soft spin exact|soft no chain exact' --contrast 'soft spin THRML|soft Word2Vec same pairs' --contrast 'soft spin THRML|v4' --contrast 'soft spin THRML|v4, centred' --contrast 'soft spin THRML|Google News, centred'
