#!/bin/bash
cd "$(dirname "$0")"; export PYTHONUTF8=1 OMP_NUM_THREADS=4; PY=../../../.venv/Scripts/python.exe
go() { for i in 1 2 3 4; do $PY arms.py run "$1" && return; done; }
for n in old_s3 spin_s1 spin_s2 spin_s3 lut_s1 lut_s2 lut_s3 w2v_s1 w2v_s2 w2v_s3 nca_s0 ncb_s0; do go $n; done
B=$($PY arms.py pick | sed 's/.*-> //' | tr -d '\r'); for s in 1 2 3; do go ${B}_s$s; done; $PY arms.py gate
