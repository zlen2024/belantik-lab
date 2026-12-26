export PYTHONUTF8=1 OMP_NUM_THREADS=4; PY=../../../.venv/Scripts/python.exe
( $PY spinreal.py test2 0 1024 256 > runs/S_real0.log 2>&1; $PY spinreal.py test2 2 1024 256 > runs/S_real2.log 2>&1; $PY spinA.py 0 > runs/S_A0.log 2>&1 ) &
( $PY spinreal.py test2 1 1024 256 > runs/S_real1.log 2>&1; $PY spinreal.py test2 0 1024 256 off > runs/S_off.log 2>&1; $PY spinA.py 1 > runs/S_A1.log 2>&1; $PY spinA.py 2 > runs/S_A2.log 2>&1 ) &
wait; grep -h "seed\|Error" runs/S_*.log
