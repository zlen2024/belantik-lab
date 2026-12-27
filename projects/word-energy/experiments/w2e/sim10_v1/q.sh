# q.sh LOG 'json' ... : one worker
export PYTHONUTF8=1 OMP_NUM_THREADS=4; L=$1; shift; ../../../.venv/Scripts/python.exe run.py "$@" > runs/$L.log 2>&1
