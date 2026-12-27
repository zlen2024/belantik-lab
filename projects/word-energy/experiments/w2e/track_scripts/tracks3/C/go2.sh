cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; F="$(cygpath -w $PWD/.tmp/tracks3/C/tr2.py)"; r(){ bash .tmp/tracks3/slot.sh "$F" "$@" 2>&1 | tail -12; }
r 0 1e6 x-hard:1.25:1:128:w0.5 x-hard:0:1:128:w0.5 x-w2v:1.25:1:50:w0.5 c-hard:1.25:1:128:w0.5 c-hard:1.25:1:512:r
export TAU=.1 TOP=1000
r 0 1e6 hard:1.25:1:128:w0.5 hard:0:1:128:w0.5 w2v:1.25:1:50:w0.5 soft:1.25:1:128:w0.5 x-hard:1.25:1:128:w0.5
bash .tmp/tracks3/slot.sh "$(cygpath -w $PWD/.tmp/tracks3/C/fix_warm.py)" 4 2>&1 | tail -20
