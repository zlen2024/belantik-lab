cd /c/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy; F="$(cygpath -w $PWD/.tmp/tracks3/C/tr.py)"; r(){ bash .tmp/tracks3/slot.sh "$F" "$@" 2>&1 | tail -12; }
r 0 1e6 w2v:1.25:1:50:w0.5 hard:1.25:1:128:w0.5 soft:1.25:1:128:w0.5 ov:1.25:1:128:w0.5 tilt:1.25:1:128:w0.5
r 0 1e6 hard:0:1:128:w0.5 soft:0:1:128:w0.5 hard:1.25:0:128:w0.5 hard:1.25:1:32:w0.5 hard:1.25:1:512:w0.5
r 0 4.8e6 w2v:1.25:1:100:r hard:1.25:1:512:r
