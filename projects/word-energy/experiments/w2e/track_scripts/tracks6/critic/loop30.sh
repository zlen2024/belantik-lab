cd "$(dirname "$0")"; run(){ for k in 1 2 3 4 5 6 7 8; do bash go.sh big30.py "$1" "$2"; [ -f "$1.npy" ] && return; done; }
run spin30_s12_lr8 '{"s":1.2,"lr":0.8}'
run lut30_s12_lr8 '{"update":"lut_exact","s":1.2,"lr":0.8}'
run w2v30_s12_lr5 '{"update":"w2v","s":1.2,"lr":0.5}'
