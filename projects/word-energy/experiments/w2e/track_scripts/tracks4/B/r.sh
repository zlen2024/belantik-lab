D=$(cygpath -m "$(dirname "$(realpath "$0")")"); s=$1; shift; bash "$D/../slot.sh" "$D/$s.py" "$@" 2>&1 | tail -5
