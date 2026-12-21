"""Read-only check: verdicts in report/TIMELINE.md match the recorded result artifacts.

Status: DRAF — hasil akhir (G4) belum siap. HEAD: d03b12b. Dikemas kini: 2026-12-01

Reads only the `verdict` key of existing `.<run>_results.json` files in projects/word-energy/.
No training, no data, no network. Run from projects/word-energy:
    .venv/Scripts/python -I report/scripts/check_timeline_verdicts.py
Exit code 0 if every artifact verdict appears in TIMELINE.md, 1 otherwise.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
ARTIFACTS = ['g1', 'g2', 'g3', 'z1g', 'z1gpt', 'z1gw', 'p38', 'p38b', 'p40', 'p41', 'p42', 'p43', 'p44']


def main():
    timeline = (ROOT / 'report' / 'TIMELINE.md').read_text(encoding='utf-8')
    ok = True
    print('| artifak | verdict | ada dalam TIMELINE |')
    print('|---|---|---|')
    for name in ARTIFACTS:
        path = ROOT / f'.{name}_results.json'
        if not path.exists():
            print(f'| {path.name} | (tiada fail) | — |'); ok = False; continue
        verdict = json.loads(path.read_text(encoding='utf-8')).get('verdict')
        found = verdict is not None and f'`{verdict}`' in timeline
        ok &= found
        print(f'| {path.name} | `{verdict}` | {"ya" if found else "TIDAK"} |')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
