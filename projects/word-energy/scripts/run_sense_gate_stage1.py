"""Run all 15 Stage 1 arm x seed trainings sequentially, then the summary."""
from pathlib import Path
import subprocess, sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.sense_gate_training import ARMS, SEEDS

failed = []
for seed in SEEDS:
    for arm in ARMS:
        code = subprocess.call([sys.executable, str(ROOT/'scripts/train_sense_gate.py'), arm, str(seed)], cwd=ROOT)
        if code:
            failed.append((arm, seed, code))
print('FAILED', failed, flush=True)
sys.exit(subprocess.call([sys.executable, str(ROOT/'scripts/summarize_sense_gate_stage1.py')], cwd=ROOT) or bool(failed))
