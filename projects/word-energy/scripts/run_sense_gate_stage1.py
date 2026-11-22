"""Run all 15 Stage 1 arm x seed trainings sequentially, then the summary.

Usage: run_sense_gate_stage1.py [v2 N_POLY CHECK_RUN_ID] (default v1)."""
from pathlib import Path
import subprocess, sys
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from word_energy.sense_gate_training import ARMS, SEEDS

extra = sys.argv[1:3]; summary_args = [] if not extra else ['v2', sys.argv[3]]
failed = []
for seed in SEEDS:
    for arm in ARMS:
        code = subprocess.call([sys.executable, str(ROOT/'scripts/train_sense_gate.py'), arm, str(seed), *extra], cwd=ROOT)
        if code:
            failed.append((arm, seed, code))
print('FAILED', failed, flush=True)
sys.exit(subprocess.call([sys.executable, str(ROOT/'scripts/summarize_sense_gate_stage1.py'), *summary_args], cwd=ROOT) or bool(failed))
