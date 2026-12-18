import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from word_energy.w2e import big, train as T, experiment as X
t=time.time(); arr, st = big.build_arrays(int(sys.argv[1])); print("build", time.time()-t, st, "rss", X.peak_rss_gib())
for arm in ("sgns_u6","B"):
    t=time.time(); p,h,s = T.train(arm, arr, 17, 1, 0.01); print(arm, "train s", s, "steps", len(arr["train_pairs"])//512, "rss", X.peak_rss_gib())
