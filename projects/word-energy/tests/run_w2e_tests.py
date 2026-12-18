"""Minimal runner (the project venv has no pytest): python tests/run_w2e_tests.py [module ...]"""
import importlib, inspect, sys, time, traceback
sys.path.insert(0, ".")
mods = sys.argv[1:] or ["tests.test_w2e_core", "tests.test_w2e_pipeline", "tests.test_w2e_ab2", "tests.test_w2e_r0"]
failed = 0
for name in mods:
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError:
        continue
    for fn, f in inspect.getmembers(mod, inspect.isfunction):
        if fn.startswith("test_"):
            t = time.time()
            try:
                f(); print(f"PASS {name}.{fn} ({time.time()-t:.1f}s)")
            except Exception:
                failed += 1; print(f"FAIL {name}.{fn}"); traceback.print_exc()
print("FAILED" if failed else "ALL PASSED", failed)
sys.exit(1 if failed else 0)
