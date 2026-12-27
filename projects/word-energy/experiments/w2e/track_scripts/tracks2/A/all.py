import sys, runpy, traceback
P = "C:/Users/MuhamadDanielHakimiB/Desktop/master/projects/word-energy/.tmp/tracks2/A/"; jobs = sys.argv[1:]
for a in jobs:
    s, *r = a.split(); sys.argv = [P+s]+r
    try: runpy.run_path(P+s, run_name="__main__")
    except Exception: traceback.print_exc()
