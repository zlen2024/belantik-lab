"""Ekstrak narasi daripada say() dalam b*.py, dan tukar teks paparan kepada teks sebutan."""
import ast
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SAT = "kosong satu dua tiga empat lima enam tujuh lapan sembilan".split()


def scenes():
    """{NamaBabak: [ayat...]} ikut susunan sumber."""
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "b[0-9]*.py"))):
        for c in ast.parse(open(f, encoding="utf-8").read()).body:
            if isinstance(c, ast.ClassDef) and c.name.startswith("S"):
                calls = [n for n in ast.walk(c) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "say"]
                out[c.name] = [n.args[0].value for n in sorted(calls, key=lambda n: (n.lineno, n.col_offset))]
    return dict(sorted(out.items()))


def num(n):
    n = int(n)
    if n < 10: return SAT[n]
    if n == 10: return "sepuluh"
    if n == 11: return "sebelas"
    if n < 20: return SAT[n - 10] + " belas"
    if n < 100: return SAT[n // 10] + " puluh" + (" " + SAT[n % 10] if n % 10 else "")
    if n < 1000: return ("seratus" if n // 100 == 1 else SAT[n // 100] + " ratus") + (" " + num(n % 100) if n % 100 else "")
    if n < 10 ** 6: return ("seribu" if n // 1000 == 1 else num(n // 1000) + " ribu") + (" " + num(n % 1000) if n % 1000 else "")
    return num(n // 10 ** 6) + " juta" + (" " + num(n % 10 ** 6) if n % 10 ** 6 else "")


# istilah -> sebutan. Susunan penting: yang lebih khusus dahulu.
WORDS = [("tanh", "tan h"), ("cosh", "kosh"), ("SVD", "S V D"), ("WordSim-R", "WordSim R"), ("MC ", "M C "), ("G4-0", "G empat kosong"), ("G4-1", "G empat satu"), ("E1-R", "E satu R"), ("E1-D", "E satu D"), ("E1-L", "E satu L"),
         ("Word2Energy", "Word to Energy"), ("Word2Vec", "Word to Vec"), ("IB2", "I B dua"), ("B2-d6", "B dua d enam"), ("B2", "B dua"),
         ("THRML", "thermal"), ("TORX", "torks"), ("Z1", "Z satu"), ("E1", "E satu"), ("S1b", "S satu b"), ("Text8", "Text eight"),
         ("W2E-", "W to E "), ("v1", "versi satu"), ("v2", "versi dua"), ("v3", "versi tiga"), ("v4", "versi empat"), ("RoBERTa2Static", "Roberta to Static"), ("V1", "versi satu"), ("KL", "K L"), ("Hit@10", "hit at sepuluh"), ("MRR@10", "M R R at sepuluh"), ("MRR", "M R R"), ("AUC", "A U C"), ("CPU", "C P U"), ("GPU", "G P U"), ("EBM", "E B M"), ("SGNS", "S G N S"), ("WT103", "WikiText seratus tiga"),
         ("PCA", "P C A"), ("MTurk", "M Turk"), ("p-bit", "pi bit"), ("top-10", "top sepuluh")]


def speak(s):
    for a, b in WORDS: s = s.replace(a, b)
    s = re.sub(r"\b([A-Z])(\d+)\b", lambda m: m[1] + " " + num(m[2]), s)           # P10, D23, A0
    s = re.sub(r"(\d+)\.(\d+)", lambda m: num(m[1]) + " perpuluhan " + " ".join(SAT[int(c)] for c in m[2]), s)
    s = re.sub(r"\d{1,3}(?:,\d{3})+", lambda m: num(m[0].replace(",", "")), s)
    s = re.sub(r"\d+", lambda m: num(m[0]), s)
    return s.replace("%", " peratus")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tot = 0
    for k, v in scenes().items():
        n = sum(len(speak(x).split()) for x in v); tot += n
        if len(sys.argv) > 1 and sys.argv[1] == "-v":
            print("\n##", k); [print("-", speak(x)) for x in v]
        else: print(k, len(v), "beat", n, "perkataan")
    print("JUMLAH", tot, "perkataan;", round(tot / 135, 1), "minit @135 wpm")
