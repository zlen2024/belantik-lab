import json,sys
d=json.load(open("../../../experiments/w2e/context_rows_v1/result_test.json"))
def w(x,p=""):
    for k,v in x.items():
        if isinstance(v,dict):
            if "mean" in v: print(p+k,v.get("true"),v["mean"],v.get("ci"))
            else: w(v,p+k+"/")
        elif isinstance(v,(int,float)): print(p+k,v)
w(d)
