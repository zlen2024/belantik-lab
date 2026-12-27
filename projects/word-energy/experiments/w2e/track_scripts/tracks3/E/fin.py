import sys,os,json; P=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[P,"../sgns_scale_v1"]; import graphs; from w2e_z1_layout import certificate,edge
for M in (16,32,64):
    b=json.load(open(P+f"/../../tracks2/D/board_M{M}.json")); S={k:tuple(v) for k,v in b["sites"].items()}; print("D",3*M,certificate(list(S.values()),{edge(S[u],S[v]) for u,v in b["edges"]}))
