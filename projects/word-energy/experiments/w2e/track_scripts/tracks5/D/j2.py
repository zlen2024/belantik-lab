import json
# 10 one-factor changes per arm around lr centre; each arm gets 14 screening configs in total
def g(base,extra): return [{**base,**e} for e in [{"b":1},{"b":3},{"s":1.2},{"s":1.5,"b":1},{"tau":1},{"tau":4},{"half":.3},{"half":.7}]+extra]
m=g({"lr":.8},[{"K":1.},{"K":1.5}])
k=g({"K":0,"lr":1.6},[{"yhi":.5},{"yhi":.35}])
w=g({"arm":"w2v","lr":.2},[{"off":0.},{"off":-3.}])
json.dump(sum(map(list,zip(m,k,w)),[]),open("j2.json","w"))
