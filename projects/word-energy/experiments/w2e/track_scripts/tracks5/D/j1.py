import json
m=[{"lr":.4}]+[{"lr":x} for x in (.2,.8,1.6)]
k=[{"K":0,"lr":x} for x in (.4,1.6,3.2,6.4)]
w=[{"arm":"w2v","lr":x} for x in (.05,.1,.2,.4)]
json.dump(sum(map(list,zip(m,k,w)),[]),open("j1.json","w"))
