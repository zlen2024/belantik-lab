"""FROZEN before any landscape output: words, two sentences each, anchor words per sense. Only vocabulary membership was checked."""
import json,time; from pathlib import Path; import numpy as np; P=Path(__file__).resolve().parents[3]
W={
"bank":[("the bank raised interest on the loan and the money in the account","money loan credit financial account cash"),("they sat on the bank of the river watching the water flow","river shore lake stream valley water")],
"spring":[("in spring the flowers grow after the cold winter months","summer winter autumn april march season"),("water from the hot spring flows into a mineral pool","water river lake stream pool creek")],
"bass":[("he played bass guitar and drums in the rock band","guitar drums piano vocals band music"),("he caught a large bass while fishing in the lake","fish fishing lake salmon trout river")],
"plant":[("the plant has green leaves and white flowers in the garden","flowers leaves tree species seeds garden"),("the power plant produces steel and employs factory workers","factory power steel industrial production coal")],
"light":[("the light from the sun was bright and the lamp was dark","sun bright dark lamp colour shine"),("the ship carried light guns and thin armour to reduce weight","heavy weight guns armour thin small")],
"match":[("the team won the match after scoring a late goal in the final","game team goal final tournament cup"),("he lit a match and the fire burned the wood","fire burn wood smoke flame burning")],
"bar":[("he drank beer at the bar with friends in the hotel","beer restaurant hotel drink club wine"),("the iron bar was made of steel and metal","iron steel metal gold wooden bronze")],
"star":[("the star is a giant in the galaxy far from earth and the sun","sun galaxy planet earth stars moon"),("the film star won an award for her role as an actress","actor actress film celebrity hollywood role")],
"court":[("the judge in the court heard the trial and the law case","judge law trial legal supreme jury"),("the king and queen lived at the royal court with the prince","king queen royal prince palace emperor")],
"note":[("he sang a high note in the song with the piano melody","song melody piano music vocal chord"),("she wrote a note and left the letter on the paper","letter wrote paper message written book")],
"charge":[("police arrested him on a charge of murder and he went to prison","murder criminal arrested prison guilty police"),("the infantry led a charge against the enemy cavalry in battle","attack cavalry infantry battle enemy assault")],
"rock":[("the rock band released a new album of songs","band album song music pop punk"),("the rock was formed by volcanic lava and stone","stone volcanic lava sand granite geological")]}
v=np.load(P/"experiments/w2e/sgns_vocab5k_v1/runs/data/vocab.npz")["words"][:5000].tolist(); ix={x:i for i,x in enumerate(v)}; out={}
for w,q in W.items():
    if w not in ix: print("NOT IN VOCAB",w); continue
    out[w]=[dict(sentence=s,ctx=[x for x in s.split() if ix.get(x,0)>=100 and x!=w],anchors=[x for x in a.split() if x in ix]) for s,a in q]; print(w,[(x["ctx"],x["anchors"]) for x in out[w]])
(Path(__file__).parent/"prereg.json").write_text(json.dumps(dict(frozen=time.ctime(),words=out),indent=1))
