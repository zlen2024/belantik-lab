s=open("surr.py").read()
s=s.replace('    if name == "exact": return','    if name == "w2v": return jnp.concatenate(chain.B.w2v_grad(chain.B.OFFSET)(None, h, g, l), 1)\n    if name == "exact": return')
s=s.replace("def gain(e):\n    f = lambda a, b: np.asarray(scf(e[0][a], e[1][b]))","def gain(e, dot=False):\n    f = lambda a, b: (e[0][a]*e[1][b]).sum(1) if dot else np.asarray(scf(e[0][a], e[1][b]))").replace("G = [gain(e) for e in v]","G = [gain(e, nm == 'w2v') for e in v]")
open("surr.py","w").write(s)
