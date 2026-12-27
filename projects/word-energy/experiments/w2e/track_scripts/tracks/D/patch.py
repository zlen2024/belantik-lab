s=open("opt.py").read()
a=s.index("                k = jax.random.split(k, 3); al"); b=s.index("            d = (P - lab)[:, None] * (on - off);")
s=s[:a]+'''                k = jax.random.split(k, 2); al = jnp.where(lab > 0, o["apos"], o["aneg"])      # relative clamped samples for positives / negatives
                var = (o["von"] * (1 - on * on).clip(0) + o["voff"] * (1 - off * off).clip(0)) / (g * al)[:, None]          # noise of (on - off): one normal, summed variance
                P = P + jnp.sqrt(o["vp"] / g) * jax.random.normal(k[0], P.shape); on = on + jnp.sqrt(var) * jax.random.normal(k[1], on.shape)
'''+s[b:]
s=s.replace('jax.random.key(1 + o["seed"] + 100 * o["nk"])','jax.random.key(1 + o["seed"] + 100 * o["nk"], impl="unsafe_rbg")')
open("opt.py","w").write(s)
