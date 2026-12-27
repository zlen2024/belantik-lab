from common import *
cf = dict(CF, arm="hostavg", lr=.4); p, i = d.train(T(cf), cf); np.save(O/"F96.npy", p.astype(np.float32)); print(i["seconds"], "max", abs(p).max(), "sd", p.std())
