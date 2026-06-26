import numpy as np
import cupy as cp
print("CuPy", cp.__version__, "device:", cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
import cupyx.scipy.special as csp
have = [n for n in ('k0e','k1e','kv','kve','i0e','i1e') if hasattr(csp, n)]
print("special available:", have)
from scipy import special as ssp
z = np.array([0.5, 1.0, 2.0, 5.0, 20.0, 100.0])
zc = cp.asarray(z)
for name in ('k0e','k1e'):
    if hasattr(csp, name):
        g = cp.asnumpy(getattr(csp,name)(zc))
        ref = ssp.kve(0 if name=='k0e' else 1, z)
        print(name, "max rel err vs scipy kve:", float(np.max(np.abs(g-ref)/np.abs(ref))))
