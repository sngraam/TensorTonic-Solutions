import numpy as np

_ONE_F32 = np.float32(1.0)
_CHUNK = 65536 

def sigmoid(x, out=None):
    x = np.asarray(x)
    if out is None:
        out = np.empty(x.shape, dtype=np.float32)

    if x.flags.c_contiguous and out.flags.c_contiguous:
        xf = x.ravel()
        of = out.ravel()
        n = xf.size
        for i in range(0, n, _CHUNK):
            j = i + _CHUNK
            oc = of[i:j]
            np.negative(xf[i:j], out=oc)
            np.exp(oc, out=oc)
            np.add(oc, _ONE_F32, out=oc)
            np.divide(_ONE_F32, oc, out=oc)
        return out


    np.negative(x, out=out)
    np.exp(out, out=out)
    np.add(out, _ONE_F32, out=out)
    np.divide(_ONE_F32, out, out=out)
    return out