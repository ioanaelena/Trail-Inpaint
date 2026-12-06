"""Classical baselines, operating on the normalised masked observation."""
import numpy as np
from skimage.restoration import inpaint_biharmonic


def sky_fill(y, m):
    """'Mask only': masked pixels get the local sky (0 after normalisation). Invents nothing, recovers nothing."""
    return y * (1 - m)


def biharmonic(y, m):
    return np.stack([inpaint_biharmonic(yi, mi.astype(bool)) for yi, mi in zip(y, m)]).astype(np.float32)
