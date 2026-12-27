import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        y=z-max(z)
        w=np.exp(y)
        x=w/np.sum(w)
        return np.round(x, 4)
        pass
