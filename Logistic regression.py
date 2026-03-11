import numpy as np
def sigmoid(point):
    arr = np.array(point)
    return 1 / (1 + np.exp(-arr))
