import numpy as np
def polynomial_kernel(x, y, d, c):
    x_arr = np.array(x)
    y_arr = np.array(y)
    return (np.dot(x_arr.T, y_arr) + c)**d
