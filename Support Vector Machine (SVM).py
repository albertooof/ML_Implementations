import numpy as np

def polynomial_kernel(x, y, d, c):
    """
    Computes the polynomial kernel between two vectors x and y.

    The polynomial kernel is defined as:

        K(x, y) = (x · y + c)^d

    where x · y is the dot product of the two input vectors.

    The "kernel trick":
        A kernel function K(x, y) implicitly computes the dot product of x and y
        in a higher-dimensional feature space φ(x) · φ(y), WITHOUT ever explicitly
        constructing that high-dimensional representation. This makes it possible to
        fit models (e.g. SVMs) in very high or even infinite-dimensional spaces at
        the cost of only a simple scalar computation.

        For example, with d=2 and c=0 on 2D vectors:
            K([x₁,x₂], [y₁,y₂]) = (x₁y₁ + x₂y₂)²
                                  = x₁²y₁² + x₂²y₂² + 2x₁x₂y₁y₂
        which is equivalent to the dot product in the 3D feature space:
            φ(x) = [x₁², x₂², √2·x₁x₂]
        — computed here in O(n) instead of O(n²).

    Args:
        x (list or array-like of length n):
            First input vector (e.g., a training data point's feature values).

        y (list or array-like of length n):
            Second input vector (e.g., another training point or a test point).
            Must be the same length as x.

        d (int or float):
            Degree of the polynomial. Controls the complexity of the decision
            boundary the kernel can represent:
              - d=1 → linear kernel (equivalent to a standard dot product + c)
              - d=2 → quadratic boundaries (ellipses, parabolas, hyperbolas)
              - d=3 → cubic boundaries, and so on.
            Higher d = more expressive but higher risk of overfitting.

        c (float):
            Free / bias parameter (also called the constant term or coef0).
            Controls the trade-off between higher-order and lower-order terms:
              - c=0 → homogeneous kernel: only degree-d terms contribute,
                       meaning the decision boundary must pass through the origin.
              - c>0 → inhomogeneous kernel: lower-degree interactions are also
                       included, giving the boundary more flexibility.
            Typically c >= 0 (a negative c can make the kernel non-positive-definite).

    Returns:
        float: The scalar kernel value K(x, y) = (x·y + c)^d.
               Represents the similarity between x and y in the implicit
               degree-d polynomial feature space.

    Example:
        # Linear boundary (d=1, c=0) — pure dot product
        polynomial_kernel([1, 2], [3, 4], d=1, c=0)   # → 1*3 + 2*4 = 11.0

        # Quadratic kernel with bias
        polynomial_kernel([1, 2], [3, 4], d=2, c=1)   # → (11 + 1)² = 144.0

        # Cubic kernel, no bias
        polynomial_kernel([1, 0], [1, 0], d=3, c=0)   # → (1 + 0)³ = 1.0

    Common use-cases in ML:
        - Kernel SVM: replaces the explicit feature map in the SVM objective,
          allowing non-linear decision boundaries while solving the same
          quadratic programme as a linear SVM.
        - Kernel PCA: performs PCA in the implicit polynomial feature space.
        - Gaussian processes: used as a covariance function when polynomial
          relationships between inputs are expected.

    Limitations / Gotchas:
        - No length validation: if x and y have different lengths, np.dot will
          raise a ValueError.
        - For large d, the kernel value can grow very large (numerical overflow),
          especially when the dot product >> 1. Normalising inputs to unit length
          beforehand is recommended.
        - A negative c can violate Mercer's condition (positive semi-definiteness),
          potentially making the kernel matrix non-PSD and destabilising SVM solvers.
        - Only supports 1-D vectors. For batch computation (kernel matrix over a
          full dataset), this function would need to be called in a loop or
          replaced with a vectorised outer operation.
    """

    x_arr = np.array(x)   # Convert to NumPy array to enable vectorised dot product
    y_arr = np.array(y)   # Convert to NumPy array to enable vectorised dot product

    return (np.dot(x_arr.T, y_arr) + c)**d  # K(x,y) = (x·y + c)^d
                                             # .T is a no-op for 1-D arrays but makes
                                             # the matrix dot-product notation explicit
                                             # and works correctly if 2-D column
                                             # vectors are passed instead