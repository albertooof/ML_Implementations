def linear_equation(coef, x):
    """
    Evaluates a linear equation (hyperplane) of the form:

        y = b + w₁x₁ + w₂x₂ + ... + wₙxₙ

    This is the fundamental dot-product operation at the heart of many ML models
    (linear regression, logistic regression, SVMs, the linear layer of a neural
    network, etc.).

    Args:
        coef (list or array-like of length n+1):
            Model coefficients laid out as:
              coef[0]        → bias / intercept (b), the output when all features are 0.
              coef[1..n]     → feature weights  (w₁ … wₙ), one per input feature.
            The bias is stored at index 0, so coef must always be exactly one
            element longer than x.

        x (list or array-like of length n):
            Feature values for a single data point (x₁, x₂, …, xₙ).

    Returns:
        float (or int): The scalar result of the linear combination:
                        coef[0] + coef[1]*x[0] + coef[2]*x[1] + ... + coef[n]*x[n-1]

    Example:
        # y = 3 + 2x₁ + 5x₂   evaluated at (x₁=1, x₂=4)
        # → 3 + 2*1 + 5*4 = 25
        linear_equation([3, 2, 5], [1, 4])   # returns 25

    Walkthrough of the algorithm:
        1. Initialise `res` with coef[0] (the bias term).
        2. Loop over every feature index i in range(len(x)):
             - Fetch the matching weight at coef[i+1]  (the +1 skips the bias).
             - Multiply it by the feature value x[i].
             - Accumulate the product into `res`.
        3. Return `res` — the fully evaluated linear combination.

    Limitations / Gotchas:
        - No length validation: if len(coef) != len(x) + 1, the loop will raise
          an IndexError (coef too short) or silently ignore extra coefficients
          (coef too long).
        - Uses a plain Python loop instead of NumPy's vectorised dot product
          (np.dot(coef[1:], x) + coef[0]), so performance degrades on large
          feature vectors.
        - Only handles a single data point at a time; there is no batch/matrix
          support for predicting multiple rows at once.
    """

    res = coef[0]              # Initialise accumulator with the bias term (intercept)

    for i in range(len(x)):
        res += coef[i+1]*x[i]  # Add each weighted feature — coef[i+1] skips the bias

    return res                 # Final scalar output of the linear combination