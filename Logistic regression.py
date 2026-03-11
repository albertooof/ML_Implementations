import numpy as np

def sigmoid(point):
    """
    Applies the sigmoid (logistic) function element-wise to the input.

    The sigmoid function is defined as:

        σ(x) = 1 / (1 + e^(−x))

    It maps any real number to the open interval (0, 1), making it useful
    for interpreting outputs as probabilities or for introducing non-linearity
    in neural networks.

    Key properties:
        - σ(0)   = 0.5         (symmetric centre point)
        - σ(x)  → 1  as x → +∞  (saturates at 1 for large positive inputs)
        - σ(x)  → 0  as x → −∞  (saturates at 0 for large negative inputs)
        - Smooth and differentiable everywhere — its derivative is:
              σ'(x) = σ(x) · (1 − σ(x))
          which is why it is popular in backpropagation.
        - Output is never exactly 0 or 1 (open interval), which avoids
          log(0) errors in cross-entropy loss calculations.

    Args:
        point (scalar, list, nested list, or array-like):
            A single value or any array-like structure of numeric values.
            np.array() converts it to a NumPy array first, so all standard
            shapes are supported:
              - Scalar      : sigmoid(2.0)         → single float
              - 1-D vector  : sigmoid([1, 2, 3])   → 1-D array of probabilities
              - 2-D matrix  : sigmoid([[1, 2],
                                       [3, 4]])    → 2-D array, applied element-wise
                                                     (e.g., activations for a whole layer)

    Returns:
        np.ndarray (or scalar): The sigmoid-transformed value(s), each in (0, 1).
                                Shape and type match the array created from `point`.

    Example:
        sigmoid(0)           # → 0.5
        sigmoid(2)           # → ≈ 0.880
        sigmoid(-2)          # → ≈ 0.119
        sigmoid([0, 2, -2])  # → array([0.5, 0.880, 0.119])

    Common use-cases in ML:
        - Binary classification output layer: converts a raw logit score into
          a probability (e.g., P(y=1 | x)).
        - Hidden-layer activation in older neural network architectures
          (largely replaced by ReLU in deep networks to avoid vanishing gradients).
        - Logistic regression: the model's prediction is sigmoid(w·x + b).

    Numerical note:
        NumPy handles very large or very small exponents gracefully, returning
        values clamped near 0 or 1 without overflow errors in most practical cases.
        However, for extreme values (|x| >> 709), np.exp() may still produce
        a RuntimeWarning for overflow, though the final result will still be
        numerically valid (0.0 or 1.0).
    """

    arr = np.array(point)          # Convert input to a NumPy array for vectorised ops
                                   # Works for scalars, lists, nested lists, and arrays

    return 1 / (1 + np.exp(-arr))  # Apply σ(x) = 1 / (1 + e^−x) element-wise
                                   # np.exp(-arr) broadcasts over the entire array,
                                   # so no explicit loop is needed