import numpy as np


def distances_option_calculator(X, y, distance_type):
    """
    Computes the distance between two equal-length vectors using the specified metric.

    Args:
        X (list or array-like): The first vector (e.g., a data point's feature values).
        y (list or array-like): The second vector (must be the same length as X).
        distance_type (str): The distance metric to use. Supported values:
            - "euclidean" : Straight-line distance in n-dimensional space.
                            Formula: sqrt( Σ (X[i] - y[i])² )
                            Best for continuous features on similar scales.
            - "manhattan" : Sum of absolute differences (L1 norm / "taxicab" distance).
                            Formula: Σ |X[i] - y[i]|
                            More robust to outliers than Euclidean.
            - "hamming"   : Count of positions where the two vectors differ.
                            Formula: Σ (X[i] != y[i])
                            Designed for categorical or binary features.

    Returns:
        float: The computed distance between X and y.

    Limitations:
        - If an unsupported distance_type is passed, the function returns None
          silently (no error is raised).
        - Both vectors must have the same length; no length validation is performed.
        - Pure Python loops are used — no NumPy vectorisation — so performance
          degrades on large/high-dimensional datasets.
    """
    if distance_type == "euclidean":
        # Sum squared differences, then take the square root
        return (sum([(X[i] - y[i])**2 for i in range(len(X))]))**0.5

    elif distance_type == "manhattan":
        # Sum of absolute element-wise differences
        return sum([abs(X[i] - y[i]) for i in range(len(X))])

    elif distance_type == "hamming":
        # Count mismatches — (X[i] != y[i]) evaluates to 1 (True) or 0 (False)
        return sum([X[i] != y[i] for i in range(len(X))])


class KNN:
    """
    A from-scratch implementation of the K-Nearest Neighbours (KNN) classifier.

    KNN is a lazy, non-parametric, instance-based learning algorithm:
      - "Lazy"           : No model is trained; the entire training set is memorised
                           and all computation is deferred to prediction time.
      - "Non-parametric" : Makes no assumptions about the underlying data distribution.
      - "Instance-based" : Generalises locally by comparing a new point directly
                           against stored training examples.

    Classification rule:
        For each new point, find its k closest neighbours in the training set and
        assign the class that appears most frequently among them (majority vote).

    Attributes:
        k (int)             : Number of nearest neighbours to consider.
        distance_type (str) : Distance metric used for neighbour search
                              ("euclidean", "manhattan", or "hamming").
        points (array-like) : Training feature matrix, stored after fit().
        labels (array-like) : Corresponding training labels, stored after fit().

    Typical usage:
        knn = KNN(k=3, distance_type="euclidean")
        knn.fit(X_train, y_train)
        predictions = knn.predict(X_test)
    """

    def __init__(self, k, distance_type="euclidean"):
        """
        Initialises the KNN classifier with hyperparameters.

        Args:
            k (int)             : Number of nearest neighbours for majority voting.
                                  - Small k → sensitive to noise, low bias, high variance.
                                  - Large k → smoother boundaries, high bias, low variance.
            distance_type (str) : Distance metric to use (default: "euclidean").
                                  Must be one of: "euclidean", "manhattan", "hamming".
        """
        self.points = None         # Will hold training features after fit()
        self.labels = None         # Will hold training labels after fit()
        self.k = k                 # Number of neighbours to vote from
        self.distance_type = distance_type  # Metric used in neighbour search

    def distance(self, point_a, point_b):
        """
        Thin wrapper that delegates distance computation to distances_option_calculator,
        using the metric configured at initialisation.

        Args:
            point_a (list or array-like): First feature vector.
            point_b (list or array-like): Second feature vector.

        Returns:
            float: Distance between the two points under self.distance_type.
        """
        return distances_option_calculator(point_a, point_b, self.distance_type)

    def fit(self, X_train, y_train):
        """
        "Trains" the model by memorising the training data.
        Because KNN is a lazy learner, no actual computation happens here —
        the dataset is simply stored for use during prediction.

        Args:
            X_train (array-like of shape [n_samples, n_features]):
                Training feature matrix. Each row is a labelled data point.
            y_train (array-like of shape [n_samples]):
                Class labels corresponding to each row in X_train.

        Note:
            No copy is made — self.points and self.labels reference the
            original arrays, so mutating them externally will affect the model.
        """
        self.points = X_train
        self.labels = y_train

    def predict(self, X_test):
        """
        Predicts the class label for each point in the test set.

        For every test point the method:
            1. Computes its distance to every training point.
            2. Sorts those distances and selects the k smallest (nearest neighbours).
            3. Collects the labels of those k neighbours.
            4. Returns the most frequently occurring label (majority vote).
               Ties are broken arbitrarily by whichever label max() encounters first.

        Args:
            X_test (array-like of shape [m_samples, n_features]):
                Test feature matrix. Each row is a point to classify.

        Returns:
            list: Predicted class labels, one per row in X_test.

        Complexity:
            Time  : O(m × n × d) where m = test size, n = training size, d = features.
            Space : O(n) per test point for the distances list.

        Limitations:
            - predict() iterates over test points one at a time with a Python loop,
              which is slow for large datasets. Vectorised NumPy operations would
              be significantly faster.
            - If k > number of training points, argsort still works but all training
              labels are included, which may not be the intended behaviour.
            - Tie-breaking in majority voting is not deterministic.
        """
        predictions = []

        for new_point in X_test:
            # Step 1 — Compute distance from this test point to every training point
            distances = [self.distance(new_point, p) for p in self.points]

            # Step 2 — Get indices of the k smallest distances (nearest neighbours)
            # np.argsort returns indices that would sort the array in ascending order
            k_nearest_indices = np.argsort(distances)[:self.k]

            # Step 3 — Retrieve the labels of those k neighbours
            k_nearest_labels = [self.labels[i] for i in k_nearest_indices]

            # Step 4 — Majority vote: pick the label that appears most often
            # max() over a set of labels, using occurrence count as the sorting key
            predictions.append(max(set(k_nearest_labels), key=k_nearest_labels.count))

        return predictions


# ── Example instantiation ──────────────────────────────────────────────────────
# knn_euclidean = KNN(k=3)                          # default: Euclidean distance
# knn_manhattan = KNN(k=3, distance_type="manhattan")  # L1 / taxicab distance
# knn_hamming   = KNN(k=3, distance_type="hamming")    # for categorical/binary data