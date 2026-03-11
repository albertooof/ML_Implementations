def euclidian_distance(point_a, point_b):
    """
    Computes the Euclidean (straight-line) distance between two n-dimensional points.

    Uses the standard formula: sqrt( sum( (a_i - b_i)^2 ) ) for all dimensions i.

    Args:
        point_a (list[float]): Coordinates of the first point.
        point_b (list[float]): Coordinates of the second point.
                               Must be the same length as point_a.

    Returns:
        float: The Euclidean distance between the two points.

    Note:
        - No dimension-length validation is performed; mismatched lengths will
          silently produce a wrong result or raise an IndexError.
        - The square root is computed via **0.5 rather than math.sqrt().
    """
    return (sum([(point_a[i] - point_b[i])**2 for i in range(len(point_a))]))**0.5


class KMeans:
    """
    A from-scratch implementation of the K-Means clustering algorithm.

    K-Means partitions a dataset into `k` clusters by iteratively:
      1. Assigning each point to its nearest centroid.
      2. Recomputing each centroid as the mean of its assigned points.
    This repeats until the centroids barely move (convergence).

    Attributes:
        k (int): The number of clusters to form.
        centroids (list[list[float]]): The final centroid coordinates after fitting,
                                       one per cluster. Set by fit(), used by predict().
    """

    def __init__(self, k):
        """
        Args:
            k (int): Number of clusters. Must be <= len(X_train) - 2 when calling fit(),
                     since initial centroids are picked at indices 2, 4, 6, ..., 2k.
        """
        self.k = k

    def find_cluster_centroid(self, cluster_points):
        """
        Computes the geometric centroid (mean point) of a set of points.

        For each dimension, averages all the points' values in that dimension.
        This is the standard centroid formula: centroid[d] = mean(p[d] for p in cluster).

        Args:
            cluster_points (list[list[float]]): A non-empty list of points belonging
                                                to the same cluster. All points must
                                                share the same number of dimensions.

        Returns:
            list[float]: A single point representing the centroid of the cluster,
                         with the same dimensionality as the input points.

        Note:
            Passing an empty list will raise a ZeroDivisionError.
            This is guarded against in fit() before calling this method.
        """
        n_dims = len(cluster_points[0])  # Infer dimensionality from the first point
        centroid = []
        for dim in range(n_dims):
            # Average all points along the current dimension
            centroid.append(sum(p[dim] for p in cluster_points) / len(cluster_points))
        return centroid

    def fit(self, X_train):
        """
        Runs the K-Means algorithm on the training data and stores the final centroids.

        The algorithm follows four repeating steps:
            1. Initialize centroids (once, before the loop).
            2. Assign every point to its nearest centroid → form k clusters.
            3. Recompute each centroid as the mean of its cluster.
            4. Check convergence: if total centroid movement < 0.01, stop.

        After convergence, `self.centroids` holds the cluster centers which can
        then be used by predict().

        Args:
            X_train (list[list[float]]): The dataset to cluster. Each element is a
                                         point (list of floats). Must contain at least
                                         2 + 2*(k-1) = 2k points, since initial
                                         centroids are drawn from indices 2, 4, ..., 2k.

        Raises:
            IndexError: If X_train has fewer than 2k elements.

        Convergence behavior:
            - Convergence is declared when the SUM of all centroid displacements
              (each measured in Euclidean distance) drops below 0.01.
            - Importantly, when convergence is reached the centroids are NOT updated
              to new_centroids — the loop breaks before the assignment, so the model
              retains the previous iteration's centroids, not the final recomputed ones.
              This is a subtle off-by-one that may slightly affect cluster quality.

        Limitations:
            - Initial centroid selection is deterministic (fixed indices 2, 4, 6, ...),
              making results sensitive to data ordering and potentially producing poor
              clusters if early points are not representative.
            - Empty clusters are handled conservatively: the old centroid is reused,
              preventing crashes but possibly leaving a cluster permanently empty.
            - No maximum iteration cap exists; pathological data could loop indefinitely
              (though in practice K-Means always converges).
        """

        # Step 1 — Initialization: pick every other point starting from index 2
        # e.g. for k=3: centroids = [X_train[2], X_train[4], X_train[6]]
        self.centroids = [X_train[2 + 2 * i] for i in range(self.k)]

        while True:
            # Step 2 — Assignment: create k empty buckets, then assign each point
            # to the bucket whose centroid is closest (by Euclidean distance).
            clusters = [[] for _ in range(self.k)]
            for point in X_train:
                distances = [euclidian_distance(point, c) for c in self.centroids]
                nearest = distances.index(min(distances))   # Index of the closest centroid
                clusters[nearest].append(point)

            # Step 3 — Update: recompute each centroid as the mean of its cluster.
            # If a cluster is empty (no points assigned), retain the previous centroid
            # to avoid a ZeroDivisionError and keep the cluster "alive".
            new_centroids = []
            for i in range(self.k):
                if clusters[i]:
                    new_centroids.append(self.find_cluster_centroid(clusters[i]))
                else:
                    new_centroids.append(self.centroids[i])  # fallback: keep old centroid

            # Step 4 — Convergence check: sum the displacement of every centroid.
            # If the total movement across all centroids is negligible (< 0.01),
            # the algorithm has stabilized and we stop — retaining the PRE-update
            # centroids (self.centroids), not new_centroids.
            total_distance = sum(
                euclidian_distance(new_centroids[i], self.centroids[i])
                for i in range(self.k)
            )

            if total_distance < 0.01:
                break   # Converged — exit WITHOUT applying new_centroids

            self.centroids = new_centroids  # Not converged yet — commit the update

    def predict(self, X_test):
        """
        Assigns each test point to the nearest cluster learned during fit().

        For each point, computes its Euclidean distance to every centroid and
        returns the index (0-based) of the closest one as the cluster label.

        Args:
            X_test (list[list[float]]): Points to classify. Each point may have
                                        MORE dimensions than the centroids — only
                                        the first len(centroid) dimensions are used
                                        for distance calculation (via point[:len(c)]).
                                        Points with FEWER dimensions than a centroid
                                        will raise an IndexError inside euclidian_distance.

        Returns:
            list[int]: A list of cluster indices, one per test point, each in
                       the range [0, k-1].

        Note:
            - The slicing `point[:len(c)]` means extra dimensions in X_test are silently
              ignored. This is useful if test points carry label columns or extra features,
              but can also hide dimensionality bugs.
            - fit() must be called before predict(); otherwise self.centroids is
              undefined and an AttributeError will be raised.
        """
        predictions = []
        for point in X_test:
            # Only use the first len(c) dimensions of the test point to match centroid shape
            distances = [euclidian_distance(point[:len(c)], c) for c in self.centroids]
            nearest = distances.index(min(distances))
            predictions.append(nearest)
        return predictions