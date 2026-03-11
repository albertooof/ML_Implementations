def euclidian_distance(point_a, point_b):
    return (sum([(point_a[i] - point_b[i])**2 for i in range(len(point_a))]))**0.5


class KMeans:
    def __init__(self, k):
        self.k = k

    def find_cluster_centroid(self, cluster_points):
        n_dims = len(cluster_points[0])
        centroid = []
        for dim in range(n_dims):
            centroid.append(sum(p[dim] for p in cluster_points) / len(cluster_points))
        return centroid

    def fit(self, X_train):
        # Step 1: Initialize centroids at indices 2, 4, 6, 8, ... (3rd, 5th, 7th, 9th points)
        self.centroids = [X_train[2 + 2 * i] for i in range(self.k)]

        while True:
            # Step 2: Assign each point to the nearest centroid
            clusters = [[] for _ in range(self.k)]
            for point in X_train:
                distances = [euclidian_distance(point, c) for c in self.centroids]
                nearest = distances.index(min(distances))
                clusters[nearest].append(point)

            # Step 3: Recalculate centroids
            new_centroids = []
            for i in range(self.k):
                if clusters[i]:
                    new_centroids.append(self.find_cluster_centroid(clusters[i]))
                else:
                    new_centroids.append(self.centroids[i])  # keep old if empty cluster

            # Step 4: Check for convergence (total distance < 0.01)
            total_distance = sum(
                euclidian_distance(new_centroids[i], self.centroids[i])
                for i in range(self.k)
            )

            if total_distance < 0.01:
                break  # keep previous centroids (don't update)

            self.centroids = new_centroids

    def predict(self, X_test):
        predictions = []
        for point in X_test:
            distances = [euclidian_distance(point[:len(c)], c) for c in self.centroids]
            nearest = distances.index(min(distances))
            predictions.append(nearest)
        return predictions