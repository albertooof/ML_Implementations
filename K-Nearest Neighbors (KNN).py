import numpy as np


def distances_option_calculator(X, y, distance_type):
    if distance_type == "euclidean":
        return (sum([(X[i] - y[i])**2 for i in range(len(X))]))**0.5
    elif distance_type == "manhattan":
        return sum([abs(X[i] - y[i]) for i in range(len(X))])
    elif distance_type == "hamming":
        return sum([X[i] != y[i] for i in range(len(X))])


class KNN:
    def __init__(self, k, distance_type="euclidean"):
        self.points = None
        self.labels = None
        self.k = k
        self.distance_type = distance_type
    
    def distance(self, point_a, point_b):
        return distances_option_calculator(point_a, point_b, self.distance_type)
    
    def fit(self, X_train, y_train):
        self.points = X_train
        self.labels = y_train

    def predict(self, X_test):
        predictions = []
        for new_point in X_test:
            distances = [self.distance(new_point, p) for p in self.points]
            k_nearest_indices = np.argsort(distances)[:self.k]
            k_nearest_labels = [self.labels[i] for i in k_nearest_indices]
            predictions.append(max(set(k_nearest_labels), key=k_nearest_labels.count))
        return predictions



# knn_euclidean = KNN(k=3)       # default
# knn_manhattan = KNN(k=3, distance_type="manhattan")
# knn_hamming   = KNN(k=3, distance_type="hamming"
