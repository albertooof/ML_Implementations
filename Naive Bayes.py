class NaiveBayes:
    def __init__(self):
        pass
    
    def fit(self, X_train, y_train):
        self.probability_features = {}
        self.probability_target = {}
        target_variable = "target"
        df = X_train.copy()
        df[target_variable] = y_train

        self.classes = y_train.unique()

        # P(class) - cast to float to avoid np.float64
        target_counts = df[target_variable].value_counts()
        total_rows = len(df)
        for cls in self.classes:
            self.probability_target[cls] = float(target_counts[cls] / total_rows)  # ← float()

        # P(class | feature_value) for each feature
        for feature in X_train.columns:
            self.probability_features[feature] = {}
            unique_values = df[feature].unique()

            for value in unique_values:
                self.probability_features[feature][value] = {}
                value_count = len(df[df[feature] == value])

                for cls in self.classes:
                    matching = len(df[(df[feature] == value) & (df[target_variable] == cls)])
                    self.probability_features[feature][value][cls] = matching / value_count


    def get_classes_probability(self, X):
        classes_probabilities = {}

        for cls in self.classes:
            # Start with prior P(class)
            probability = self.probability_target[cls]

            # Multiply by P(class | feature_value) for each feature
            for feature in X.columns:
                feature_value = X[feature].iloc[0]
                probability *= self.probability_features[feature][feature_value][cls]

            classes_probabilities[cls] = probability

        return classes_probabilities
    
    def predict(self, X_test):
        return self.get_classes_probability(X_test)