from data_handler import bagging_sampler
import numpy as np 
import pandas as pd 


class BaggingClassifier:
    def __init__(self, base_estimator, n_estimator):
        """
        :param base_estimator:
        :param n_estimator:
        :return:
        """
        # todo: implement

        self.base_estimator = base_estimator
        self.n_estimator = n_estimator
        self.estimators = []

    def fit(self, X, y):
        """
        :param X:
        :param y:
        :return: self
        """
        assert X.shape[0] == y.shape[0]
        assert len(X.shape) == 2
        # todo: implement

        X = pd.DataFrame(X)
        y = pd.DataFrame(y)

        for it in range(0, self.n_estimator, 1):
            x_part, y_part = bagging_sampler(X, y)
            self.estimators.append(self.base_estimator.fit(x_part, y_part))

        return self

    def predict(self, X):
        """
        function for predicting labels of for all datapoint in X
        apply majority voting
        :param X:
        :return:
        """
        # todo: implement

        X = pd.DataFrame(X)
        predictions = []

        for est in self.estimators:
            pred = est.predict(X).flatten()
            predictions.append(pred)
        
        predictions = pd.DataFrame(predictions)
        return predictions.mode(axis=0).to_numpy().flatten()

