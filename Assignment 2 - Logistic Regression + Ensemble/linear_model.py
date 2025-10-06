
import numpy as np 
import pandas as pd

class LogisticRegression:
    def __init__(self, params):
        """
        figure out necessary params to take as input
        :param params:
        """
        # todo: implement

        self.params = params
        self.weight = []
        self.bias = 0.0
        

    def fit(self, X, y):
        """
        :param X:
        :param y:
        :return: self
        """
        assert X.shape[0] == y.shape[0]
        assert len(X.shape) == 2
        # todo: implement

        sample_cnt = X.shape[0]
        feature_cnt = X.shape[1]

        self.weight = np.zeros(feature_cnt)
        self.bias = 0.0 

        X = pd.DataFrame(X)
        y = pd.DataFrame(y)

        for it in range(0, self.params['iterations'], 1):
            Z = X.dot(self.weight) + self.bias
            Z = self.sigmoid_func(Z)

            err = y - pd.DataFrame(Z) 
            
            # print(err.shape)
            # print(X.shape)
            # print(Z.shape)

            self.weight += self.params['learning_rate']*err.T.dot(X).to_numpy().flatten() / sample_cnt
            self.bias += self.params['learning_rate']*err.sum().to_numpy().flatten()[0] / sample_cnt

            # print(self.weight, self.bias)
        return self

    def predict(self, X):
        """
        function for predicting labels of for all datapoint in X
        :param X:
        :return:
        """
        # todo: implement

        X = pd.DataFrame(X)

        Z = X.dot(self.weight) + self.bias
        Z = pd.DataFrame(self.sigmoid_func(Z))

        ret = (Z >= 0.5).astype(int)
        return ret.to_numpy()

    def sigmoid_func(self, x):
        return 1/(1 + np.exp(-x))
