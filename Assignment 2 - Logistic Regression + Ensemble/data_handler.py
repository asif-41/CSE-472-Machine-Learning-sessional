
import numpy as np 
import pandas as pd

def load_dataset():
    """
    function for reading data from csv
    and processing to return a 2D feature matrix and a vector of class
    :return:
    """
    # todo: implement

    data = pd.read_csv('data_banknote_authentication.csv')
    data = data.astype(float)

    ft = data.iloc[:,:-1].to_numpy()
    lb = data.iloc[:,-1].to_numpy()

    return ft, lb


def split_dataset(X, y, test_size = 0.2, shuffle = True):
    """
    function for spliting dataset into train and test
    :param X:
    :param y:
    :param float test_size: the proportion of the dataset to include in the test split
    :param bool shuffle: whether to shuffle the data before splitting
    :return:
    """
    # todo: implement.
    X = pd.DataFrame(X)
    y = pd.DataFrame(y)

    data = pd.concat([X,y], axis=1)
    if shuffle: data = data.sample(frac=1)

    lim = (int) (data.__len__()*(1-test_size))
    tr = data.iloc[: lim]
    tst = data.iloc[lim: ]

    X_train = tr.iloc[:, :-1].to_numpy()
    y_train = tr.iloc[:, -1].to_numpy()
    X_test = tst.iloc[:, :-1].to_numpy()
    y_test = tst.iloc[:, -1].to_numpy()

    return X_train, y_train, X_test, y_test


def bagging_sampler(X, y):
    """
    Randomly sample with replacement
    Size of sample will be same as input data
    :param X:
    :param y:
    :return:
    """
    # todo: implement
    # print(X.shape)
    # print(y.shape)

    X = pd.DataFrame(X)
    y = pd.DataFrame(y)
    data = pd.concat([X,y], axis=1)

    sample = data.sample(frac=1, replace=True)

    X_sample = sample.iloc[:, :-1].to_numpy()
    y_sample = np.expand_dims(sample.iloc[:, -1].to_numpy(), axis=1)
    # print(X_sample.shape)
    # print(y_sample.shape)

    assert X_sample.shape == X.shape
    assert y_sample.shape == y.shape
    return X_sample, y_sample
