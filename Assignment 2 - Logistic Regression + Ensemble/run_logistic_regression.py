"""
main code that you will run
"""

from linear_model import LogisticRegression
from data_handler import load_dataset, split_dataset
from metrics import accuracy, precision_score, recall_score, f1_score

iterations = 100
learning_rate = 0.05
test_frac = 0.2
shuffle = True

if __name__ == '__main__':
    # data load
    X, y = load_dataset()

    # print("Printing x", X)
    # print("Printing y", y)

    # split train and test
    X_train, y_train, X_test, y_test = split_dataset(X, y, test_frac, shuffle)

    # print(X_train.__len__())
    # print(y_train.__len__())
    # print(X_test.__len__())
    # print(y_test.__len__())

    # training
    params = dict({'learning_rate': learning_rate, 'iterations': iterations})
    classifier = LogisticRegression(params)
    classifier.fit(X_train, y_train)

    # testing
    y_pred = classifier.predict(X_test)

    # erpor ekhane!

    # performance on test set
    print('Accuracy ', accuracy(y_true=y_test, y_pred=y_pred))
    print('Recall score ', recall_score(y_true=y_test, y_pred=y_pred))
    print('Precision score ', precision_score(y_true=y_test, y_pred=y_pred))
    print('F1 score ', f1_score(y_true=y_test, y_pred=y_pred))
