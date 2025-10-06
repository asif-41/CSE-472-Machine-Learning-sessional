"""
Refer to: https://en.wikipedia.org/wiki/Precision_and_recall#Definition_(classification_context)
"""


def accuracy(y_true, y_pred):
    """

    :param y_true:
    :param y_pred:
    :return:
    """
    # todo: implement

    crct = 0
    ln = len(y_true) 

    for i in range(0, ln, 1):
        if y_true[i] == y_pred[i]: crct += 1

    return crct / ln
    

def precision_score(y_true, y_pred):
    """

    :param y_true:
    :param y_pred:
    :return:
    """
    # todo: implement

    tp = 0
    fp = 0
    ln = len(y_true)

    for i in range(0, ln, 1):
        if y_pred[i] == 1:
            if y_true[i] == 1: tp += 1
            else: fp += 1

    return tp / (tp+fp)


def recall_score(y_true, y_pred):
    """

    :param y_true:
    :param y_pred:
    :return:
    """
    # todo: implement

    tp = 0
    fn = 0
    ln = len(y_true)

    for i in range(0, ln, 1):
        if y_true[i] == 1:
            if y_pred[i] == 1: tp += 1
            else: fn += 1

    return tp / (tp+fn)


def f1_score(y_true, y_pred):
    """

    :param y_true:
    :param y_pred:
    :return:
    """
    # todo: implement

    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)

    return 2*(prec*rec)/(prec+rec)
