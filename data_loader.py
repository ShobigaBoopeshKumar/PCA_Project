from sklearn import datasets
import numpy as np

def load_iris():
    iris = datasets.load_iris()
    X = iris.data.astype(float)
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    return X, y, feature_names, target_names
