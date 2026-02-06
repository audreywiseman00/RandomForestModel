import tensorflow as tf
import os
import pandas as pd
import strym
from strym import strymread
import matplotlib.pyplot as plt
from pylab import rcParams
import strym.DBC_Read_Tools as dbc
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from collections import Counter
from tqdm import tqdm

def load_np(X_train_file, Y_train_file, X_test_file, Y_test_file):
    X_train = np.load(X_train_file, allow_pickle=True)
    Y_train = np.load(Y_train_file, allow_pickle=True)
    X_test = np.load(X_test_file, allow_pickle=True)
    Y_test = np.load(Y_test_file, allow_pickle=True)

    return X_train, Y_train, X_test, Y_test

def main():
    # X_train, Y_train, X_test, Y_test = load_np('Xtrain.npy', 'Ytrain.npy', 'Xtest.npy', 'Ytest.npy')
    data = np.load('all_data.npy', allow_pickle=True)

    # print(X_train.shape, Y_train.shape, X_test.shape, Y_test.shape)

    model = RandomForestRegressor(n_estimators=32, max_depth=50)

    scores = 0

    list_range1 = [0, 1, 2, 3, 4, 5]
    list_range2 = [x for x in range(8, len(data[0]))]
    list_range = list_range1 + list_range2

    X = data[:, list_range] # indices for data
    Y = data[:, 6:8] # indices for labels

    kf = KFold(n_splits=10)

    for train_index, test_index in kf.split(X):
        print("TRAIN:", train_index, "TEST:", test_index)
        x_train, x_test = X[train_index], X[test_index]
        y_train, y_test = Y[train_index], Y[test_index]
        print('starting training')
        tqdm(model.fit(x_train, y_train))
        score = model.score(x_test, y_test)
        print(score)
        scores += score
    print(scores/10)
if __name__ == '__main__':
    main()
