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
from datetime import datetime

def load_dataframes():
    '''Loads a dataframe from the designated CSV file.'''
    data_path = 'encoded_data'
    # dataframes = [pd.read_csv(data_path + '/' + file) for file in os.listdir(data_path)]
    dataframes = [strymread('encoded_data/2021-06-03-23-10-26_2T3Y1RFV8KC014025_CAN_Messages.csv').dataframe]
    return dataframes

def convert_messages(df):
    '''Converts the messages from hexadecimal string values to integers.'''
    df_copy = df.copy(deep=True)

    for i, x in tqdm(enumerate(df_copy.iloc[:, 4])):
        df_copy.iloc[i, 4] = int(x, 16)

    return df_copy

def convert_coords(df):
    '''Converts the GPS coordinates from absolute latitude and longitude to delta latitude and lonitude.'''
    df_copy = df.copy(deep=True)
    lat = [0]
    long = [0]

    for i in tqdm(range(len(df_copy.iloc[:, 6]) - 1)):
        lat.append(df_copy.iloc[i+1, 6] - df_copy.iloc[i, 6])
        long.append(df_copy.iloc[i+1, 7] - df_copy.iloc[i, 7])

    df_copy.iloc[:, 6] = lat
    df_copy.iloc[:, 7] = long

    return df_copy

def filter_IDs(df):
    '''Filters out the IDs that are not relevant to the vehicle's location.'''
    df_copy = df.copy(deep=True)
    irrelevant_filters = [1568, 1570]

    for i, i_d in tqdm(enumerate(df_copy.iloc[:, 2])):
        if i_d not in top_messageIDs:
            df_copy = df_copy.drop(labels=i, axis=0)

    return df_copy

def to_histogram(interval, df):
    '''Converts the dataframe to a histogram representation.'''
    df_copy = df.copy(deep=True)
    
    unique_IDs = pd.unique(df_copy.loc[:, 'MessageID'])
    bins = np.arange(np.min(unique_IDs), np.max(unique_IDs))
    histogram, bins = np.histogram(a=df_copy.loc[:,'MessageID'], bins=bins)
    top_messageIDs = np.argsort(histogram)[-100:]

    range_max = len(df_copy.iloc[:, 0])
    for i_d in message_ids:
            df_copy[i_d] = [0 for i in np.arange(0, range_max, dtype=np.int64)] # [0 for i in range(len(df_copy['Clock']))]

    # df_copy.index = pd.DatetimeIndex(df_copy.index) # I added this line because I was getting an error in between_time

    for i, (current_index, row) in tqdm(enumerate(df_copy.iterrows())):
        current_time = float(row.loc['Clock'])*(10**9)

        first_time = pd.to_datetime(current_time - interval).time()
        second_time = pd.to_datetime(current_time).time()
        time_range = df_copy.between_time(first_time, second_time)

        c = Counter(time_range)

        for message_id in message_ids:
            df_copy.iloc[i, 3] = c[message_id]

    return df_copy

def to_np(df):
    '''Converts the dataframes to numpy arrays.'''
    data = df.to_numpy()

    return data

def window_data(data):
    '''Segments the data into chunks by sliding a window over the array.'''
    sequenceLength = 5

    stackedData = []

    # split can_data into subsampled sequences
    for i in range(data.shape[0]-sequenceLength):
        stackedData.append(data[i:i+sequenceLength])

    stackedData = np.array(stackedData)

    print(stackedData.shape)
    data = stackedData.reshape((stackedData.shape[0], stackedData.shape[1]*stackedData.shape[2]))

    return data

def split_data(data):
    '''Splits the data into training and testing data and labels.'''
    print(data.shape)
    list_range1 = [0, 1, 2, 3, 4, 5]
    list_range2 = [x for x in range(8, len(data[0]))]
    list_range = list_range1 + list_range2

    X = data[:, list_range] # indices for data
    Y = data[:, 6:8] # indices for labels

    kf = KFold(n_splits=10)

    Xtrain = []
    Xtest = []
    Ytrain = []
    Ytest = []

    for train_index, test_index in kf.split(X):
        print("TRAIN:", train_index, "TEST:", test_index)
        x_train, x_test = X[train_index], X[test_index]
        y_train, y_test = Y[train_index], Y[test_index]
        Xtrain.append(x_train)
        Xtest.append(x_test)
        Ytrain.append(y_train)
        Ytest.append(y_test)

    Xtrain = np.concatenate(Xtrain)
    Xtest = np.concatenate(Xtest)
    Ytrain = np.concatenate(Ytrain)
    Ytest = np.concatenate(Ytest)

    return Xtrain, Ytrain, Xtest, Ytest

def main():
    dataframes = load_dataframes()

    datalist = []
    debug_num_samples = 10 # 0000

    for i, dataframe in enumerate(dataframes):
        print('starting dataframe', i+1)

        df = dataframe.iloc[:debug_num_samples]
        print(df.shape)

        print('filtering IDs...')
        df_copy, messageIDs = filter_IDs(df)
        print('filtered IDs!')

        print('converting messages...')
        df_copy = convert_messages(df_copy)
        print('converted messages!')

        print('converting coordinates...')
        df_copy = convert_coords(df_copy)
        print('converted coordinates!')

        print('converting to histogram...')
        df_copy = to_histogram(3, df_copy, messageIDs)
        print('finished converting to histogram')

        data = to_np(df_copy)
        print('converted to numpy')

        data = window_data(data)
        print('windowed data')

        np.save('drive' + str(i) + '_data', data)
        datalist.append(data)

    print([d.shape for d in datalist])
    all_data = np.concatenate(datalist)
    np.save('all_data.npy', all_data)

    Xtrain, Ytrain, Xtest, Ytest = split_data(all_data)
    np.save('Xtrain.npy', Xtrain)
    np.save('Ytrain.npy', Ytrain)
    np.save('Xtest.npy', Xtest)
    np.save('Ytest.npy', Ytest)
if __name__ == '__main__':
    main()
