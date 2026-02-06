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

def load_dataframes():
    '''Loads a dataframe from the designated CSV file.'''
    data_path = 'encoded_data'
    dataframes = [strymread(data_path + '/' + file).dataframe for file in os.listdir(data_path)]
    return dataframes

def convert_messages(df):
    '''Converts the messages from hexadecimal string values to integers.'''

    for i in range(len(df.loc[:, 'Message'])):
        df.loc[:, 'Message'][i] = int(df.loc[:, 'Message'][i], 16)
    return df

def convert_coords(df):
    '''Converts the GPS coordinates from absolute latitude and longitude to delta latitude and lonitude.'''
    time = df.loc[:, 'Time'][:-1]

    lat = [0]
    long = [0]

    for i in range(len(df['Latitude']) - 1):
        lat.append(df.loc[:, 'Latitude'][i+1] - df.loc[:, 'Latitude'][i])
        long.append(df.loc[:, 'Longitude'][i+1] - df.loc[:, 'Longitude'][i])
        
    df.loc[:, 'Latitude'] = lat
    df.loc[:, 'Longitude'] = long

    return df

def filter_IDs(df):
    '''Filters out the IDs that are not relevant to the vehicle's location.'''
    irrelevant_filters = [1568, 1570]
    for i, i_d in enumerate(df.loc[:, 'MessageID']):
        if i_d in irrelevant_filters:
            df = df.drop(labels=i, axis=0)

    return df
    
def to_histogram(interval, df, message_ids):
    '''Converts the dataframe to a histogram representation.'''
    for i_d in message_ids:
            df.loc[:, i_d] = [0 for i in range (len(df))]

    print(list(message_ids.keys()))
    print(interval)

    for current_index, row in df.iterrows():
        print(current_index)
        current_time = row['Time']*(10**9)
        
        time_range = df.between_time(pd.to_datetime(current_time - interval).time(), pd.to_datetime(current_time).time())
        
        c = Counter(time_range)
        
        for message_id in message_ids:
            df.loc[:, message_id][current_index] = c[message_id]
            
    return df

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

    data = stackedData.reshape((stackedData.shape[0], stackedData.shape[1]*stackedData.shape[2]))

    return data
    
def split_data(data):
    '''Splits the data into training and testing data and labels.'''
    X = data[:][:4, 8:] # indices for data
    Y = data[:][5:7] # indices for labels

    kf = KFold(n_splits=10)

    Xtrain = []
    Xtest = []
    Ytrain = []
    Ytest = []

    for train_index, test_index in kf.split(X):
        print("TRAIN:", train_index, "TEST:", test_index)
        x_train, x_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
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
    debug_num_samples = 15000
    
    all_data = []

    messageIDs = []
    for i, df in enumerate(dataframes):
        m = df.loc[:, 'MessageID']
        if len(messageIDs) < len(m):
            messageIDs = m

    for i, dataframe in enumerate(dataframes):
        print('starting dataframe', i+1)
        df = filter_IDs(dataframe.iloc[:debug_num_samples])
        print('filtered ids')
        df = convert_messages(df)
        print('converted messages')
        df = convert_coords(df)
        print('converted coordinates')
        df = to_histogram(3, df, messageIDs)
        print('converted to histogram')
        data = to_np(df)
        print('converted to numpy')
        data = window_data(data)
        print('applied sliding window')
        datalist.append(data)
        print('number of dataframes processed:', (i+1))
        
    all_data = np.concatenate(datalist)
    np.save('pre_split_data.npy', all_data)
        
    Xtrain, Ytrain, Xtest, Ytest = split_data(all_data)
    np.save('Xtrain.npy', Xtrain)
    np.save('Ytrain.npy', Ytrain)
    np.save('Xtest.npy', Xtest)
    np.save('Ytest.npy', Ytest)

    model = RandomForestRegressor(n_estimators=32, max_depth=50)
    model.fit(Xtrain, Ytrain)

    joblib.dump(model, "./random_forest.joblib")
    model.score(Xtest, Ytest)
