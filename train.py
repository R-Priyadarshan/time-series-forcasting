# train.py
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
import os

seq_len = 48
horizon = 24

df = pd.read_csv('sample_timeseries.csv')
X = df[['temp','energy']].values
scaler = MinMaxScaler()
Xs = scaler.fit_transform(X)

X_seq, y_seq = [], []
for i in range(len(Xs)-seq_len-horizon):
    X_seq.append(Xs[i:i+seq_len])
    y_seq.append(Xs[i+seq_len:i+seq_len+horizon, 0])
X_seq, y_seq = np.array(X_seq), np.array(y_seq)

model = Sequential([LSTM(64, input_shape=(seq_len, X_seq.shape[2])), Dense(horizon)])
model.compile(optimizer='adam', loss='mse')
model.fit(X_seq, y_seq, epochs=5, batch_size=32)
os.makedirs('models', exist_ok=True)
model.save('models/lstm_forecast.h5')
# save scaler
import joblib
joblib.dump(scaler, 'models/scaler.pkl')
print('saved models/lstm_forecast.h5 and models/scaler.pkl')
