# predict.py
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

seq_len = 48; horizon = 24
model = load_model('models/lstm_forecast.h5')
scaler = joblib.load('models/scaler.pkl')
df = pd.read_csv('sample_timeseries.csv')
X = df[['temp','energy']].values
Xs = scaler.transform(X)
last_seq = Xs[-seq_len:][None,...]
pred_scaled = model.predict(last_seq)[0]
# invert only temp dimension (first column) roughly using scaler scale
# scaler works on both columns; to invert the first column we create fake array
temp_col_min = scaler.data_min_[0]; temp_col_max = scaler.data_max_[0]
# scale back
# these are approximate because scaler applied jointly; better to save full transform logic in practice
preds = pred_scaled * (temp_col_max - temp_col_min) + temp_col_min
print('Next {} hourly temp forecasts (approx):'.format(horizon)) 
print(preds.tolist())
