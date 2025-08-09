# data_generator.py
import numpy as np
import pandas as pd
import math

def gen_hours(n=24*60):
    t = np.arange(n)
    temp = 20 + 5*np.sin(2*math.pi*t/24) + np.random.normal(0,0.5,size=n)
    energy = 0.5*temp + 10*np.sin(2*math.pi*t/168) + np.random.normal(0,1,size=n)
    df = pd.DataFrame({'ts':pd.date_range('2020-01-01', periods=n, freq='H'), 'temp':temp, 'energy':energy})
    return df

if __name__ == '__main__':
    df = gen_hours(24*60)
    df.to_csv('sample_timeseries.csv', index=False)
    print('saved sample_timeseries.csv ({} rows)'.format(len(df)))
