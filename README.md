# Project 2 — IoT Time-Series Forecasting (LSTM)

## Overview
Generates synthetic hourly temperature & energy time-series and trains an LSTM to forecast the next 24 hours.

## Setup & Run
```bash
pip install -r requirements.txt
python data_generator.py   # generates sample_timeseries.csv
python train.py            # trains LSTM and saves model
python predict.py          # loads model and prints a sample forecast
```
