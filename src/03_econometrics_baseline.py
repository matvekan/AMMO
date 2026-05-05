import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

print("--- ЗАПУСК ШАГА 3: ЭКОНОМЕТРИКА ---")

df = pd.read_csv('../data/processed/single_shop_ml_ready.csv', parse_dates=['date']).set_index('date')
ts = df['total_amount']

horizon = 30
train, test = ts.iloc[:-horizon], ts.iloc[-horizon:]

model_arima = ARIMA(train, order=(5, 1, 0)).fit()
forecast_arima = model_arima.forecast(steps=horizon)

model_hw = ExponentialSmoothing(train, seasonal_periods=7, trend='add', seasonal='add').fit()
forecast_hw = model_hw.forecast(steps=horizon)

def print_metrics(name, actual, pred):
    mape = mean_absolute_percentage_error(actual, pred) * 100
    mae = mean_absolute_error(actual, pred)
    print(f"{name} MAPE: {mape:.2f}% (MAE: {mae:.2f}$)")

print_metrics("ARIMA", test, forecast_arima)
print_metrics("Экспоненциальное сглаживание", test, forecast_hw)
print("--- ШАГ 3 ЗАВЕРШЕН ---")