import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('../data/processed', exist_ok=True)
os.makedirs('../figures', exist_ok=True)

print("--- ЗАПУСК ШАГА 1: ПОДГОТОВКА ЕДИНОГО РЯДА ---")

df = pd.read_csv('../data/raw/coffee_shop_sales.csv')
df['date'] = pd.to_datetime(df['timestamp']).dt.date

# Сливаем ВСЕ транзакции в одну мощную кофейню
daily_data = df.groupby('date').agg({
    'total_amount': 'sum',
    'temperature_c': 'mean',
    'weather_condition': lambda x: x.mode()[0] if not x.mode().empty else 'Unknown',
    'holiday_name': lambda x: x.dropna().iloc[0] if not x.dropna().empty else 'None'
}).reset_index()

daily_data['date'] = pd.to_datetime(daily_data['date'])
daily_data = daily_data.set_index('date').asfreq('D').reset_index()

# Заполняем пустоты
global_mean_temp = daily_data['temperature_c'].mean()
daily_data['total_amount'] = daily_data['total_amount'].fillna(0)
daily_data['temperature_c'] = daily_data['temperature_c'].fillna(global_mean_temp)
daily_data['weather_condition'] = daily_data['weather_condition'].fillna('Unknown')
daily_data['holiday_name'] = daily_data['holiday_name'].fillna('None')

daily_data.to_csv('../data/processed/single_shop_daily.csv', index=False)
print(f"Готово! Дней в датасете: {len(daily_data)}")
print("--- ШАГ 1 ЗАВЕРШЕН ---")