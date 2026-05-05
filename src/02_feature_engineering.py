import pandas as pd

print("--- ЗАПУСК ШАГА 2: ГЕНЕРАЦИЯ ПРИЗНАКОВ ---")

df = pd.read_csv('../data/processed/single_shop_daily.csv', parse_dates=['date'])
df = df.sort_values('date')

# Календарь
df['day_of_week'] = df['date'].dt.dayofweek
df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
df['month'] = df['date'].dt.month

# Лаги
df['revenue_lag_1'] = df['total_amount'].shift(1)
df['revenue_lag_7'] = df['total_amount'].shift(7)
df['rolling_mean_7'] = df['total_amount'].shift(1).rolling(window=7).mean()

df = df.dropna(subset=['revenue_lag_1', 'revenue_lag_7', 'rolling_mean_7'])

# Кодирование
df = pd.get_dummies(df, columns=['weather_condition', 'holiday_name'], drop_first=False)

for col in df.columns:
    if df[col].dtype == bool:
        df[col] = df[col].astype(int)

df.to_csv('../data/processed/single_shop_ml_ready.csv', index=False)
print(f"Размер итоговой матрицы: {df.shape}")
print("--- ШАГ 2 ЗАВЕРШЕН ---")