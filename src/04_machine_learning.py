import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings

warnings.filterwarnings('ignore')

print("--- ЗАПУСК ШАГА 4: ML С КРОСС-ВАЛИДАЦИЕЙ ---")

df = pd.read_csv('../data/processed/single_shop_ml_ready.csv', parse_dates=['date']).set_index('date')

y = df['total_amount']
X = df.drop(columns=['total_amount'])

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

models = {
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
    "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=100, max_depth=5, random_state=42),
    "LASSO": Lasso(alpha=0.5, max_iter=2000),
    "Elastic Net": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000),
    "Нейросеть (MLP)": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
}

tscv = TimeSeriesSplit(n_splits=3)
best_name = ""
best_avg_mape = float('inf')

print("\n--- Оценка алгоритмов (Среднее по 3 фолдам) ---")
for name, model in models.items():
    cv_mapes = []
    for train_index, test_index in tscv.split(X_scaled):
        X_tr, X_te = X_scaled.iloc[train_index], X_scaled.iloc[test_index]
        y_tr, y_te = y.iloc[train_index], y.iloc[test_index]

        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        cv_mapes.append(mean_absolute_percentage_error(y_te, preds) * 100)

    avg_mape = np.mean(cv_mapes)
    print(f"{name}: Средний MAPE: {avg_mape:.2f}%")

    if avg_mape < best_avg_mape:
        best_avg_mape, best_name = avg_mape, name

print("-" * 50)
print(f"🏆 Лучшая модель: {best_name} (MAPE: {best_avg_mape:.2f}%)")

# Финальный прогноз на последние 30 дней для графика
horizon = 30
X_train_fin, X_test_fin = X_scaled.iloc[:-horizon], X_scaled.iloc[-horizon:]
y_train_fin, y_test_fin = y.iloc[:-horizon], y.iloc[-horizon:]

best_model = models[best_name].fit(X_train_fin, y_train_fin)
final_preds = best_model.predict(X_test_fin)

plt.figure(figsize=(14, 6))
plt.plot(y.iloc[-60:].index, y.iloc[-60:], label='Фактическая выручка', color='black', linewidth=2)
plt.plot(y_test_fin.index, final_preds, label=f'Прогноз ({best_name})', color='red', linestyle='--', linewidth=2)
plt.title(f'Прогноз кофейни на 30 дней ({best_name})', fontsize=14)
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Выручка (USD)', fontsize=12)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('../figures/final_ml_forecast.png')
print("--- ШАГ 4 ЗАВЕРШЕН ---")