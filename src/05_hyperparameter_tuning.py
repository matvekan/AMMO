import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

print("--- ЗАПУСК ШАГА 5: ОПТИМИЗАЦИЯ ГИПЕРПАРАМЕТРОВ ---")

# 1. Загрузка данных
df = pd.read_csv('../data/processed/single_shop_ml_ready.csv', parse_dates=['date']).set_index('date')

y = df['total_amount']
X = df.drop(columns=['total_amount'])

# Масштабирование
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

# Отделяем последние 30 дней для финального экзамена
horizon = 30
X_train, X_test = X_scaled.iloc[:-horizon], X_scaled.iloc[-horizon:]
y_train, y_test = y.iloc[:-horizon], y.iloc[-horizon:]

# Кросс-валидация для временных рядов (3 фолда)
tscv = TimeSeriesSplit(n_splits=3)

print("Начинаем умный перебор параметров (GridSearch)... Это может занять секунд 10-20.\n")

# ==========================================
# МОДЕЛЬ 1: Настройка Elastic Net
# ==========================================
param_grid_en = {
    'alpha': [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
    'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9, 1.0] # 1.0 - это чистое LASSO
}

print("Оптимизация Elastic Net...")
grid_en = GridSearchCV(
    ElasticNet(max_iter=5000, random_state=42),
    param_grid_en,
    cv=tscv,
    scoring='neg_mean_absolute_percentage_error',
    n_jobs=-1 # Используем все ядра процессора для скорости
)
grid_en.fit(X_train, y_train)
best_en = grid_en.best_estimator_

# ==========================================
# МОДЕЛЬ 2: Настройка Случайного леса (Random Forest)
# ==========================================
param_grid_rf = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_split': [2, 5, 10]
}

print("Оптимизация Random Forest...")
grid_rf = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid_rf,
    cv=tscv,
    scoring='neg_mean_absolute_percentage_error',
    n_jobs=-1
)
grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_

# ==========================================
# ФИНАЛЬНЫЙ ТЕСТ НА ОТЛОЖЕННЫХ ДАННЫХ (Последние 30 дней)
# ==========================================
print("\n--- ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ ПОСЛЕ ОПТИМИЗАЦИИ ---")

# Проверяем Elastic Net
preds_en = best_en.predict(X_test)
mape_en = mean_absolute_percentage_error(y_test, preds_en) * 100
print(f"Тюнингованный Elastic Net MAPE: {mape_en:.2f}%")
print(f"  Лучшие параметры: {grid_en.best_params_}")

# Проверяем Random Forest
preds_rf = best_rf.predict(X_test)
mape_rf = mean_absolute_percentage_error(y_test, preds_rf) * 100
print(f"Тюнингованный Random Forest MAPE: {mape_rf:.2f}%")
print(f"  Лучшие параметры: {grid_rf.best_params_}")

# Выбираем абсолютного победителя
if mape_en < mape_rf:
    best_model_name = "Elastic Net"
    best_preds = preds_en
    final_mape = mape_en
else:
    best_model_name = "Random Forest"
    best_preds = preds_rf
    final_mape = mape_rf

print("-" * 60)
print(f"🏆 АБСОЛЮТНЫЙ ПОБЕДИТЕЛЬ: {best_model_name} (MAPE: {final_mape:.2f}%)")
print("-" * 60)

# Строим финальный, самый красивый график
plt.figure(figsize=(14, 6))
plt.plot(y.iloc[-60:].index, y.iloc[-60:], label='Фактическая выручка', color='black', linewidth=2)
plt.plot(y_test.index, best_preds, label=f'Идеальный прогноз ({best_model_name})', color='#ff7f0e', linestyle='--', linewidth=2.5)

# Добавляем заливку зоны ошибки (Confidence/Error margin)
plt.fill_between(y_test.index, best_preds * 0.9, best_preds * 1.1, color='#ff7f0e', alpha=0.15, label='Зона 10% отклонения')

plt.title(f'Финальный прогноз выручки кофейни (Модель: {best_model_name}, MAPE: {final_mape:.2f}%)', fontsize=14, fontweight='bold')
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Выручка (USD)', fontsize=12)
plt.legend(loc='upper left')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('../figures/05_ultimate_forecast.png', dpi=300)
print("--- ШАГ 5 ЗАВЕРШЕН ---")