import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.ensemble import RandomForestRegressor
import os
import warnings
warnings.filterwarnings('ignore')

print("--- ЗАПУСК ШАГА 6: ГЕНЕРАЦИЯ ГРАФИКОВ ДЛЯ ПОЯСНИТЕЛЬНОЙ ЗАПИСКИ ---")

# Убедимся, что папка существует
os.makedirs('../figures', exist_ok=True)

# ==========================================
# ЧАСТЬ 1: Коррелограммы (Для главы 4.2.3)
# ==========================================
print("Генерация графиков ACF и PACF...")
# Загружаем базовый ряд выручки
df_daily = pd.read_csv('../data/processed/single_shop_daily.csv', parse_dates=['date']).set_index('date')
ts = df_daily['total_amount']

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Автокорреляционная функция (ACF)
plot_acf(ts, lags=30, ax=axes[0], color='#1f77b4')
axes[0].set_title('Автокорреляционная функция (ACF) выручки')
axes[0].set_xlabel('Лаг (дни)')
axes[0].set_ylabel('Коэффициент автокорреляции')
axes[0].grid(True, linestyle='--', alpha=0.5)

# Частная автокорреляционная функция (PACF)
plot_pacf(ts, lags=30, ax=axes[1], color='#ff7f0e', method='ywm')
axes[1].set_title('Частная автокорреляционная функция (PACF) выручки')
axes[1].set_xlabel('Лаг (дни)')
axes[1].set_ylabel('Коэффициент частной автокорреляции')
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
acf_path = '../figures/06_acf_pacf_plots.png'
plt.savefig(acf_path, dpi=300)
plt.close()
print(f"  Сохранено: {acf_path}")

# ==========================================
# ЧАСТЬ 2: Важность признаков (Для главы 4.4)
# ==========================================
print("Генерация графика важности признаков (Feature Importance)...")
# Загружаем матрицу признаков
df_ml = pd.read_csv('../data/processed/single_shop_ml_ready.csv', parse_dates=['date']).set_index('date')

y = df_ml['total_amount']
X = df_ml.drop(columns=['total_amount'])

# Обучаем наш лучший Random Forest (с параметрами из 5 шага)
best_rf = RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_split=2, random_state=42)
best_rf.fit(X, y)

# Извлекаем важность признаков
importances = best_rf.feature_importances_
features = X.columns

# Создаем удобную таблицу и сортируем по убыванию
fi_df = pd.DataFrame({'Feature': features, 'Importance': importances})
fi_df = fi_df.sort_values(by='Importance', ascending=True) # Сортируем так, чтобы самые важные были наверху графика

# Для красоты графика оставим только Топ-15 самых важных факторов, остальные сгруппируем
top_n = 15
fi_top = fi_df.tail(top_n)

plt.figure(figsize=(12, 8))
# Строим горизонтальную столбчатую диаграмму
bars = plt.barh(fi_top['Feature'], fi_top['Importance'] * 100, color='#2ca02c', edgecolor='black')

plt.title('Анализ важности факторных признаков (Топ-15)', fontsize=14, fontweight='bold')
plt.xlabel('Влияние на модель прогнозирования (%)', fontsize=12)
plt.ylabel('Признак', fontsize=12)
plt.grid(axis='x', linestyle='--', alpha=0.7)

# Добавляем подписи процентов прямо на столбцы
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.5, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', va='center', fontsize=10)

plt.tight_layout()
fi_path = '../figures/06_feature_importance.png'
plt.savefig(fi_path, dpi=300)
plt.close()
print(f"  Сохранено: {fi_path}")

print("--- ШАГ 6 ЗАВЕРШЕН ---")