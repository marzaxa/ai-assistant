"""
Крошечная нейросеть с нуля на NumPy — обучается за секунды и НЕ нагружает ПК.

Три приёма, чтобы не "положить" компьютер:
  1. Ограничиваем потоки CPU (OMP/MKL_NUM_THREADS=1) — процессор не уходит в 100%
  2. Крошечная архитектура: 2 -> 8 -> 1 (~30 параметров вместо миллионов)
  3. Маленький batch + мало эпох — обучение занимает доли секунды

Задача: научить сеть предсказывать XOR (классическая нелинейная задача).
"""

import os
# ВАЖНО: задаём ДО импорта numpy — именно это не даёт сети съесть все ядра CPU
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np

np.random.seed(42)

# ---------- Данные: таблица истинности XOR ----------
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
y = np.array([[0], [1], [1], [0]], dtype=np.float64)

# ---------- Архитектура: 2 входа -> 8 нейронов (tanh) -> 1 выход (sigmoid) ----------
HIDDEN = 8

W1 = np.random.randn(2, HIDDEN) * 0.5   # веса первого слоя
b1 = np.zeros((1, HIDDEN))
W2 = np.random.randn(HIDDEN, 1) * 0.5   # веса второго слоя
b2 = np.zeros((1, 1))

LR = 0.5        # скорость обучения
EPOCHS = 3000   # эпохи — для такой модели это миллисекунды

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

start = time.perf_counter()

for epoch in range(EPOCHS):
    # --- прямой проход (forward) ---
    z1 = X @ W1 + b1
    a1 = np.tanh(z1)          # скрытый слой
    z2 = a1 @ W2 + b2
    out = sigmoid(z2)         # предсказание (вероятность)

    # --- ошибка ---
    error = out - y                       # разница с правильным ответом
    loss = np.mean(error ** 2)            # MSE — для отчёта

    # --- обратный проход (backprop) ---
    m = X.shape[0]
    dz2 = error * out * (1 - out)         # производная sigmoid
    dW2 = a1.T @ dz2 / m
    db2 = dz2.sum(axis=0, keepdims=True) / m

    da1 = dz2 @ W2.T
    dz1 = da1 * (1 - a1 ** 2)             # производная tanh
    dW1 = X.T @ dz1 / m
    db1 = dz1.sum(axis=0, keepdims=True) / m

    # --- обновление весов ---
    W1 -= LR * dW1
    b1 -= LR * db1
    W2 -= LR * dW2
    b2 -= LR * db2

train_time = time.perf_counter() - start

# ---------- Проверка результата ----------
z1 = X @ W1 + b1
a1 = np.tanh(z1)
pred = sigmoid(a1 @ W2 + b2)

print(f"Параметров в модели : {W1.size + b1.size + W2.size + b2.size}")
print(f"Время обучения      : {train_time*1000:.1f} мс ({EPOCHS} эпох)")
print(f"Финальная ошибка    : {loss:.6f}")
print("\nВход      Ответ   Предсказание")
for xi, yi, pi in zip(X, y, pred):
    verdict = "OK" if round(pi[0]) == yi[0] else "MISS"
    print(f"{xi}  ->   {yi[0]:.0f}     {pi[0]:.4f}   [{verdict}]")
