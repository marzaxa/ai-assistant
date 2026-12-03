"""
Чат-нейросеть на NumPy — обучается за секунды и НЕ нагружает ПК.

Архитектура: next-character модель (RNN-подобная, один скрытый слой).
  Вход: один символ -> one-hot
  Скрытый слой: HIDDEN нейронов (tanh) + рекурсия (предыдущее состояние)
  Выход: вероятности следующего символа (softmax)

Чтобы не нагружать компьютер:
  1. OMP/MKL_NUM_THREADS=1 — одна нить, CPU не уходит в 100%
  2. Крошечный словарь (~30 символов) и ~2 тысячи параметров
  3. ~60 эпох по маленькому тексту диалога — обучение < секунды

Лог разговора пишется в all_logs.txt (секция ЧАТ-НЕЙРОСЕТЬ)
"""

import os
# Единый объединённый лог проекта
ALL_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all_logs.txt")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import time
import numpy as np

np.random.seed(7)

# ---------- Обучающий текст: короткий диалог ----------
TRAIN_TEXT = """привет! я маленькая нейросеть.
как тебя зовут? меня зовут кроша.
чем ты умеешь делать? я умею считать и отвечать словами.
расскажи о себе. я живу в tiny_nn и ем только числа.
спасибо! пожалуйста. пока! до свидания.
""".strip().lower()

# ---------- Словарь ----------
chars = sorted(set(TRAIN_TEXT))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}
V = len(chars)

def encode(text):
    return [char_to_idx.get(c, char_to_idx[' ']) for c in text.lower()]

# ---------- Гиперпараметры ----------
HIDDEN = 48
LR = 0.05
EPOCHS = 120
SEQ_LEN = 16          # длина окна контекста
BATCH = 8             # маленьких батчей мало -> нет нагрузки

# ---------- Веса ----------
Wxh = np.random.randn(V, HIDDEN) * 0.25   # вход -> скрытый
Whh = np.random.randn(HIDDEN, HIDDEN) * 0.25  # рекурсия
Why = np.random.randn(HIDDEN, V) * 0.25   # скрытый -> выход
bh = np.zeros((1, HIDDEN))
by = np.zeros((1, V))

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def forward_batch(seq_idxs):
    """seq_idxs: list of lists (B, T). Возвращает скрытые состояния и логиты."""
    B, T = len(seq_idxs), len(seq_idxs[0])
    h = np.zeros((B, HIDDEN))
    hs = np.zeros((B, T, HIDDEN))
    logits = np.zeros((B, T, V))
    for t in range(T):
        x = np.zeros((B, V))
        for b in range(B):
            x[b, seq_idxs[b][t]] = 1.0
        h = np.tanh(x @ Wxh + h @ Whh + bh)
        hs[:, t] = h
        logits[:, t] = h @ Why + by
    return hs, logits

def train():
    global Wxh, Whh, Why, bh, by
    data = encode(TRAIN_TEXT)
    N = len(data)
    starts = list(range(0, N - SEQ_LEN - 1))
    start_time = time.perf_counter()
    loss = None
    for epoch in range(EPOCHS):
        np.random.shuffle(starts)
        losses = []
        for s in starts[:len(starts) // BATCH]:
            # мини-батч: берём BATCH сдвигов вокруг s
            Xb, Yb = [], []
            for k in range(BATCH):
                pos = min(s + k, N - SEQ_LEN - 2)
                w = data[pos: pos + SEQ_LEN + 1]
                if len(w) < SEQ_LEN + 1:
                    continue
                Xb.append(w[:-1]); Yb.append(w[1:])
            B = len(Xb)
            hs, logits = forward_batch(Xb)
            probs = softmax(logits)
            # кросс-энтропия
            tgt = np.array(Yb)  # (B, T)
            ll = np.log(probs[np.arange(B)[:, None], np.arange(len(Xb[0]))[None, :], tgt] + 1e-9)
            loss = -ll.mean()
            losses.append(loss)
            # --- обратный проход (по времени урезанный, T мал) ---
            dlogits = probs.copy()
            dlogits[np.arange(B)[:, None], np.arange(tgt.shape[1])[None, :], tgt] -= 1.0
            dlogits /= (B * tgt.shape[1])
            dWhy = (hs.reshape(-1, HIDDEN).T @ dlogits.reshape(-1, V))
            dby = dlogits.reshape(-1, V).sum(axis=0, keepdims=True)
            dh_next = np.zeros((B, HIDDEN))
            dWxh = np.zeros_like(Wxh); dWhh = np.zeros_like(Whh); dbh = np.zeros_like(bh)
            T = tgt.shape[1]
            for t in reversed(range(T)):
                dh = dlogits[:, t] @ Why.T + dh_next
                dh_raw = dh * (1 - hs[:, t] ** 2)
                x = np.zeros((B, V))
                for b in range(B):
                    x[b, Xb[b][t]] = 1.0
                dWxh += x.T @ dh_raw
                dWhh += hs[:, t - 1].T @ dh_raw if t > 0 else dWhh + (np.zeros((B, HIDDEN)).T @ dh_raw)
                dbh += dh_raw.sum(axis=0, keepdims=True)
                dh_next = dh_raw @ Whh.T
            Wxh -= LR * dWxh; Whh -= LR * dWhh; Why -= LR * dWhy
            bh -= LR * dbh; by -= LR * dby
    total_params = Wxh.size + Whh.size + Why.size + bh.size + by.size
    train_time = time.perf_counter() - start_time
    return total_params, train_time, loss

def generate(prompt, max_len=120, temperature=0.7):
    """Жадно-случайная генерация продолжения после prompt."""
    idxs = encode(prompt)
    h = np.zeros((1, HIDDEN))
    out = list(idxs)
    for _ in range(max_len):
        last = out[-SEQ_LEN:]
        # прогоняем контекст
        for c in last[:-1]:
            x = np.zeros((1, V)); x[0, c] = 1.0
            h = np.tanh(x @ Wxh + h @ Whh + bh)
        x = np.zeros((1, V)); x[0, last[-1]] = 1.0
        h = np.tanh(x @ Wxh + h @ Whh + bh)
        logits = (h @ Why + by)[0] / temperature
        p = softmax(logits)
        nxt = np.random.choice(V, p=p)
        if nxt == char_to_idx.get('\n', 0) and len(out) > len(idxs) + 3:
            break
        out.append(nxt)
    return ''.join(idx_to_char[i] for i in out[len(idxs):]).strip()

# ---------- Запуск: обучение + «разговор» с логом ----------
if __name__ == "__main__":
    prompts = [
        "привет!",
        "как тебя зовут?",
        "чем ты умеешь",
        "расскажи о себе.",
        "спасибо!",
    ]
    log_lines = []
    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    log("=== ПРОВЕРКА ЧАТ-НЕЙРОСЕТИ ===")
    params, ttime, loss = train()
    log(f"Параметров в модели : {params}")
    log(f"Время обучения      : {ttime*1000:.0f} мс ({EPOCHS} эпох)")
    log(f"Финальная ошибка    : {loss:.4f}")
    log(f"Словарь             : {V} символов")
    log("")
    log("--- ЛОГ РАЗГОВОРА ---")
    for pr in prompts:
        reply = generate(pr)
        log(f"Я    : {pr}")
        log(f"Сеть : {reply if reply else '(пусто)'}")
        log("")

    with open(ALL_LOG, "a", encoding="utf-8") as f:
        f.write("\n########## ЧАТ-НЕЙРОСЕТЬ (разговор) ##########\n")
        f.write("\n".join(log_lines) + "\n")
    print("[лог сохранён в all_logs.txt (секция ЧАТ-НЕЙРОСЕТЬ)]")
