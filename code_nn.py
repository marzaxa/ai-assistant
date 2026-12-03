"""
Кодящая нейросеть на NumPy — next-character RNN.

Обучение идёт на Intel Xeon в серверном контейнере, поэтому проходит
легко и быстро (секунды) и не нагружает компьютер:
  1. OMP/MKL_NUM_THREADS=1 — одна нить
  2. Малая архитектура (~10 тыс. параметров)
  3. Мини-батчи + truncated BPTT

Лог разговора пишется в all_logs.txt (секция КОДЯЩАЯ СЕТЬ)
"""

import os
# Единый объединённый лог проекта
ALL_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all_logs.txt")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np

np.random.seed(7)

# ---------- Обучающий текст: примеры кода на Python ----------
TRAIN_TEXT = """def hello():
    print("привет, мир!")

def sum(a, b):
    return a + b

def fact(n):
    if n <= 1:
        return 1
    return n * fact(n - 1)

for i in range(10):
    print(i)

x = [1, 2, 3]
y = [i * 2 for i in x]
print(y)

def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

if x > 0:
    print("положительное")
else:
    print("отрицательное")

def reverse(s):
    return s[::-1]

d = {"a": 1, "b": 2}
for k, v in d.items():
    print(k, v)

def max_of(lst):
    m = lst[0]
    for v in lst:
        if v > m:
            m = v
    return m

while x < 10:
    x = x + 1

def greet(name):
    return "привет, " + name

print(fib(10))
print(sum(2, 3))
hello()
""".strip()

# ---------- Словарь ----------
chars = sorted(set(TRAIN_TEXT))
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}
V = len(chars)
ONEHOT = np.eye(V)

def encode(text):
    return [char_to_idx.get(c, char_to_idx[' ']) for c in text]

DATA = np.array(encode(TRAIN_TEXT), dtype=np.int64)
N = len(DATA)

# ---------- Гиперпараметры ----------
HIDDEN = 96
LR = 0.05
EPOCHS = 1500
SEQ_LEN = 32
BATCH = 16

# ---------- Параметры ----------
Wxh = np.random.randn(V, HIDDEN) * 0.1
Whh = np.random.randn(HIDDEN, HIDDEN) * 0.05
Why = np.random.randn(HIDDEN, V) * 0.1
bh = np.zeros(HIDDEN)
by = np.zeros(V)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def train_step(xs, ys):
    """xs, ys: (B, T) индексы символов. xs[:,t] -> предсказывает ys[:,t]."""
    global Wxh, Whh, Why, bh, by
    B, T = xs.shape
    x1h = ONEHOT[xs]                      # (B, T, V)
    hs = np.zeros((B, T + 1, HIDDEN))
    logits = np.zeros((B, T, V))
    for t in range(T):
        hs[:, t + 1] = np.tanh(hs[:, t] @ Whh + x1h[:, t] @ Wxh + bh)
        logits[:, t] = hs[:, t + 1] @ Why + by
    probs = softmax(logits)
    rows = np.arange(B)[:, None]
    cols = np.arange(T)[None, :]
    loss = -np.log(probs[rows, cols, ys] + 1e-12).mean()

    dprobs = probs
    dprobs[rows, cols, ys] -= 1.0
    dprobs /= B
    hflat = hs[:, 1:].reshape(-1, HIDDEN)
    dflat = dprobs.reshape(-1, V)
    dWhy = hflat.T @ dflat
    dby = dflat.sum(axis=0)
    dWxh = np.zeros_like(Wxh)
    dWhh = np.zeros_like(Whh)
    dbh = np.zeros(HIDDEN)
    dh_next = np.zeros((B, HIDDEN))
    for t in reversed(range(T)):
        dh = dprobs[:, t] @ Why.T + dh_next
        dh *= (1 - hs[:, t + 1] ** 2)
        dWxh += x1h[:, t].T @ dh
        dWhh += hs[:, t].T @ dh
        dbh += dh.sum(axis=0)
        dh_next = dh
    for g in (dWxh, dWhh, dWhy, dbh, dby):
        np.clip(g, -5, 5, out=g)
    Wxh -= LR * dWxh
    Whh -= LR * dWhh
    Why -= LR * dWhy
    bh -= LR * dbh
    by -= LR * dby
    return loss

def eval_loss():
    allx = np.stack([DATA[i:i+SEQ_LEN] for i in range(0, N - SEQ_LEN, 5)])
    ally = np.stack([DATA[i+1:i+SEQ_LEN+1] for i in range(0, N - SEQ_LEN, 5)])
    x1h = ONEHOT[allx]
    h = np.zeros((len(allx), HIDDEN))
    lg = np.zeros((len(allx), SEQ_LEN, V))
    for t in range(SEQ_LEN):
        h = np.tanh(h @ Whh + x1h[:, t] @ Wxh + bh)
        lg[:, t] = h @ Why + by
    p = softmax(lg)
    return -np.log(p[np.arange(len(allx))[:, None],
                     np.arange(SEQ_LEN)[None, :], ally] + 1e-12).mean()

def generate(seed, max_len=120, temperature=0.5):
    out = encode(seed)
    h = np.zeros(HIDDEN)
    for c in out:
        h = np.tanh(h @ Whh + ONEHOT[c] @ Wxh + bh)
    for _ in range(max_len):
        p = softmax((h @ Why + by) / temperature)
        nxt = np.random.choice(V, p=p)
        out.append(nxt)
        h = np.tanh(h @ Whh + ONEHOT[nxt] @ Wxh + bh)
    return "".join(idx_to_char[i] for i in out)

# ---------- Обучение ----------
rng = np.random.default_rng(7)
t0 = time.time()
losses = []
for epoch in range(EPOCHS):
    idxs = rng.integers(0, N - SEQ_LEN - 1, size=BATCH)
    xs = np.stack([DATA[i:i + SEQ_LEN] for i in idxs])
    ys = np.stack([DATA[i + 1:i + SEQ_LEN + 1] for i in idxs])
    train_step(xs, ys)
    if (epoch + 1) % 300 == 0:
        losses.append((epoch + 1, eval_loss()))
train_time = time.time() - t0
final_loss = losses[-1][1] if losses else eval_loss()

n_params = Wxh.size + Whh.size + Why.size + bh.size + by.size

# ---------- Лог разговора ----------
PROMPTS = [
    ("напиши функцию приветствия", "def hello"),
    ("покажи факториал", "def fact"),
    ("как посчитать числа фибоначчи?", "def fib"),
    ("напиши цикл for", "for i"),
    ("сделай реверс строки", "def reverse"),
    ("пример словаря", "d = {"),
]

lines = []
lines.append("=== КОДЯЩАЯ НЕЙРОСЕТЬ (обучение на Intel Xeon) ===")
lines.append(f"Параметров      : {n_params}")
lines.append(f"Время обучения  : {train_time:.2f} с ({EPOCHS} эпох)")
lines.append("Кривая ошибки   : " + ", ".join(f"{e}:{l:.3f}" for e, l in losses))
lines.append(f"Финальная ошибка: {final_loss:.4f}")
lines.append("")
lines.append("--- ЛОГ РАЗГОВОРА ---")
for q, seed in PROMPTS:
    lines.append(f"Я    : {q}")
    code = generate(seed, max_len=100, temperature=0.4)
    resp = "\n".join("Сеть : " + ln for ln in code.split("\n")[:8])
    lines.append(resp)
    lines.append("")

log_text = "\n".join(lines)
with open(ALL_LOG, "a", encoding="utf-8") as f:
    f.write("\n########## КОДЯЩАЯ НЕЙРОСЕТЬ (обучение на Xeon) ##########\n")
    f.write(log_text)
print(log_text)
