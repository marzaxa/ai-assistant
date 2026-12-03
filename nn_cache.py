#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
КЭШ для кодящей нейросети code_nn.py
====================================
Можно ли дать нейросети "пользоваться кэшем"? ДА.

Как это работает:
1. Перед каждым ответом сеть смотрит в кэш (файл nn_cache.json).
2. Если запрос уже был (HIT) -> ответ берётся из кэша мгновенно,
   нейросеть НЕ считается вообще — процессор отдыхает.
3. Если запроса нет (MISS) -> сеть генерирует код, и результат
   ЗАПИСЫВАЕТСЯ в кэш для будущих обращений.
4. Плюс предзаполняем кэш эталонными ответами (правильный код из
   обучающего датасета), чтобы на типовые вопросы выдавался верный код.

Лог разговора пишется в all_logs.txt
"""

import os
# Единый объединённый лог проекта
ALL_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "all_logs.txt")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import re
import time

import code_nn as net  # импорт запускает обучение сети (быстрое, ~секунды)

CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nn_cache.json")


def normalize(text: str) -> str:
    """Нормализация запроса: регистр, пунктуация, лишние пробелы."""
    text = text.lower().strip()
    text = re.sub(r"[^a-zа-яё0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text)


class NNCache:
    def __init__(self, path=CACHE_FILE):
        self.path = path
        self.store = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                self.store = json.load(f)
        self.hits = 0
        self.misses = 0

    def get(self, query):
        key = normalize(query)
        if key in self.store:
            self.hits += 1
            return self.store[key]["answer"], True
        self.misses += 1
        return None, False

    def put(self, query, answer, source):
        self.store[normalize(query)] = {
            "query": query.strip(),
            "answer": answer,
            "source": source,  # "gold" (эталон) или "network" (сама сгенерировала)
            "cached_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.save()

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.store, f, ensure_ascii=False, indent=2)

    def size(self):
        return len(self.store)


# ---------- Эталонные ответы (правильный код из обучающего датасета) ----------
GOLD_ANSWERS = [
    ("напиши функцию приветствия",
     'def hello():\n    print("привет, мир!")'),
    ("покажи факториал",
     "def fact(n):\n    if n <= 1:\n        return 1\n    return n * fact(n - 1)"),
    ("как посчитать числа фибоначчи?",
     "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"),
    ("напиши цикл for",
     "for i in range(10):\n    print(i)"),
    ("сделай реверс строки",
     "def reverse(s):\n    return s[::-1]"),
    ("пример словаря",
     'd = {"a": 1, "b": 2}\nfor k, v in d.items():\n    print(k, v)'),
]


def main():
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=== КЭШИРОВАННАЯ КОДЯЩАЯ НЕЙРОСЕТЬ (Xeon) ===")
    log(f"Параметров сети : {net.n_params}")
    log(f"Обучение заняло : {net.train_time:.2f} с (при импорте модуля)")
    log("")

    cache = NNCache()
    cache.store = {}  # чистый эксперимент

    # Шаг 1: предзаполнение кэша эталонным кодом
    for q, a in GOLD_ANSWERS:
        cache.put(q, a, source="gold")
    log(f"[КЭШ] предзаполнен эталонными ответами: {cache.size()} записей -> nn_cache.json")
    log("")

    # Шаг 2: разговор (часть запросов есть в кэше, часть — нет)
    queries = [
        "напиши функцию приветствия",           # HIT (gold)
        "покажи факториал",                     # HIT (gold)
        "напиши сортировку списка",             # MISS -> сеть, затем в кэш
        "пример словаря",                       # HIT (gold)
        "как посчитать числа фибоначчи?",       # HIT (gold)
        "удалить дубликаты из списка",          # MISS -> сеть, затем в кэш
        "напиши функцию приветствия",           # HIT (повтор!)
        "сделай реверс строки",                 # HIT (gold)
    ]

    log("--- ЛОГ РАЗГОВОРА (сеть + кэш) ---")
    gen_times = []
    for q in queries:
        t0 = time.perf_counter()
        answer, hit = cache.get(q)
        log(f"Я    : {q}")
        if hit:
            src = cache.store[normalize(q)]["source"]
            ms = (time.perf_counter() - t0) * 1000
            log(f"Сеть : [КЭШ-HIT | источник: {src} | {ms:.3f} мс — процессор не нагружен]")
            for ln in answer.splitlines():
                log(f"Сеть : {ln}")
        else:
            code = net.generate("", max_len=80, temperature=0.5)
            ms = (time.perf_counter() - t0) * 1000
            gen_times.append(ms)
            cache.put(q, code, source="network")
            log(f"Сеть : [КЭШ-MISS | сгенерировано сетью за {ms:.1f} мс -> сохранено в кэш]")
            for ln in code.splitlines()[:6]:
                log(f"Сеть : {ln}")
        log("")

    # Шаг 3: повтор MISS-запросов теперь должны быть HIT
    log("--- ПОВТОР РАННЕЕ НЕИЗВЕСТНЫХ ЗАПРОСОВ ---")
    for q in ["напиши сортировку списка", "удалить дубликаты из списка"]:
        t0 = time.perf_counter()
        answer, hit = cache.get(q)
        ms = (time.perf_counter() - t0) * 1000
        log(f"Я    : {q}")
        log(f"Сеть : [КЭШ-HIT | {ms:.3f} мс — сеть не вызывалась]")
        for ln in answer.splitlines()[:4]:
            log(f"Сеть : {ln}")
        log("")

    total_ms = sum(gen_times)
    log("[ИТОГО]")
    log(f"  hits   : {cache.hits}")
    log(f"  misses : {cache.misses} (только они считались сетью, суммарно ~{total_ms:.0f} мс CPU)")
    log(f"  записей в кэше: {cache.size()}")
    log("  Вывод: да, кэш сделать можно, и сеть может им пользоваться.")
    log("  Повторные запросы обслуживаются за доли миллисекунды без обращения к модели,")
    log("  то есть нагрузка на компьютер стремится к нулю.")

    with open(ALL_LOG, "a", encoding="utf-8") as f:
        f.write("\n########## КЭШ НЕЙРОСЕТИ ##########\n")
        f.write("\n".join(lines) + "\n")
    print("\n[ЛОГ] сохранён в /workspace/all_logs.txt")


if __name__ == "__main__":
    main()
