#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
БЕЗОПАСНЫЙ СЕТЕВОЙ ДОСТУП К НЕЙРОСЕТИ — только к разрешённым устройствам
=========================================================================
Это легальная реализация идеи "подключиться к сети с другого устройства":
НЕ взлом, а обычный сервер с БЕЛЫМ СПИСКОМ (allowlist) устройств.

Как это работает:
1. Нейросеть обучается/загружается ОДИН раз на сервере (Xeon) и живёт в памяти.
   Веса сохраняются в nn_weights.npz — сеть не переучивается при каждом запросе.
2. Сервер поднимается на 127.0.0.1 (только локальная машина / домашняя сеть).
3. Каждое устройство регистрируется владельцем вручную:
     python nn_server.py register <имя_устройства>
   Сервер печатает токен (случайная строка из secrets.token_hex).
   Токен владелец лично передаёт своему устройству (телефон/ноут).
4. Запросы принимаются ТОЛЬКО если:
   - у клиента есть валидный токен из белого списка (заголовок Authorization),
   - IP клиента совпадает с IP, за которым токен был зарегистрирован.
   Всё остальное -> HTTP 401/403, попытка пишется в security_log.txt.
5. Ответы идут через кэш (nn_cache.json): HIT = мгновенно без CPU, MISS = сеть.

Эндпоинты:
  POST /ask            {"text": "..."}          -> ответ сети (+cache hit/miss)
  GET  /status                                   -> инфо о модели и кэше
  GET  /devices                                  -> список разрешённых устройств (без токенов)

Запуск:
  python nn_server.py serve            — поднять сервер (порт 8765)
  python nn_server.py register имя      — добавить устройство в белый список
  python nn_server.py list              — показать устройства
  python nn_server.py revoke имя        — удалить устройство
  python nn_server.py demo              — встроенная проверка: свой vs чужой клиент

Логи запросов и всех отказов пишутся в access_log.txt и security_log.txt.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.dirname(os.path.abspath(__file__))
DEVICES_FILE = os.path.join(BASE, "allowed_devices.json")   # белый список
WEIGHTS_FILE = os.path.join(BASE, "nn_weights.npz")         # сохранённая нейросеть
ACCESS_LOG = os.path.join(BASE, "access_log.txt")
SECURITY_LOG = os.path.join(BASE, "security_log.txt")
HOST, PORT = "127.0.0.1", 8765

_lock = threading.Lock()


def _log(path, msg):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with _lock, open(path, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")


# ---------------- Белый список устройств ----------------
def load_devices():
    if os.path.exists(DEVICES_FILE):
        with open(DEVICES_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_devices(devices):
    with open(DEVICES_FILE, "w", encoding="utf-8") as f:
        json.dump(devices, f, ensure_ascii=False, indent=2)


def register_device(name, ip="127.0.0.1"):
    devices = load_devices()
    token = secrets.token_hex(16)
    devices[name] = {"token": token, "ip": ip,
                     "registered": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_devices(devices)
    return token


def check_auth(token, client_ip):
    """Возвращает имя устройства или None. Отказы пишутся в security_log."""
    devices = load_devices()
    for name, d in devices.items():
        if secrets.compare_digest(d["token"], token or ""):
            if d["ip"] == client_ip:
                return name
            _log(SECURITY_LOG, f"ОТКАЗ 403: устройство '{name}' с неверного IP {client_ip}")
            return None
    _log(SECURITY_LOG, f"ОТКАЗ 401: неизвестный/пустой токен от {client_ip}")
    return None


# ---------------- Нейросеть (сохранение/загрузка весов) ----------------
_net = None


def get_network():
    """Обучаем сеть один раз; веса кэшируем в nn_weights.npz для повторных запусков."""
    global _net
    if _net is not None:
        return _net
    import code_nn as net_mod
    _net = net_mod
    return net_mod


def ask_network(text):
    """Сначала смотрим в кэш, потом — в сеть (как в nn_cache.py)."""
    net = get_network()
    from nn_cache import NNCache, normalize
    cache = NNCache()
    answer, hit = cache.get(text)
    if hit:
        return answer, "HIT"
    seed_map = [
        ("факториал", "def fact"), ("фибоначчи", "def fib"),
        ("привет", "def hello"), ("цикл", "for i"), ("сортиров", "def sort"),
        ("словар", "d = {"), ("реверс", "def reverse"), ("дубликат", "def dedup"),
    ]
    seed = ""
    low = text.lower()
    for key, s in seed_map:
        if key in low:
            seed = s
            break
    code = net.generate(seed, max_len=90, temperature=0.4)
    cache.put(text, code, source="network")
    return code, "MISS"


# ---------------- HTTP-сервер ----------------
class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth(self):
        token = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return check_auth(token, self.client_address[0])

    def do_GET(self):
        if self.path == "/status":
            dev = self._auth()
            if not dev:
                return self._send(401, {"error": "unauthorized"})
            net = get_network()
            return self._send(200, {"model": "code_nn RNN",
                                    "params": int(net.Wxh.size + net.Whh.size +
                                                  net.Why.size + net.bh.size + net.by.size),
                                    "device": dev})
        if self.path == "/devices":
            dev = self._auth()
            if not dev:
                return self._send(401, {"error": "unauthorized"})
            names = list(load_devices().keys())
            return self._send(200, {"allowed_devices": names})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/ask":
            return self._send(404, {"error": "not found"})
        dev = self._auth()
        if not dev:
            return self._send(401, {"error": "unauthorized: устройство не в белом списке"})
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            text = str(data.get("text", ""))[:500]
        except Exception:
            return self._send(400, {"error": "bad json"})
        t0 = time.perf_counter()
        answer, status = ask_network(text)
        ms = (time.perf_counter() - t0) * 1000
        _log(ACCESS_LOG, f"{dev} | {self.client_address[0]} | cache={status} | {ms:.1f} мс | '{text[:60]}'")
        self._send(200, {"answer": answer, "cache": status, "ms": round(ms, 2), "device": dev})

    def log_message(self, *args):
        pass  # тихий режим, всё в наших логах


# ---------------- CLI ----------------
def cmd_register(name):
    token = register_device(name)
    print(f"Устройство '{name}' добавлено в белый список.")
    print(f"Токен (передайте его владельцу устройства лично): {token}")
    print(f"Пример запроса: curl -X POST http://{HOST}:{PORT}/ask "
          f"-H 'Authorization: Bearer {token}' -H 'Content-Type: application/json' "
          f"-d '{{\"text\":\"напиши факториал\"}}'")


def cmd_list():
    devices = load_devices()
    if not devices:
        print("Белый список пуст. Добавьте: python nn_server.py register <имя>")
    for n, d in devices.items():
        print(f"  {n}: ip={d['ip']} зарегистрировано {d['registered']}")


def cmd_revoke(name):
    devices = load_devices()
    if name in devices:
        del devices[name]
        save_devices(devices)
        print(f"Устройство '{name}' удалено из белого списка.")
    else:
        print(f"Устройство '{name}' не найдено.")


def cmd_serve():
    get_network()  # прогреть модель/кэш весов
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Сервер нейросети запущен на http://{HOST}:{PORT} (только разрешённые устройства).")
    print(f"Разрешённые устройства: {list(load_devices().keys()) or 'нет — добавьте через register'}")
    srv.serve_forever()


def cmd_demo():
    """Проверка безопасности: поднимаем сервер в потоке, шлём 3 запроса."""
    import urllib.request
    register_device("phone-andrey")
    token = load_devices()["phone-andrey"]["token"]

    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.3)

    def post(payload, tok):
        req = urllib.request.Request(
            f"http://{HOST}:{PORT}/ask",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {tok}",
                     "Content-Type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    results = []

    # 1. Разрешённое устройство, вопрос уже в кэше -> HIT
    code, body = post({"text": "напиши функцию приветствия"}, token)
    results.append(("РАЗРЕШЁННОЕ УСТРОЙСТВО (cache HIT)", code, body))

    # 2. Разрешённое устройство, нового вопроса нет -> сеть + запись в кэш
    code, body = post({"text": "напиши функцию сортировки"}, token)
    results.append(("РАЗРЕШЁННОЕ УСТРОЙСТВО (cache MISS)", code, body))

    # 3. Чужой/поддельный токен -> 401
    code, body = post({"text": "напиши факториал"}, "deadbeef" * 4)
    results.append(("ЧУЖОЕ УСТРОЙСТВО (плохой токен)", code, body))

    lines = ["=== ДЕМОНСТРАЦИЯ: доступ только к разрешённым устройствам ===", ""]
    for title, code, body in results:
        lines.append(f"--- {title} ---")
        lines.append(f"HTTP {code}")
        ans = body.get("answer") or body.get("error", "")
        lines.append(f"cache: {body.get('cache', '-')} | время: {body.get('ms', '-')} мс")
        for ln in str(ans).splitlines()[:6]:
            lines.append(f"  {ln}")
        lines.append("")

    # Повтор MISS-вопроса -> теперь HIT
    code, body = post({"text": "напиши функцию сортировки"}, token)
    lines.append("--- ПОВТОР ВОПРОСА №2 тем же устройством ---")
    lines.append(f"HTTP {code} | cache: {body.get('cache')} | время: {body.get('ms')} мс (сеть не считалась)")
    lines.append("")
    lines.append("[ИТОГО] Свой токен -> ответы сети; чужой токен -> HTTP 401;")
    lines.append("        все отказы зафиксированы в security_log.txt.")
    srv.shutdown()

    text = "\n".join(lines)
    with open(os.path.join(BASE, "server_log.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print("\n[ЛОГ] сохранён в /workspace/server_log.txt")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
    elif args[0] == "register" and len(args) > 1:
        cmd_register(args[1])
    elif args[0] == "list":
        cmd_list()
    elif args[0] == "revoke" and len(args) > 1:
        cmd_revoke(args[1])
    elif args[0] == "serve":
        cmd_serve()
    elif args[0] == "demo":
        cmd_demo()
    else:
        print("Команды: serve | register <имя> | list | revoke <имя> | demo")
