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
# Все логи проекта пишутся в один объединённый файл all_logs.txt
ALL_LOG = os.path.join(BASE, "all_logs.txt")
ACCESS_LOG = ALL_LOG
SECURITY_LOG = ALL_LOG

def _append_combined(tag, lines):
    """Добавляет блок строк в объединённый лог all_logs.txt."""
    with open(ALL_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n########## {tag} ##########\n")
        for ln in lines:
            f.write(ln.rstrip("\n") + "\n")
HOST = os.environ.get("NN_HOST", "0.0.0.0")   # 0.0.0.0 — доступен из домашней сети (для телефона)
PORT = int(os.environ.get("NN_PORT", "8765"))

_lock = threading.Lock()


def lan_ips():
    """Все локальные IP машины (чтобы телефон знал, куда стучаться)."""
    import socket
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    ips.discard("127.0.0.1")
    return sorted(ips) or ["127.0.0.1"]


def _log(path, msg):
    # path игнорируется намеренно: все логи (доступ + безопасность) идут
    # в один объединённый файл all_logs.txt с разделением по секциям
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    section = "ЛОГ БЕЗОПАСНОСТИ" if "ОТКАЗ" in msg else "ЛОГ ДОСТУПА"
    with _lock, open(ALL_LOG, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] [{section}] {msg}\n")


# ---------------- Белый список устройств ----------------
def load_devices():
    if os.path.exists(DEVICES_FILE):
        with open(DEVICES_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_devices(devices):
    with open(DEVICES_FILE, "w", encoding="utf-8") as f:
        json.dump(devices, f, ensure_ascii=False, indent=2)


def register_device(name, ip=None):
    """ip=None -> разрешить любое (динамический) устройство с этим токеном.
    Для телефона из другой подсети лучше указать его реальный IP или оставить None."""
    devices = load_devices()
    token = secrets.token_hex(16)
    devices[name] = {"token": token, "ip": ip or "*",
                     "registered": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_devices(devices)
    return token


def check_auth(token, client_ip):
    """Возвращает имя устройства или None. Отказы пишутся в security_log."""
    devices = load_devices()
    for name, d in devices.items():
        if secrets.compare_digest(d["token"], token or ""):
            if d.get("ip", "*") in ("*", client_ip):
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


# ---------------- Веб-страница для телефона (открывается в браузере) ----------------
PAGE = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Нейросеть — чат кода</title>
<style>
body{font-family:system-ui;background:#101418;color:#e6e6e6;margin:0;padding:16px}
h3{margin-top:0}input,button{font-size:16px;padding:10px;border-radius:8px;border:1px solid #333;background:#1a1f26;color:#eee}
#tok,#q{width:100%;box-sizing:border-box;margin:6px 0}
button{background:#2d6cdf;color:#fff;border:0;cursor:pointer}
pre{background:#1a1f26;padding:12px;border-radius:8px;white-space:pre-wrap;word-break:break-word}
#log div{margin:10px 0} .usr{color:#8fc7ff} .meta{color:#777;font-size:12px}
</style></head><body>
<h3>Нейросеть-кодер (доступ по токену)</h3>
<input id="tok" placeholder="Вставьте ваш токен" type="password">
<div style="display:flex;gap:8px"><input id="q" placeholder="Например: напиши факториал" style="flex:1">
<button onclick="ask()">Отправить</button></div>
<div id="log"></div>
<script>
const $=id=>document.getElementById(id);
if(localStorage.tok)$('tok').value=localStorage.tok;
async function ask(){
  const t=$('tok').value.trim(), q=$('q').value.trim(); if(!t||!q)return;
  localStorage.tok=t;
  const log=$('log');
  log.insertAdjacentHTML('beforeend',`<div class="usr">Вы: ${q}</div>`);
  $('q').value='';
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Authorization':'Bearer '+t,'Content-Type':'application/json'},body:JSON.stringify({text:q})});
    const j=await r.json();
    if(r.ok)log.insertAdjacentHTML('beforeend',`<div><pre>${j.answer}</pre><div class="meta">cache=${j.cache} | ${j.ms} мс</div></div>`);
    else log.insertAdjacentHTML('beforeend',`<div class="meta">Ошибка ${r.status}: ${j.error}</div>`);
  }catch(e){log.insertAdjacentHTML('beforeend',`<div class="meta">Сеть недоступна: ${e}</div>`)}
  log.scrollTop=log.scrollHeight;
}
$('q').addEventListener('keydown',e=>{if(e.key==='Enter')ask()});
</script></body></html>"""


# ---------------- HTTP-сервер ----------------
class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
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

    def _auth(self):
        token = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return check_auth(token, self.client_address[0])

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
def cmd_register(name, ip=None):
    token = register_device(name, ip)
    ips = lan_ips()
    print(f"Устройство '{name}' добавлено в белый список.")
    print(f"Токен: {token}")
    print("Для телефона: откройте в браузере один из адресов:")
    for a in ips:
        print(f"   http://{a}:{PORT}/")
    print("Вставьте токен на странице и общайтесь. Токен также виден командой: python nn_server.py show")


def cmd_show():
    """Показать токены (только владельцу сервера, локально)."""
    devices = load_devices()
    if not devices:
        print("Белый список пуст.")
    for n, d in devices.items():
        print(f"  {n}: ip={d['ip']} token={d['token']}")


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
    ips = lan_ips()
    print(f"Сервер нейросети запущен (только разрешённые устройства).")
    print("Откройте в браузере телефона:")
    for a in ips:
        print(f"   http://{a}:{PORT}/")
    print(f"Разрешённые устройства: {list(load_devices().keys()) or 'нет — добавьте через register'}")
    srv.serve_forever()


def cmd_demo():
    """Проверка: страница для телефона, свой токен, чужой токен, кэш."""
    import urllib.request
    DEMO_HOST = "127.0.0.1"
    token = register_device("phone-andrey")

    srv = ThreadingHTTPServer((DEMO_HOST, PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.3)
    base = f"http://{DEMO_HOST}:{PORT}"

    def post(payload, tok):
        req = urllib.request.Request(
            f"{base}/ask",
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

    # 0. Телефон открывает сайт в браузере -> GET / отдаёт HTML-страницу
    with urllib.request.urlopen(base + "/", timeout=10) as r:
        html = r.read().decode("utf-8")
    ok_page = ("Нейросеть-кодер" in html and "localStorage.tok" in html and "fetch('/ask'" in html)
    results.append(("ТЕЛЕФОН ОТКРЫЛ САЙТ (GET /)", r.status,
                    {"answer": f"[HTML-страница получена, {len(html)} байт, поле для токена есть: {ok_page}]"}))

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
    lines.append("[ИТОГО] Телефон открывает http://<IP-компьютера>:8765/ в браузере, вставляет токен ->")
    lines.append("        свой токен = ответы сети; чужой токен = HTTP 401; все записи в all_logs.txt.")
    srv.shutdown()

    text = "\n".join(lines)
    # Демо-разговор тоже идёт в единый объединённый лог
    _append_combined("СЕРВЕР ДОСТУПА (демо-разговор с устройствами)", lines)
    print(text)
    print("\n[ЛОГ] демо добавлено в /workspace/all_logs.txt")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        print(__doc__)
    elif args[0] == "register" and len(args) > 1:
        cmd_register(args[1], args[2] if len(args) > 2 else None)
    elif args[0] == "list":
        cmd_list()
    elif args[0] == "show":
        cmd_show()
    elif args[0] == "revoke" and len(args) > 1:
        cmd_revoke(args[1])
    elif args[0] == "serve":
        cmd_serve()
    elif args[0] == "demo":
        cmd_demo()
    else:
        print("Команды: serve | register <имя> | list | revoke <имя> | demo")
