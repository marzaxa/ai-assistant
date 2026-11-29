#!/usr/bin/env python3
"""Jarvis-lite: голосовое управление Windows.

Голос -> текст (Google STT) -> действие.
Команда сначала разбирается встроенным парсером (мгновенно, без сети),
и только если он не справился — уходит в LLM.

Быстрый старт:
    pip install -r requirements.txt
    copy .env.example .env      # вписать свой API-ключ
    python client.py

Без ключа программа тоже работает: встроенный парсер понимает
"открой steam", "закрой discord", "прочитай список и открой notepad".

Режимы запуска:
    python client.py                     # голосовой режим
    python client.py --text              # текстовый режим (без микрофона)
    python client.py --say "открой steam"
    python client.py --apps steam        # поиск по индексу приложений
    python client.py --rebuild-index     # пересобрать индекс
    python client.py --friday            # включить режим «Пятница»
    python client.py --barn-door --barn-door-dry-run   # проверить протокол
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import queue
import re
import shutil
import stat
import string
import subprocess
import sys
import threading
import time
import winreg
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

# Кэш индекса храним вне папки проекта, чтобы он не мешал и не попадал в git.
DATA_DIR = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'JarvisLite'
try:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    DATA_DIR = APP_DIR

INDEX_FILE = DATA_DIR / 'apps_index.json'
CACHE_FILE = DATA_DIR / 'apps_cache.json'
STATE_FILE = DATA_DIR / 'state.json'

SAMPLE_RATE = 44100
DEFAULT_RECORD_SECONDS = 5.0


# --------------------------------------------------------------------------
# Конфигурация
# --------------------------------------------------------------------------

def load_env_file(path: Path = APP_DIR / '.env') -> None:
    """Мини-замена python-dotenv: KEY=VALUE, существующие переменные не трогаем."""
    if not path.exists():
        return
    try:
        lines = path.read_text(encoding='utf-8-sig').splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, _, value = line.partition('=')
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()

# 0 = мгновенный вывод (режим голосоваого ассистента). Вернуть эффект печати можно
# через JARVIS_PRINT_DELAY=0.01. Читаем ПОСЛЕ load_env_file(), иначе
# значение из .env не применится.
try:
    PRINT_DELAY = max(0.0, float(os.environ.get('JARVIS_PRINT_DELAY', '0') or 0))
except ValueError:
    PRINT_DELAY = 0.0

API_KEY = os.environ.get('ORCAROUTER_API_KEY', '').strip()
BASE_URL = os.environ.get('ORCAROUTER_BASE_URL', 'https://api.orcarouter.ai/v1').strip()
MODEL_NAME = os.environ.get('JARVIS_MODEL', 'deepseek-flash-free').strip()
try:
    RECORD_SECONDS = float(os.environ.get('JARVIS_RECORD_SECONDS', DEFAULT_RECORD_SECONDS))
except ValueError:
    RECORD_SECONDS = DEFAULT_RECORD_SECONDS
AI_DISABLED = os.environ.get('JARVIS_AI', '1').strip() in {'0', 'false', 'no', 'off'}


def normalize_lang(value: str | None) -> str:
    """Приводит язык к 'en' или 'ru'. По умолчанию — английский."""
    value = (value or '').strip().lower()
    return 'ru' if value.startswith('ru') else 'en'


LANG = normalize_lang(os.environ.get('JARVIS_LANG', 'en'))
CONFIRM_WORDS = {'en': 'confirm', 'ru': 'подтверждаю'}


def barn_door_word() -> str:
    return CONFIRM_WORDS[LANG]


def detect_lang(argv: list[str] | None = None) -> str:
    """Язык можно задать флагом --lang даже до разбора остальных аргументов."""
    items = list(argv if argv is not None else sys.argv[1:])
    for index, item in enumerate(items):
        if item == '--lang' and index + 1 < len(items):
            return normalize_lang(items[index + 1])
        if item.startswith('--lang='):
            return normalize_lang(item.split('=', 1)[1])
    return normalize_lang(os.environ.get('JARVIS_LANG', LANG))


def language_code(word: str) -> str:
    """Превращает 'русский'/'russian'/'ru' в код языка."""
    value = (word or '').lower().strip()
    if value in {'русский', 'русскую', 'russian', 'ru'}:
        return 'ru'
    if value in {'английский', 'английскую', 'english', 'en'}:
        return 'en'
    return ''


def h(english: str, russian: str) -> str:
    """Короткий помощник для локализации аргументов командной строки."""
    return english if LANG == 'en' else russian


def stt_language() -> str:
    """Язык распознавания речи; по умолчанию следует LANGUAGE."""
    return os.environ.get('JARVIS_STT_LANGUAGE', '').strip() or (
        'ru-RU' if LANG == 'ru' else 'en-US'
    )


def update_env_file(updates: dict[str, str]) -> None:
    """Сохраняет настройки в .env, сохраняя остальные строки и комментарии."""
    global LANG, BASE_URL, API_KEY, _client

    path = APP_DIR / '.env'
    try:
        lines = path.read_text(encoding='utf-8-sig').splitlines()
    except OSError:
        lines = []

    replaced: set[str] = set()
    output: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith('#') and '=' in stripped:
            key = stripped.split('=', 1)[0].strip()
            if key in updates:
                output.append(f'{key}={updates[key]}')
                replaced.add(key)
                continue
        output.append(raw)
    for key, value in updates.items():
        if key not in replaced:
            output.append(f'{key}={value}')

    tmp = path.with_suffix('.tmp')
    tmp.write_text('\n'.join(output) + '\n', encoding='utf-8')
    os.replace(tmp, path)

    for key, value in updates.items():
        os.environ[key] = value
    if 'JARVIS_LANG' in updates:
        LANG = normalize_lang(updates['JARVIS_LANG'])
    if 'ORCAROUTER_BASE_URL' in updates:
        BASE_URL = updates['ORCAROUTER_BASE_URL'].strip()
    if 'ORCAROUTER_API_KEY' in updates:
        API_KEY = updates['ORCAROUTER_API_KEY'].strip()
        _client = None


def interactive_setup() -> None:
    """Мастер настройки: язык, адрес API и ключ. Всё сохраняется в .env."""
    matrix_print(h('Jarvis-lite setup', 'Настройки Jarvis-lite'), delay=0)

    updates: dict[str, str] = {}
    try:
        answer = input(h(
            f'Language [en/ru, current {LANG}]: ',
            f'Язык [en/ru, текущий {LANG}]: ',
        )).strip().lower()
        code = language_code(answer) if answer else ''
        if code:
            updates['JARVIS_LANG'] = code

        url = input(h(
            f'API base URL [current {BASE_URL}]: ',
            f'Адрес API [текущий {BASE_URL}]: ',
        )).strip()
        if url:
            updates['ORCAROUTER_BASE_URL'] = url

        # Обычный input позволяет вставлять ключ из буфера (Ctrl+V) в Windows.
        key = input(h(
            'API key (Enter to keep current): ',
            'API-ключ (Enter — оставить текущий): ',
        )).strip()
        if key:
            updates['ORCAROUTER_API_KEY'] = key
    except (EOFError, KeyboardInterrupt):
        print()
        matrix_print(h('Setup cancelled.', 'Настройка отменена.'), delay=0)
        return

    if updates:
        update_env_file(updates)
        matrix_print(h('Saved to .env', 'Сохранено в .env'), delay=0)
    else:
        matrix_print(h('Nothing changed.', 'Ничего не изменено.'), delay=0)


# Подсказки консоли переводятся на лету: исходные строки остаются русскими,
# поэтому старый режим полностью сохраняется при JARVIS_LANG=ru.
EN_REPLACEMENTS = [
    ('[Ошибка сети при распознавании]:', '[Recognition network error]:'),
    ('[Ошибка микрофона]', '[Microphone error]'),
    ('[Микрофон активен]', '[Microphone active]'),
    ('[Аудиопоток захвачен]', '[Audio captured]'),
    ('Расшифровка речи...', 'Transcribing speech...'),
    ('[Распознано]', '[Recognized]'),
    ('[Ошибка запуска]', '[Launch error]'),
    ('[Ошибка чтения]:', '[Read error]:'),
    ('[Ошибка подготовить', '[Error preparing'),
    ('[Ошибка API]', '[API error]'),
    ('[Ошибка ИИ]', '[AI error]'),
    ('[Ошибка]', '[Error]'),
    ('[Внимание]', '[Warning]'),
    ('[Анализ папок]', '[Folder scan]'),
    ('[Чтение данных]', '[Reading data]'),
    ('[Нейросеть]', '[Neural network]'),
    ('[Индекс]', '[Index]'),
    ('[Система]', '[System]'),
    ('[Поиск]', '[Search]'),
    ('[Успех]', '[Success]'),
    ('[Подсказка]', '[Hint]'),
    ('[ИИ]', '[AI]'),
    ('[Джарвис]', '[Jarvis]'),
    ('[Пятница]', '[Friday]'),
    ('[Тест]', '[Test]'),
    ('[Инфо]', '[Info]'),
    ('[Вы]', '[You]'),
    ('[Текстовый режим]', '[Text mode]'),
    ('ПРОТОКОЛЫ РАЗБЛОКИРОВАНЫ', 'PROTOCOLS UNLOCKED'),
    ('ПРОТОКОЛ «АМБАРНАЯ ДВЕРЬ»', 'BARN DOOR PROTOCOL'),
    ('Режим «Пятница тринадцать» активен. Слушаю, босс.',
     'Friday Thirteen mode active. Listening, boss.'),
    ('режим «Пятница тринадцать»', 'Friday Thirteen mode'),
    ('Режим «Пятница» отключён. Возвращаюсь к работе.',
     'Friday mode disabled. Back to work.'),
    ('Не расслышала подтверждение. Повторите.',
     "Didn't hear confirmation. Please repeat."),
    ('Сканирую профиль пользователя и стираю файлы текущей сессии.',
     'Scanning the user profile and deleting current-session files.'),
    ('профиль пользователя', 'the user profile'),
    ('указанные папки', 'configured folders'),
    ('Сканирую', 'Scanning'),
    ('и стираю файлы текущей сессии.', 'and deleting current-session files.'),
    ('Затем выключаю ПК.', 'Then shutting down the PC.'),
    ('Голос не распознан или была тишина.',
     'Speech not recognized or there was silence.'),
    ('Не установлен пакет openai: pip install -r requirements.txt',
     'openai package is missing: pip install -r requirements.txt'),
    ('Ключ не задан — работаю на встроенном разборщике.',
     'No API key — using the built-in parser.'),
    ('Ключ не принят (401). Проверьте ORCAROUTER_API_KEY в .env.',
     'Key rejected (401). Check ORCAROUTER_API_KEY in .env.'),
    ('На аккаунте закончились кредиты (402) — дальше работаю оффлайн.',
     'Account out of credits (402) — continuing offline.'),
    ('недоступна (404). Смените JARVIS_MODEL.',
     'unavailable (404). Change JARVIS_MODEL.'),
    ('Модель вернула невалидный JSON:', 'Model returned invalid JSON:'),
    ('Модель "', 'Model "'),
    ('список файлов:', 'file list:'),
    ('API-ключ не задан: работают только оффлайн-команды.',
     'No API key: only offline commands are available.'),
    ('Сканирую реестр и меню «Пуск»...', 'Scanning registry and Start Menu...'),
    ('Готово:', 'Done:'),
    ('приложений из кэша — поиск мгновенный.',
     'apps from cache — instant search.'),
    ('приложений за', 'apps in'),
    ('Всего приложений:', 'Total apps:'),
    ('[Джарвис] Процесс', '[Jarvis] Process'),
    ('Процесс', 'Process'),
    ('Приложение', 'Application'),
    ("' не найдено.", "' not found."),
    ('мс ->', 'ms ->'),
    ('-> завершаю...', '-> terminating...'),
    ('-> найдено:', '-> found:'),
    ('нет в индексе — точечный поиск по папкам установки...',
     'not in index — targeted search in install folders...'),
    ('Точного совпадения нет. Возможно, вы имели в виду:',
     'No exact match. Did you mean:'),
    ('Запускаю:', 'Launching:'),
    ('Найдено:', 'Found:'),
    ('Найдено файлов:', 'Files found:'),
    ('Завершаю процесс:', 'Terminating process:'),
    ('Похожий процесс:', 'Similar process:'),
    ('остановлен.', 'stopped.'),
    ('не запущен или имя другое.', 'is not running or has a different name.'),
    ('Не удалось обнаружить файл', 'Could not find file'),
    ('Файл найден:', 'File found:'),
    ('Двоичный файл — открываю без вывода содержимого.',
     'Binary file — opening without printing content.'),
    ('Получение содержимого файла...', 'Reading file content...'),
    ('... (показаны первые строки)', '... (first lines shown)'),
    ('Говорите команду', 'Say a command'),
    ('Запустите: python client.py --text', 'Run: python client.py --text'),
    ('Анализ команды...', 'Analyzing command...'),
    ('Не понял, какой процесс закрывать.', "Didn't understand which process to close."),
    ('Не понял, что открыть.', "Didn't understand what to open."),
    ('Не понял, что закрыть.', "Didn't understand what to close."),
    ('Не понял, какой файл читать.', "Didn't understand which file to read."),
    ('Не понял команду. Примеры:', "Didn't understand the command. Examples:"),
    ('Чтение завершено. Запускаю:', 'Reading finished. Launching:'),
    ('Завершаю работу. До связи.', 'Shutting down. Goodbye.'),
    ('Остановлено пользователем.', 'Stopped by user.'),
    ('Введите команду (пустая строка — выход).',
     'Enter a command (empty line to exit).'),
    ('Введите слово', 'Type the word'),
    ('Подтверждение:', 'Confirmation:'),
    ('Подтверждение: скажите', 'Confirmation: say'),
    ('сек)...', 'sec)...'),
    ('(3 сек)', '(3 sec)'),
    ('Скажите', 'Say'),
    ('(пустая строка — отмена)', '(empty line cancels)'),
    ('(две попытки по 3 секунды)', '(two 3-second attempts)'),
    ('без подтверждения)', 'without confirmation)'),
    ('Протокол отменён. Ничего не тронуто.',
     'Protocol cancelled. Nothing was changed.'),
    ('Режим проверки: удаление', 'Dry run: deletion'),
    ('и выключение ПК пропущены.', 'and PC shutdown skipped.'),
    ('Выключение ПК отключено', 'PC shutdown disabled'),
    ('Питание будет отключено через', 'Power will be turned off in'),
    (' с. Отмена', ' s. Cancel'),
    ('Отмена: shutdown /a', 'Cancel with: shutdown /a'),
    ('Не удалось запланировать выключение ПК.',
     'Could not schedule PC shutdown.'),
    ('Не удалось подготовить список файлов:', 'Could not prepare file list:'),
    ('Не удалось удалить файлы:', 'Could not delete files:'),
    ('Не удалось удалить', 'Could not delete'),
    ('файл(ов):', 'file(s):'),
    ('Удалено файлов:', 'Files deleted:'),
    ('Ошибок:', 'Errors:'),
    ('Режим:', 'Mode:'),
    ('Недавних файлов не найдено — стирать нечего.',
     'No recent files found — nothing to delete.'),
    ('... и ещё', '... plus'),
    ('[Микрофон]', '[Microphone]'),
    ('Скажите: Джарвис, открой стим', 'Say: Jarvis, open steam'),
    ('Слушаю имя «Джарвис»...', 'Listening for "Jarvis"...'),
    ('Слушаю имя «Пятница»...', 'Listening for "Friday"...'),
    ('Слушаю...', 'Listening...'),
    ('Слово активации не распознано.', 'Wake word not recognized.'),
    ('Настройки Jarvis-lite', 'Jarvis-lite setup'),
    ('Настройка отменена.', 'Setup cancelled.'),
    ('Язык [en/ru, текущий', 'Language [en/ru, current'),
    ('Адрес API [текущий', 'API base URL [current'),
    ('API-ключ (Enter — оставить текущий):', 'API key (Enter to keep current):'),
    ('Сохранено в .env', 'Saved to .env'),
    ('Ничего не изменено.', 'Nothing changed.'),
    ('Язык переключён на', 'Language switched to'),
    ('поддерживаются en и ru', 'supported: en and ru'),
    ('Настройки доступны в текстовом режиме: python client.py --text --setup',
     'Setup is available in text mode: python client.py --text --setup'),
    (' Запустите с --text и наберите', ' Run with --text and type'),
    (' или с --yes', ' or with --yes'),
    ('доступ: индекс приложений, протоколы, ИИ',
     'available: app index, protocols, AI'),
    ('голосовое управление Windows', 'voice control for Windows'),
    ('источник: локальный индекс + ИИ (опционально)',
     'source: local index + AI (optional)'),
    ('«открой steam»', '"open steam"'),
    ('«закрой discord»', '"close discord"'),
    ('«прочитай список и открой notepad»', '"read list and open notepad"'),
    ('«выход»', '"exit"'),
    (' мс', ' ms'),
    ('мс.', 'ms.'),
    ('Джарвис', 'Jarvis'),
    ('Пятница', 'Friday'),
    ('приложение', 'application'),
]


def to_english(text: str) -> str:
    # Сначала длинные фразы, чтобы короткие теги не «съедали» начало фразы.
    for russian, english in sorted(
        EN_REPLACEMENTS, key=lambda pair: len(pair[0]), reverse=True
    ):
        text = text.replace(russian, english)
    return text


SESSION_START = time.time()
FRIDAY_MODE = {'enabled': False}
RUNTIME = {'barn_door_yes': False, 'voice_mode': False}
_ANSI_READY = False

SYSTEM_PROMPT = """
Ты — интеллектуальное ядро управления компьютером (Джарвис). Твоя задача —
преобразовывать голосовые команды пользователя в строго структурированный JSON.
Возвращай ТОЛЬКО чистый JSON и ничего больше: без пояснений, преамбул и markdown.

Доступные действия (action):
1. "open_app" — открыть приложение.
   Параметр "targets" — список имён exe-файлов без расширения ("steam", "chrome",
   "discord", "telegram"); "target" — первое имя из списка.
2. "close_app" — закрыть приложение. Параметр "targets"/"target" — имя процесса.
3. "read_file_and_open" — прочитать файл и затем открыть приложение.
   Параметры: "filename" (имя файла), "target" (приложение после чтения).
4. "exit" — пользователь хочет завершить работу программы.
5. "friday_mode" — включить/выключить режим «Пятница». Параметр "enabled": true/false.
6. "barn_door" — протокол «Амбарная дверь» (стирание недавних файлов и выключение ПК).
7. "setup" — открыть мастер настроек (язык, адрес API, ключ).
8. "set_language" — сменить язык интерфейса. Параметр "language": "en" или "ru".
9. "unknown" — запрос не понятен или это обычная беседа.

Примеры:
- "открой стим" -> {"action": "open_app", "targets": ["steam"], "target": "steam"}
- "запусти дискорд и телеграм" -> {"action": "open_app", "targets": ["discord", "telegram"], "target": "discord"}
- "закрой стим" -> {"action": "close_app", "targets": ["steam"], "target": "steam"}
- "прочитай список и запусти хром" -> {"action": "read_file_and_open", "filename": "список", "target": "chrome"}
- "пятница тринадцать" -> {"action": "friday_mode", "enabled": true}
- "пятница включи протокол амбарная дверь" -> {"action": "barn_door"}
- "настройки" -> {"action": "setup"}
- "переключи язык на английский" -> {"action": "set_language", "language": "en"}
- "выход" -> {"action": "exit"}
"""

SYSTEM_PROMPT_EN = """
You are the intelligence core of a Windows voice assistant. Convert the user's
voice command into strict structured JSON. Return ONLY clean JSON: no prose,
no preamble, no markdown.

Available actions:
1. "open_app" — launch an application. "targets" is a list of exe base names
   ("steam", "chrome", "discord"); "target" is the first name.
2. "close_app" — terminate a process. "targets"/"target" is the process name.
3. "read_file_and_open" — read a file, then launch an app. Parameters:
   "filename" and "target".
4. "exit" — the user wants to quit the assistant.
5. "friday_mode" — turn Friday mode on/off. Parameter "enabled": true/false.
6. "barn_door" — Barn Door protocol (delete recent files and shut down the PC).
7. "setup" — open the settings wizard (language, API URL, API key).
8. "set_language" — switch interface language. Parameter "language": "en" or "ru".
9. "unknown" — the request is unclear or just casual conversation.

Examples:
- "open steam" -> {"action": "open_app", "targets": ["steam"], "target": "steam"}
- "launch discord and telegram" -> {"action": "open_app", "targets": ["discord", "telegram"], "target": "discord"}
- "close discord" -> {"action": "close_app", "targets": ["discord"], "target": "discord"}
- "read list and open notepad" -> {"action": "read_file_and_open", "filename": "list", "target": "notepad"}
- "friday thirteen" -> {"action": "friday_mode", "enabled": true}
- "friday activate barn door" -> {"action": "barn_door"}
- "settings" -> {"action": "setup"}
- "switch language to russian" -> {"action": "set_language", "language": "ru"}
- "exit" -> {"action": "exit"}
"""


def system_prompt() -> str:
    return SYSTEM_PROMPT_EN if LANG == 'en' else SYSTEM_PROMPT


# --------------------------------------------------------------------------
# Вывод
# --------------------------------------------------------------------------

def matrix_print(text: str, delay: float = 0.015) -> None:
    if PRINT_DELAY == 0.0:
        delay = 0.0
    if FRIDAY_MODE['enabled']:
        text = text.replace('[Джарвис]', '[Пятница]')
    if LANG == 'en':
        text = to_english(text)
    if FRIDAY_MODE['enabled'] and _ANSI_READY:
        text = f'\033[91m{text}\033[0m'
    try:
        for char in text:
            sys.stdout.write(char)
            sys.stdout.flush()
            time.sleep(delay)
        print()
    except UnicodeEncodeError:
        print(text.encode('utf-8', 'replace').decode('utf-8', 'replace'))


def open_decorative_terminals() -> None:
    """Декоративные окна в стиле «матрицы» (включается флагом --cinema)."""
    cmd1 = (
        'mode con: cols=50 lines=12 & title ORCAROUTER_CORE_LOGS & color 0A & '
        'echo [VOICE PACKET RECEIVED] & echo [CONNECTING TO ORCAROUTER: OK] & '
        'echo. & timeout /t 2 > nul'
    )
    subprocess.Popen(f'start cmd /c "{cmd1}"', shell=True)

    cmd2 = (
        'mode con: cols=45 lines=8 & title SYSTEM_SHELL & color 02 & '
        'echo [DECODING DEEPSEEK STREAM...] & timeout /t 1 > nul'
    )
    subprocess.Popen(f'start cmd /c "{cmd2}"', shell=True)


# --------------------------------------------------------------------------
# Индекс приложений: реестр + меню «Пуск» + UWP + фоновый скан диска
# --------------------------------------------------------------------------

KIND_PRIORITY = {'exe': 4, 'lnk': 3, 'uwp': 2, 'protocol': 1}

APPS_SUBKEY = r'SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths'

START_MENU_DIRS = [
    Path(os.environ.get('APPDATA', '')) / 'Microsoft/Windows/Start Menu/Programs',
    Path(os.environ.get('PROGRAMDATA', '')) / 'Microsoft/Windows/Start Menu/Programs',
]

SKIP_DIR_NAMES = {
    'windows', 'winsxs', 'installer', 'driverstore', '$recycle.bin',
    'system volume information', 'recovery', 'config.msi', 'node_modules',
    '__pycache__', '.git', '.venv', 'venv', 'temp', 'tmp', 'cache',
}

BAD_EXE_RE = re.compile(
    r'(unins\d*|uninstall|setup|install|update|updater|crash|reporter|'
    r'helper|vc_?redist|dxsetup|dotnet|elevate|sllauncher|python\d*|pythonw)',
    re.IGNORECASE,
)

SYSTEM_ALIASES = {
    'calc': 'calc.exe',
    'calculator': 'calc.exe',
    'калькулятор': 'calc.exe',
    'notepad': 'notepad.exe',
    'блокнот': 'notepad.exe',
    'explorer': 'explorer.exe',
    'проводник': 'explorer.exe',
    'cmd': 'cmd.exe',
    'консоль': 'cmd.exe',
    'терминал': 'cmd.exe',
    'mspaint': 'mspaint.exe',
    'paint': 'mspaint.exe',
    'паинт': 'mspaint.exe',
    'taskmgr': 'taskmgr.exe',
    'диспетчер задач': 'taskmgr.exe',
    'control': 'control.exe',
    'панель управления': 'control.exe',
    'settings': 'ms-settings:',
    'параметры': 'ms-settings:',
    'настройки': 'ms-settings:',
}

# Русские названия -> английские имена приложений.
RU_ALIASES = {
    'стим': 'steam',
    'хром': 'chrome',
    'гугл хром': 'chrome',
    'гуглхром': 'chrome',
    'телега': 'telegram',
    'телеграм': 'telegram',
    'телеграмм': 'telegram',
    'дискорд': 'discord',
    'блокнот': 'notepad',
    'калькулятор': 'calc',
    'проводник': 'explorer',
    'консоль': 'cmd',
    'терминал': 'cmd',
    'паинт': 'mspaint',
    'диспетчер задач': 'taskmgr',
    'параметры': 'settings',
    'настройки': 'settings',
    'спотифай': 'spotify',
    'ютуб': 'youtube',
    'вк': 'vk',
}

BROWSER_CANDIDATES = ('chrome', 'msedge', 'firefox', 'yandex', 'opera', 'brave')

NOISE_WORDS = {
    'приложение', 'приложения', 'программу', 'программку', 'прогу', 'пожалуйста',
    'сейчас', 'быстро', 'мне', 'плиз', 'плизз', 'the', 'app', 'application',
    'please', 'a', 'my',
}

_TOKEN_RE = re.compile(r'[^0-9a-zа-яё]+')


def normalize_name(name: str) -> str:
    name = name.lower().strip()
    for suffix in ('.exe', '.lnk', '.url'):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return _TOKEN_RE.sub('', name)


@dataclass
class AppEntry:
    name: str
    kind: str
    target: str
    source: str = ''

    def to_dict(self) -> dict:
        return asdict(self)


class AppIndex:
    """Быстрый поиск установленных приложений.

    Ядро индекса (реестр + ярлыки меню «Пуск») собирается за ~100 мс,
    остальное (UWP-приложения и скан папок установки) досыпается в фоне.
    """

    VERSION = 3

    def __init__(self, index_path: Path = INDEX_FILE):
        self.path = Path(index_path)
        self.entries: dict[str, AppEntry] = {}
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self.last_saved = 0.0

    def __len__(self) -> int:
        with self.lock:
            return len(self.entries)

    # -- наполнение -------------------------------------------------------

    def _add(self, name: str, kind: str, target: str, source: str) -> None:
        norm = normalize_name(name)
        if not norm or not target:
            return
        entry = AppEntry(name=name.strip(), kind=kind, target=target, source=source)
        with self.lock:
            current = self.entries.get(norm)
            if current is None or KIND_PRIORITY.get(kind, 0) > KIND_PRIORITY.get(current.kind, 0):
                self.entries[norm] = entry

    def _index_system_aliases(self) -> None:
        for alias, exe in SYSTEM_ALIASES.items():
            if exe.startswith(('ms-', 'shell:')):
                self._add(alias, 'protocol', exe, 'system')
                continue
            path = shutil.which(exe)
            if path:
                self._add(alias, 'exe', path, 'system')

    def _index_app_paths(self) -> None:
        views = (0, winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY)
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for view in views:
                try:
                    base = winreg.OpenKey(root, APPS_SUBKEY, 0, winreg.KEY_READ | view)
                except OSError:
                    continue
                with base:
                    i = 0
                    while True:
                        try:
                            sub = winreg.EnumKey(base, i)
                        except OSError:
                            break
                        i += 1
                        try:
                            with winreg.OpenKey(base, sub) as key:
                                path, _ = winreg.QueryValueEx(key, '')
                        except OSError:
                            continue
                        path = str(path).replace('"', '')
                        if path and os.path.exists(path):
                            self._add(sub, 'exe', path, 'registry')

    def _index_start_menu(self) -> None:
        for base in START_MENU_DIRS:
            if not base.is_dir():
                continue
            for root, _dirs, files in os.walk(base):
                for fname in files:
                    if fname.lower().endswith('.lnk'):
                        self._add(fname, 'lnk', os.path.join(root, fname), 'start-menu')

    def _index_uwp(self, timeout: float = 30.0) -> None:
        """Приложения из Microsoft Store: Get-StartApps -> AppID."""
        script = (
            '[Console]::OutputEncoding=[Text.Encoding]::UTF8; '
            'Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress'
        )
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        try:
            result = subprocess.run(
                ['powershell', '-NoProfile', '-NonInteractive', '-Command', script],
                capture_output=True, text=True, encoding='utf-8', errors='replace',
                timeout=timeout, creationflags=flags,
            )
        except (OSError, subprocess.SubprocessError):
            return
        if result.returncode != 0 or not result.stdout.strip():
            return
        try:
            data = json.loads(result.stdout)
        except ValueError:
            return
        if isinstance(data, dict):
            data = [data]
        for item in data:
            if isinstance(item, dict) and item.get('Name') and item.get('AppID'):
                target = str(item['AppID'])
                kind = 'protocol' if target.lower().startswith(('http://', 'https://')) else 'uwp'
                self._add(item['Name'], kind, target, 'uwp')

    def _walk_for_exes(self, directory: str, depth: int, max_depth: int, deadline: float) -> None:
        if self._stop.is_set() or time.monotonic() > deadline:
            return
        subdirs = []
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    if self._stop.is_set() or time.monotonic() > deadline:
                        return
                    try:
                        if entry.is_file():
                            if entry.name.lower().endswith('.exe') and not BAD_EXE_RE.search(entry.name):
                                stem = entry.name[:-4]
                                if len(stem) >= 3:
                                    self._add(stem, 'exe', entry.path, 'scan')
                        elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                            if entry.name.lower() not in SKIP_DIR_NAMES:
                                subdirs.append(entry.path)
                    except OSError:
                        continue
        except OSError:
            return
        for sub in subdirs:
            self._walk_for_exes(sub, depth + 1, max_depth, deadline)

    def _index_deep(self, max_depth: int = 4, budget: float = 25.0) -> None:
        deadline = time.monotonic() + budget
        roots = self.scan_roots()
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(roots)))) as pool:
            futures = [pool.submit(self._walk_for_exes, root, 0, max_depth, deadline) for root in roots]
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass

    @staticmethod
    def scan_roots() -> list[str]:
        roots = []
        for var in ('PROGRAMFILES', 'PROGRAMFILES(X86)', 'LOCALAPPDATA', 'APPDATA'):
            value = os.environ.get(var)
            if value and os.path.isdir(value):
                roots.append(value)
        for letter in string.ascii_uppercase:
            if letter == 'C':
                continue
            drive = f'{letter}:\\'
            if not os.path.isdir(drive):
                continue
            try:
                with os.scandir(drive) as it:
                    for entry in it:
                        if entry.is_dir(follow_symlinks=False) and entry.name.lower() not in SKIP_DIR_NAMES:
                            roots.append(entry.path)
            except OSError:
                continue
        return roots

    # -- кэш --------------------------------------------------------------

    def load(self) -> bool:
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return False
        if data.get('version') != self.VERSION:
            return False
        self.last_saved = float(data.get('saved_at', 0) or 0)
        loaded = 0
        for raw in data.get('entries', []):
            try:
                entry = AppEntry(
                    name=raw['name'], kind=raw['kind'],
                    target=raw['target'], source=raw.get('source', ''),
                )
            except (KeyError, TypeError):
                continue
            norm = normalize_name(entry.name)
            if norm:
                self.entries[norm] = entry
                loaded += 1
        return loaded > 0

    def save(self) -> None:
        with self.lock:
            payload = {
                'version': self.VERSION,
                'saved_at': int(time.time()),
                'entries': [e.to_dict() for e in self.entries.values()],
            }
        tmp = self.path.with_suffix('.tmp')
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
            os.replace(tmp, self.path)
            self.last_saved = float(payload['saved_at'])
        except OSError:
            pass

    def build_quick(self) -> None:
        self._index_system_aliases()
        self._index_app_paths()
        self._index_start_menu()

    def refresh_in_background(self) -> None:
        try:
            self._index_uwp()
            # Тяжёлый скан папок установки — не чаще раза в сутки.
            if time.time() - self.last_saved > 24 * 3600:
                self._index_deep()
            self.save()
        except Exception:
            pass

    # -- поиск ------------------------------------------------------------

    @staticmethod
    def _score(query: str, name: str) -> int:
        if name == query:
            return 1000
        if name.startswith(query):
            return 900 - min(len(name) - len(query), 100)
        if query in name:
            return 800 - min(len(name) - len(query), 100)
        if name in query:
            return 700 - min(len(query) - len(name), 100)
        ratio = difflib.SequenceMatcher(None, query, name).ratio()
        if ratio >= 0.84:
            return int(ratio * 500)
        return 0

    def find(self, query: str) -> AppEntry | None:
        raw = query.strip().lower()
        if not raw:
            return None
        norm = normalize_name(raw)

        for candidate in (norm, normalize_name(RU_ALIASES.get(raw, ''))):
            if candidate and candidate in self.entries:
                return self.entries[candidate]

        if norm in {'браузер', 'browser', 'интернет'}:
            for name in BROWSER_CANDIDATES:
                if name in self.entries:
                    return self.entries[name]
            for name, entry in self.entries.items():
                if 'browser' in name or 'браузер' in name:
                    return entry

        best: AppEntry | None = None
        best_score = 0
        with self.lock:
            items = list(self.entries.items())
        for name, entry in items:
            score = self._score(norm, name)
            if score > best_score:
                best, best_score = entry, score
        return best if best_score >= 500 else None

    def suggest(self, query: str, limit: int = 6) -> list[AppEntry]:
        norm = normalize_name(query)
        if not norm:
            return []
        variants = [norm]
        alias = normalize_name(RU_ALIASES.get(query.strip().lower(), ''))
        if alias and alias != norm:
            variants.insert(0, alias)
        scored = []
        with self.lock:
            items = list(self.entries.items())
        for name, entry in items:
            score = max(self._score(variant, name) for variant in variants)
            if score <= 0:
                ratio = max(
                    difflib.SequenceMatcher(None, variant, name).ratio() for variant in variants
                )
                if ratio >= 0.6:
                    score = int(ratio * 400)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for score, entry in scored[:limit] if score >= 300]

    def scan_for_exe(self, name: str, budget: float = 10.0) -> str | None:
        """Точечный поиск конкретного exe по папкам установки (последний шанс)."""
        exe_name = name.lower().strip()
        if not exe_name.endswith('.exe'):
            exe_name += '.exe'
        deadline = time.monotonic() + budget
        found: list[str] = []
        guard = threading.Lock()

        def walk(directory: str, depth: int) -> None:
            if found or time.monotonic() > deadline:
                return
            subdirs = []
            try:
                with os.scandir(directory) as it:
                    for entry in it:
                        if found or time.monotonic() > deadline:
                            return
                        try:
                            if entry.is_file():
                                if entry.name.lower() == exe_name:
                                    with guard:
                                        found.append(entry.path)
                                    return
                            elif entry.is_dir(follow_symlinks=False) and depth < 4:
                                if entry.name.lower() not in SKIP_DIR_NAMES:
                                    subdirs.append(entry.path)
                        except OSError:
                            continue
            except OSError:
                return
            for sub in subdirs:
                if found or time.monotonic() > deadline:
                    return
                walk(sub, depth + 1)

        roots = self.scan_roots()
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(roots)))) as pool:
            for root in roots:
                pool.submit(walk, root, 0)
        return found[0] if found else None


APP_INDEX = AppIndex()


def load_or_build_index(index: AppIndex, rebuild: bool = False, background: bool = True) -> None:
    if not rebuild and index.load():
        matrix_print(
            f'[Индекс] {len(index)} приложений из кэша — поиск мгновенный.',
            delay=0.003,
        )
    else:
        started = time.perf_counter()
        matrix_print('[Индекс] Сканирую реестр и меню «Пуск»...', delay=0.003)
        index.build_quick()
        elapsed = (time.perf_counter() - started) * 1000
        matrix_print(f'[Индекс] Готово: {len(index)} приложений за {elapsed:.0f} мс.', delay=0.003)
        index.save()
    if background:
        threading.Thread(target=index.refresh_in_background, daemon=True, name='index-refresh').start()


# --------------------------------------------------------------------------
# Запуск и закрытие приложений
# --------------------------------------------------------------------------

def launch_entry(entry: AppEntry) -> bool:
    try:
        if entry.kind == 'uwp':
            subprocess.Popen(['explorer.exe', f'shell:AppsFolder\\{entry.target}'])
        else:
            os.startfile(entry.target)
        return True
    except OSError as exc:
        matrix_print(f'[Ошибка запуска] {entry.name}: {exc}', delay=0.003)
        return False


def find_and_launch_app(app_name: str, index: AppIndex | None = None) -> bool:
    index = index or APP_INDEX
    started = time.perf_counter()
    entry = index.find(app_name)
    if entry:
        elapsed = (time.perf_counter() - started) * 1000
        matrix_print(f'[Поиск] {elapsed:.0f} мс -> {entry.name} ({entry.kind})', delay=0.003)
        matrix_print(f'[Система] Запускаю: {entry.target}', delay=0.003)
        return launch_entry(entry)

    matrix_print(f'[Поиск] «{app_name}» нет в индексе — точечный поиск по папкам установки...', delay=0.003)
    path = index.scan_for_exe(app_name)
    if path:
        entry = AppEntry(name=Path(path).stem, kind='exe', target=path, source='scan')
        index._add(entry.name, entry.kind, entry.target, entry.source)
        index.save()
        matrix_print(f'[Успех] Найдено: {path}', delay=0.003)
        return launch_entry(entry)

    suggestions = index.suggest(app_name)
    if suggestions:
        matrix_print('[Джарвис] Точного совпадения нет. Возможно, вы имели в виду:', delay=0.003)
        for item in suggestions:
            matrix_print(f'    - {item.name}  ->  {item.target}', delay=0.001)
    else:
        matrix_print(f"[Джарвис] Приложение '{app_name}' не найдено.", delay=0.003)
    return False


PROTECTED_PROCESSES = {
    'explorer', 'winlogon', 'csrss', 'wininit', 'services', 'lsass', 'smss',
    'svchost', 'dwm', 'python', 'pythonw', 'conhost', 'cmd', 'powershell',
    'searchhost', 'shellexperiencehost', 'startmenuexperiencehost',
}


def _run_taskkill(exe: str) -> bool:
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        result = subprocess.run(
            ['taskkill', '/f', '/im', exe],
            capture_output=True, text=True, encoding='cp866', errors='ignore',
            timeout=15, creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def list_processes() -> list[str]:
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        result = subprocess.run(
            ['tasklist', '/fo', 'csv', '/nh'],
            capture_output=True, text=True, encoding='cp866', errors='ignore',
            timeout=20, creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    names = []
    for line in result.stdout.splitlines():
        line = line.strip().strip('"')
        if not line:
            continue
        exe = line.split('","')[0].strip('"').lower()
        if exe.endswith('.exe'):
            names.append(exe)
    return names


def match_process(candidates: list[str], processes: list[str]) -> list[str]:
    """Ищет реальные процессы: «calc» -> CalculatorApp.exe и т.п."""
    scored: dict[str, int] = {}
    for candidate in candidates:
        if len(candidate) < 3:
            continue
        for exe in processes:
            stem = exe[:-4]
            if stem in PROTECTED_PROCESSES:
                continue
            score = 0
            if stem == candidate:
                score = 100
            elif stem.startswith(candidate):
                score = 90
            elif candidate in stem:
                score = 80
            else:
                ratio = difflib.SequenceMatcher(None, candidate, stem).ratio()
                if ratio >= 0.85:
                    score = int(ratio * 70)
            if score > scored.get(exe, 0):
                scored[exe] = score
    return [exe for exe, _ in sorted(scored.items(), key=lambda kv: kv[1], reverse=True)[:5]]


def resolve_process_names(app_name: str, index: AppIndex) -> list[str]:
    """Превращает «калькулятор» в «calc», а «steam» — в реальное имя процесса."""
    names: list[str] = []

    entry = index.find(app_name)
    if entry is not None:
        if entry.kind in {'exe', 'lnk'}:
            # Для ярлыков имя файла тоже совпадает с именем процесса.
            names.append(Path(entry.target).stem.lower())
        names.append(normalize_name(entry.name))

    names.append(normalize_name(app_name))

    result = []
    for name in names:
        if name and name not in result:
            result.append(name)
    return result


def close_app(app_name: str, index: AppIndex | None = None) -> bool:
    index = index or APP_INDEX
    candidates = resolve_process_names(app_name, index)
    if not candidates:
        matrix_print('[Джарвис] Не понял, какой процесс закрывать.', delay=0.003)
        return False

    # 1) прямое совпадение по имени
    for clean in candidates:
        exe = f'{clean}.exe'
        matrix_print(f'[Система] Завершаю процесс: {exe}...', delay=0.003)
        if _run_taskkill(exe):
            matrix_print(f'[Успех] {exe} остановлен.', delay=0.003)
            return True

    # 2) поиск реального процесса (например, calc.exe -> CalculatorApp.exe)
    for exe in match_process(candidates, list_processes()):
        matrix_print(f'[Система] Похожий процесс: {exe} -> завершаю...', delay=0.003)
        if _run_taskkill(exe):
            matrix_print(f'[Успех] {exe} остановлен.', delay=0.003)
            return True

    matrix_print(f'[Джарвис] Процесс {candidates[-1]}.exe не запущен или имя другое.', delay=0.003)
    return False


# --------------------------------------------------------------------------
# Чтение файлов
# --------------------------------------------------------------------------

TEXT_EXTENSIONS = {
    '.txt', '.md', '.json', '.csv', '.log', '.ini', '.cfg', '.yaml', '.yml',
    '.xml', '.html', '.py', '.js', '.ts', '.bat', '.ps1', '.sql',
}


def native_read_and_search_file(filename: str, max_lines: int = 30) -> bool:
    filename = filename.strip().strip('"\'«»')
    if not filename:
        return False

    user_home = Path(os.environ.get('USERPROFILE', Path.home()))
    quick_dirs = [user_home / 'Desktop', user_home / 'Documents', user_home / 'Downloads']
    file_path: Path | None = None

    # 1) Быстрый поиск в типовых папках (мгновенно).
    for folder in quick_dirs:
        if not folder.is_dir():
            continue
        try:
            for candidate in folder.rglob(f'*{filename}*'):
                if candidate.is_file():
                    file_path = candidate
                    break
        except OSError:
            pass
        if file_path:
            break

    # 2) Полный поиск по профилю через `where`.
    if file_path is None:
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        try:
            result = subprocess.run(
                f'where /r "{user_home}" *{filename}*',
                capture_output=True, text=True, shell=True, encoding='cp866',
                errors='ignore', timeout=60, creationflags=flags,
            )
            for line in result.stdout.splitlines():
                line = line.strip()
                if line and Path(line).is_file():
                    file_path = Path(line)
                    break
        except (OSError, subprocess.SubprocessError):
            pass

    if file_path is None:
        matrix_print(f"\n[Джарвис] Не удалось обнаружить файл '{filename}'.", delay=0.003)
        return False

    matrix_print(f'[Анализ папок] Файл найден: {file_path}', delay=0.003)
    if file_path.suffix.lower() not in TEXT_EXTENSIONS:
        matrix_print('[Чтение данных] Двоичный файл — открываю без вывода содержимого.', delay=0.003)
        try:
            os.startfile(file_path)
        except OSError:
            pass
        return True

    matrix_print('[Чтение данных] Получение содержимого файла...', delay=0.003)
    print('=' * 40)
    try:
        with file_path.open('r', encoding='utf-8', errors='ignore') as handle:
            for number, line in enumerate(handle):
                if number >= max_lines:
                    matrix_print('... (показаны первые строки)', delay=0.001)
                    break
                matrix_print(line.rstrip('\n'), delay=0.004)
    except OSError as exc:
        matrix_print(f'[Ошибка чтения]: {exc}', delay=0.003)
        return False
    print('=' * 40)
    return True


# --------------------------------------------------------------------------
# Голос
# --------------------------------------------------------------------------

def listen_voice_command(seconds: float = RECORD_SECONDS,
                         prompt: str | None = None) -> str | None:
    # Тяжёлые библиотеки подключаются только здесь, чтобы текстовые команды
    # и поиск приложений запускались мгновенно.
    import sounddevice as sd
    import speech_recognition as sr
    from scipy.io.wavfile import write

    recognizer = sr.Recognizer()
    print('\n' + '=' * 50)
    message = prompt or f'Говорите команду ({seconds:g} сек)...'
    matrix_print(f'[Микрофон активен] {message}', delay=0.01)

    try:
        recording = sd.rec(
            int(seconds * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='int16',
        )
        sd.wait()
    except Exception as exc:
        matrix_print(f'[Ошибка микрофона] {exc}', delay=0.003)
        matrix_print('[Подсказка] Запустите: python client.py --text', delay=0.003)
        return None

    matrix_print('[Аудиопоток захвачен] Расшифровка речи...', delay=0.003)
    virtual_wav = io.BytesIO()
    write(virtual_wav, SAMPLE_RATE, recording)
    virtual_wav.seek(0)

    with sr.AudioFile(virtual_wav) as source:
        audio_data = recognizer.record(source)
    try:
        text = recognizer.recognize_google(audio_data, language=stt_language())
        matrix_print(f'[Распознано] {text}', delay=0.003)
        return text
    except sr.UnknownValueError:
        matrix_print('[Система] Голос не распознан или была тишина.', delay=0.003)
    except sr.RequestError as exc:
        matrix_print(f'[Ошибка сети при распознавании]: {exc}', delay=0.003)
    return None


def wake_words() -> list[str]:
    """Слова активации. В режиме «Пятница» дополнительно работает её имя."""
    words = ['джарвис', 'jarvis']
    if FRIDAY_MODE['enabled']:
        words.extend(['пятница', 'friday'])
    return words


def strip_wake_word(text: str) -> str | None:
    """Убирает имя активации и возвращает команду. None — имя не найдено."""
    lowered = (text or '').lower()
    for word in wake_words():
        pattern = r'(?<!\w)' + re.escape(word) + r'(?!\w)'
        if re.search(pattern, lowered):
            cleaned = re.sub(
                r'(?<!\w)(?:эй|привет|hey|ok|окей|алло)\s+', '', text, flags=re.IGNORECASE
            )
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
            return cleaned.strip(' ,.!?:;—-')
    return None


def is_self_activating_command(text: str) -> bool:
    """Команды, которые работают и без имени (как раньше, в голосовом режиме)."""
    action = parse_command_locally(text).get('action')
    return action in {
        'friday_mode', 'barn_door', 'exit', 'setup', 'set_language',
    }


def listen_wake_word_loop(index: 'AppIndex | None') -> None:
    """Непрерывное прослушивание: реагируем на имя, без фиксированной задержки."""
    import speech_recognition as sr
    import sounddevice as sd

    class SoundDeviceMic(sr.AudioSource):
        """Источник аудио для SpeechRecognition через sounddevice (без PyAudio).

        Наследуемся от sr.AudioSource: speech_recognition проверяет тип
        источника в Recognizer.listen().
        """

        SAMPLE_WIDTH = 2  # int16

        def __init__(self, sample_rate: int = SAMPLE_RATE):
            self.SAMPLE_RATE = sample_rate
            self.CHUNK = 1600  # ~36 ms audio frames
            self._chunks: 'queue.Queue[bytes]' = queue.Queue()
            self._buffer = bytearray()
            self._stream = None
            self.stream = None  # то, что использует speech_recognition

        def __enter__(self) -> 'SoundDeviceMic':
            self._stream = sd.InputStream(
                samplerate=self.SAMPLE_RATE, channels=1, dtype='int16',
                callback=self._on_audio,
            )
            self._stream.start()
            self.stream = self
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            self.stream = None
            return False

        def _on_audio(self, indata, frames, time_info, status) -> None:
            self._chunks.put(bytes(indata))

        def read(self, size: int) -> bytes:
            """Блокирующее чтение — его ожидает speech_recognition."""
            while len(self._buffer) < size:
                self._buffer.extend(self._chunks.get())
            data = bytes(self._buffer[:size])
            del self._buffer[:size]
            return data

    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 0.7
    recognizer.phrase_threshold = 0.2
    recognizer.dynamic_energy_threshold = True

    wake = 'Пятница' if FRIDAY_MODE['enabled'] else ('Джарвис' if LANG == 'ru' else 'Jarvis')
    matrix_print(f'[Микрофон] Слушаю имя «{wake}»...', delay=0)
    matrix_print('[Подсказка] Скажите: Джарвис, открой стим', delay=0)

    def recognize(audio) -> str | None:
        try:
            return recognizer.recognize_google(audio, language=stt_language())
        except sr.UnknownValueError:
            return None
        except sr.RequestError as exc:
            matrix_print(f'[Ошибка сети при распознавании]: {exc}', delay=0)
            return None

    try:
        mic = SoundDeviceMic()
    except Exception as exc:
        matrix_print(f'[Ошибка микрофона] {exc}', delay=0)
        matrix_print('[Подсказка] Запустите: python client.py --text', delay=0)
        return

    with mic as source:
        try:
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
        except Exception:
            pass

        while True:
            audio = recognizer.listen(source, phrase_time_limit=10)
            text = recognize(audio)
            if not text:
                continue
            matrix_print(f'[Распознано] {text}', delay=0)
            command = strip_wake_word(text)
            if command is None:
                # Служебные команды («пятница тринадцать», «выход», ...) работают и без имени
                if is_self_activating_command(text):
                    command = text
                else:
                    continue
            if not command:  # только имя: сразу слушаем команду
                matrix_print('[Джарвис] Слушаю...', delay=0)
                try:
                    audio = recognizer.listen(
                        source, timeout=5, phrase_time_limit=10
                    )
                except sr.WaitTimeoutError:
                    continue
                command = recognize(audio)
                if not command:
                    continue
                matrix_print(f'[Распознано] {command}', delay=0)
            if handle_text(command, index) == 'exit':
                break


# --------------------------------------------------------------------------
# Встроенный разборщик команд (работает без интернета и без ИИ)
# --------------------------------------------------------------------------

SPLIT_RE = re.compile(r'\s*(?:,|;|\s+и\s+|\s+потом\s+|\s+затем\s+|\s+and\s+|\s+then\s+)\s*')
STOP_PHRASES = {
    'выход', 'выйти', 'пока', 'стоп', 'хватит', 'заверши работу',
    'выключись', 'exit', 'quit', 'stop', 'goodbye', 'see you',
}

# «отмени протокол», «cancel barn door», «нет» — НЕ запускаем протокол.
BARN_DOOR_CANCEL_RE = re.compile(
    r"(^|\s)(не|нет|не надо|не включай|не запускай|отмен\w*|отбой|стоп|"
    r"no|cancel\w*|abort|don't|do not)(\s|$)",
    re.IGNORECASE,
)


def is_barn_door_cancel(text: str) -> bool:
    return bool(BARN_DOOR_CANCEL_RE.search((text or '').lower()))


def is_barn_door_confirmation(text: str) -> bool:
    """Слово «подтверждаю» (голосом или текстом) — и только оно."""
    lowered = (text or '').lower()
    if is_barn_door_cancel(lowered):  # «не подтверждаю» не подтверждение
        return False
    words = re.findall(r'[а-яёa-z]+', lowered)
    return any(word in words for word in CONFIRM_WORDS.values())


def split_targets(text: str) -> list[str]:
    targets = []
    for part in SPLIT_RE.split(text):
        clean = re.sub(r'[«»"\'`]', '', part).strip(' .,!?')
        clean = ' '.join(word for word in clean.split() if word not in NOISE_WORDS)
        if clean:
            targets.append(clean)
    return targets


def parse_command_locally(text: str) -> dict:
    """Быстрый оффлайн-разбор. Возвращает {'action': 'unknown'}, если не понял."""
    raw = text.lower().strip(' .,!?')
    if not raw:
        return {'action': 'unknown'}

    if raw in {'настройки', 'настроить', 'settings', 'setup'}:
        return {'action': 'setup'}

    match = re.search(
        r'(?:смени|переключи|change|switch)\s+(?:язык|language)\s+(?:на\s+|to\s+)?'
        r'(?P<lang>русский|русскую|английский|английскую|russian|english|ru|en)',
        raw,
    ) or re.match(
        r'^(?:язык|language)\s+(?P<lang>русский|русскую|английский|английскую|'
        r'russian|english|ru|en)$',
        raw,
    )
    if match:
        code = language_code(match.group('lang'))
        if code:
            return {'action': 'set_language', 'language': code}

    if raw in STOP_PHRASES or any(phrase in raw for phrase in ('заверши работу', 'выключись')):
        return {'action': 'exit'}

    # «пятница включи протокол амбарная дверь»
    if any(phrase in raw for phrase in (
        'амбарная дверь', 'barn door', 'barn-door', 'барн дор',
    )):
        if is_barn_door_cancel(raw):
            return {'action': 'unknown'}
        return {'action': 'barn_door'}

    # «пятница тринадцать»
    if re.search(r'(пятниц|friday).*(тринадцат|thirteen|13)', raw) or raw in {
        'режим пятницы', 'пятница', 'пятница режим', 'friday', 'friday mode',
        'friday mode on', 'activate friday', 'enable friday',
    }:
        return {'action': 'friday_mode', 'enabled': True}

    # «обычный режим», «пятница отключись»
    if re.search(
        r'обычный режим|(отключи|выключи|убери).*пятниц|пятница.*(отключ|выключ|хватит)'
        r'|normal mode|(turn off|disable|deactivate).*friday|friday.*(off|off mode)',
        raw,
    ):
        return {'action': 'friday_mode', 'enabled': False}

    # "прочитай список и запусти хром"
    match = re.search(
        r'^(?:прочитай|прочти|открой и прочитай|read(?:\s+file)?)\s+(?:файл\s+)?'
        r'(?P<filename>[^,]+?)'
        r'(?:\s+(?:и|потом|затем|and|then)\s+'
        r'(?:запусти|открой|открыть|запустить|open|launch|run|start)\s+(?P<target>.+))?$',
        raw,
    )
    if match:
        filename = split_targets(match.group('filename'))
        result = {'action': 'read_file_and_open', 'filename': filename[0] if filename else ''}
        if match.group('target'):
            targets = split_targets(match.group('target'))
            if targets:
                result['targets'] = targets
                result['target'] = targets[0]
        return result

    # "открой steam и discord"
    match = re.match(
        r'^(?:открой|открыть|запусти|запустить|включи|стартуй|open|launch|run|start)\s+(?P<targets>.+)$',
        raw,
    )
    if match:
        targets = split_targets(match.group('targets'))
        if targets:
            return {'action': 'open_app', 'targets': targets, 'target': targets[0]}

    # "закрой discord"
    match = re.match(
        r'^(?:закрой|закрыть|выключи|выруби|убей|останови|close|kill|stop|terminate)\s+(?P<targets>.+)$',
        raw,
    )
    if match:
        targets = split_targets(match.group('targets'))
        if targets:
            return {'action': 'close_app', 'targets': targets, 'target': targets[0]}

    return {'action': 'unknown'}


# --------------------------------------------------------------------------
# LLM (используется только если встроенный парсер не справился)
# --------------------------------------------------------------------------

_client = None


def get_client():
    global _client
    if not API_KEY:
        return None
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=30, max_retries=0)
    return _client


def ask_jarvis_brain(user_text: str) -> dict:
    global AI_DISABLED
    try:
        client = get_client()
    except ImportError:
        matrix_print('[ИИ] Не установлен пакет openai: pip install -r requirements.txt', delay=0.003)
        AI_DISABLED = True
        return {'action': 'unknown'}

    if client is None:
        matrix_print('[ИИ] Ключ не задан — работаю на встроенном разборщике.', delay=0.003)
        AI_DISABLED = True
        return {'action': 'unknown'}

    matrix_print('[Нейросеть] Анализ команды...', delay=0.003)
    raw_reply = ''
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {'role': 'system', 'content': system_prompt()},
                {'role': 'user', 'content': user_text},
            ],
            temperature=0.1,
        )
        raw_reply = (response.choices[0].message.content or '').strip()
    except Exception as exc:
        status = getattr(exc, 'status_code', None)
        if status == 401:
            matrix_print('[ИИ] Ключ не принят (401). Проверьте ORCAROUTER_API_KEY в .env.', delay=0.003)
            AI_DISABLED = True
        elif status == 402:
            matrix_print('[ИИ] На аккаунте закончились кредиты (402) — дальше работаю оффлайн.', delay=0.003)
            AI_DISABLED = True
        elif status == 404:
            matrix_print(f'[ИИ] Модель "{MODEL_NAME}" недоступна (404). Смените JARVIS_MODEL.', delay=0.003)
        else:
            matrix_print(f'[Ошибка API] {type(exc).__name__}: {str(exc)[:200]}', delay=0.003)
        return {'action': 'unknown'}

    clean_json = raw_reply.replace('```json', '').replace('```', '').strip()
    try:
        data = json.loads(clean_json)
    except json.JSONDecodeError:
        matrix_print(f'[Ошибка ИИ] Модель вернула невалидный JSON: {raw_reply[:200]}', delay=0.003)
        return {'action': 'unknown'}
    return data if isinstance(data, dict) else {'action': 'unknown'}


# --------------------------------------------------------------------------
# Режим «Пятница» и протокол «Амбарная дверь»
# --------------------------------------------------------------------------

# Эти файлы протокол не трогает никогда: ассистент, его настройки и файлы системы.
BARN_DOOR_KEEP_NAMES = {
    'client.py', 'client_original_backup.py', 'start.bat', '.env', '.env.example',
    'apps_index.json', 'apps_index.tmp', 'barn_door.log', 'barn_door_list.txt',
    'ntuser.dat', 'ntuser.dat.log', 'ntuser.dat.log1', 'ntuser.dat.log2',
    'hiberfil.sys', 'pagefile.sys', 'swapfile.sys', 'desktop.ini', 'thumbs.db',
    'iconcache.db',
}

# Папки, которые пропускаем при расширенном поиске (в отличие от индекса приложений).
BARN_DOOR_SKIP_DIR_NAMES = SKIP_DIR_NAMES | {
    'appdata', 'programdata', 'program files', 'program files (x86)',
    'documents and settings', 'perflogs', 'system32', 'syswow64',
    '$windows.~bt', '$windows.~ws', '.vscode', '.idea', '.cache',
}


def _is_hidden_or_system(entry: os.DirEntry) -> bool:
    """Скрытые и системные файлы не кандидаты на удаление."""
    if entry.name.startswith('.'):
        return True
    try:
        attrs = entry.stat(follow_symlinks=False).st_file_attributes
    except (AttributeError, OSError):
        return False
    mask = getattr(stat, 'FILE_ATTRIBUTE_HIDDEN', 0) | getattr(
        stat, 'FILE_ATTRIBUTE_SYSTEM', 0
    )
    return bool(attrs & mask)


def enable_ansi() -> bool:
    """Включает ANSI-цвета в консоли Windows 10+."""
    global _ANSI_READY
    if _ANSI_READY:
        return True
    if os.name != 'nt':
        _ANSI_READY = True
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            _ANSI_READY = True
    except Exception:
        _ANSI_READY = False
    return _ANSI_READY


def load_state() -> None:
    """Возвращает режим «Пятница» после перезапуска программы."""
    try:
        data = json.loads(STATE_FILE.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    if data.get('friday'):
        FRIDAY_MODE['enabled'] = True


def save_state() -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix('.tmp')
        tmp.write_text(
            json.dumps({'friday': FRIDAY_MODE['enabled']}, ensure_ascii=False),
            encoding='utf-8',
        )
        os.replace(tmp, STATE_FILE)
    except OSError:
        pass


def set_friday_mode(enabled: bool) -> None:
    FRIDAY_MODE['enabled'] = enabled
    save_state()
    matrix_print('', delay=0)
    if enabled:
        enable_ansi()
        matrix_print('  F.R.I.D.A.Y. // ПРОТОКОЛЫ РАЗБЛОКИРОВАНЫ', delay=0.004)
        matrix_print('  Режим «Пятница тринадцать» активен. Слушаю, босс.', delay=0.004)
    else:
        matrix_print('  [Джарвис] Режим «Пятница» отключён. Возвращаюсь к работе.', delay=0.003)
    matrix_print('', delay=0)


def barn_door_excluded_roots() -> list[Path]:
    """Папки, которые протокол НЕ должен трогать.

    Важно: если запущен скопированный на Рабочий стол client.py, APP_DIR равен
    самому Столу. Исключать его целиком нельзя — иначе протокол пропустит все
    недавние файлы на Столе.
    """
    home = Path(os.environ.get('USERPROFILE') or Path.home()).resolve()
    user_roots = {home}
    for name in ('Desktop', 'Downloads', 'Documents', 'Pictures', 'Music', 'Videos', 'OneDrive'):
        user_roots.add((home / name).resolve())
    onedrive = os.environ.get('OneDrive', '').strip()
    if onedrive:
        user_roots.add(Path(onedrive).resolve())

    roots = [DATA_DIR.resolve()]
    app = APP_DIR.resolve()
    if app not in user_roots:
        roots.append(app)

    project = Path(
        os.environ.get('JARVIS_PROJECT_DIR') or home / 'Desktop' / 'voice-assistant'
    )
    if project.is_dir():
        roots.append(project.resolve())

    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def barn_door_roots() -> list[Path]:
    """Папки, в которых протокол ищет «недавние файлы»."""
    raw = os.environ.get('JARVIS_BARN_DOOR_DIRS', '').strip()
    if raw:
        candidates = [Path(part.strip()) for part in raw.split(';') if part.strip()]
    else:
        # По умолчанию сканируем весь профиль пользователя, а не только три папки.
        candidates = [Path(os.environ.get('USERPROFILE') or Path.home())]
    return [path for path in candidates if path.is_dir()]


def barn_door_keep_names() -> set[str]:
    raw = os.environ.get('JARVIS_BARN_DOOR_KEEP', '')
    extra = {part.strip().lower() for part in raw.split(';') if part.strip()}
    return BARN_DOOR_KEEP_NAMES | extra


def collect_session_files(since: float, max_files: int | None = None,
                          max_depth: int | None = None) -> list[Path]:
    def env_int(name: str, default: int, minimum: int) -> int:
        try:
            return max(minimum, int(os.environ.get(name, '') or default))
        except ValueError:
            return default

    max_files = env_int('JARVIS_BARN_DOOR_MAX_FILES',
                        2000 if max_files is None else max_files, 1)
    max_depth = env_int('JARVIS_BARN_DOOR_MAX_DEPTH',
                        6 if max_depth is None else max_depth, 0)
    scan_seconds = env_int('JARVIS_BARN_DOOR_SCAN_SECONDS', 20, 1)

    excluded_roots = barn_door_excluded_roots()
    keep_names = barn_door_keep_names()
    found: dict[str, Path] = {}
    deadline = time.monotonic() + scan_seconds

    def is_excluded(path: Path) -> bool:
        try:
            resolved = path.resolve()
        except OSError:
            return True
        return any(resolved == root or root in resolved.parents for root in excluded_roots)

    def walk(directory: Path, depth: int) -> None:
        if len(found) >= max_files or time.monotonic() > deadline:
            return
        subdirs = []
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    if len(found) >= max_files or time.monotonic() > deadline:
                        return
                    try:
                        if _is_hidden_or_system(entry):
                            continue
                        if entry.is_file(follow_symlinks=False):
                            if entry.name.lower() in keep_names:
                                continue
                            if entry.stat(follow_symlinks=False).st_mtime >= since:
                                found[entry.path.lower()] = Path(entry.path)
                        elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                            if entry.name.lower() in BARN_DOOR_SKIP_DIR_NAMES:
                                continue
                            path = Path(entry.path)
                            if is_excluded(path):
                                continue
                            subdirs.append(path)
                    except OSError:
                        continue
        except OSError:
            return
        for sub in subdirs:
            walk(sub, depth + 1)

    for root in barn_door_roots():
        if not is_excluded(root):
            walk(root, 0)
    return sorted(found.values(), key=_safe_mtime, reverse=True)


def _safe_mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def format_size(size: float) -> str:
    units = ('B', 'KB', 'MB', 'GB') if LANG == 'en' else ('Б', 'КБ', 'МБ', 'ГБ')
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f'{size:.1f} {unit}'
        size /= 1024
    return f'{size:.1f} {units[-1]}'


def delete_files(paths: list[Path], mode: str = 'recycle') -> tuple[int, int, list[str]]:
    """Удаляет файлы через PowerShell. mode: recycle (корзина) или delete (навсегда).

    Возвращает (удалено, ошибок, описания ошибок).
    """
    if not paths:
        return 0, 0, []
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        list_file = DATA_DIR / 'barn_door_list.txt'
        list_file.write_text('\n'.join(str(path) for path in paths), encoding='utf-8')
    except OSError as exc:
        matrix_print(f'[Ошибка] Не удалось подготовить список файлов: {exc}', delay=0.003)
        return 0, len(paths), [f'список файлов: {exc}']

    os.environ['JARVIS_DELETE_LIST'] = str(list_file)
    if mode == 'delete':
        action = '[IO.File]::Delete($p)'
    else:
        action = (
            "[Microsoft.VisualBasic.FileIO.FileSystem]::"
            "DeleteFile($p,'OnlyErrorDialogs','SendToRecycleBin')"
        )

    script = (
        "$ErrorActionPreference='Continue'; "
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName Microsoft.VisualBasic; "
        "foreach ($p in (Get-Content -LiteralPath $env:JARVIS_DELETE_LIST -Encoding UTF8)) { "
        "if (Test-Path -LiteralPath $p -PathType Leaf) { "
        'try { ' + action + '; "OK`t$p" } '
        'catch { "ERR`t$p`t$($_.Exception.Message)" } '
        '} }'
    )
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        result = subprocess.run(
            ['powershell', '-NoProfile', '-NonInteractive', '-Command', script],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=300, creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        matrix_print(f'[Ошибка] Не удалось удалить файлы: {exc}', delay=0.003)
        return 0, len(paths), [f'PowerShell: {exc}']

    deleted = 0
    errors: list[str] = []
    for line in result.stdout.splitlines():
        if line.startswith('OK\t'):
            deleted += 1
        elif line.startswith('ERR\t'):
            parts = line.split('\t')
            errors.append(parts[1] if len(parts) > 1 else line)
    if errors:
        matrix_print(f'[Внимание] Не удалось удалить {len(errors)} файл(ов):', delay=0.003)
        for item in errors[:5]:
            matrix_print(f'    - {item}', delay=0.001)
    return deleted, len(errors), errors


def write_audit(lines: list[str]) -> None:
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with (DATA_DIR / 'barn_door.log').open('a', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
    except OSError:
        pass


def schedule_shutdown(delay: int = 30) -> bool:
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    try:
        result = subprocess.run(
            ['shutdown', '/s', '/t', str(delay),
             '/c', 'Протокол "Амбарная дверь" выполнен.'],
            capture_output=True, text=True, encoding='cp866', errors='ignore',
            timeout=30, creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def ask_typed_confirmation() -> bool:
    """Подтверждение с клавиатуры (текстовый режим)."""
    matrix_print(f'Введите слово «{barn_door_word()}» (пустая строка — отмена):', delay=0.003)
    try:
        answer = input('> ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    return is_barn_door_confirmation(answer)


def confirm_barn_door() -> bool:
    """Голосом — в голосовом режиме, с клавиатуры — в текстовом."""
    if not RUNTIME.get('voice_mode'):
        return ask_typed_confirmation()

    matrix_print(f'Скажите «{barn_door_word()}» (две попытки по 3 секунды).', delay=0.003)
    for attempt in range(2):
        text = listen_voice_command(
            seconds=3.0,
            prompt=f'Подтверждение: скажите «{barn_door_word()}» (3 сек)...',
        )
        if text:
            matrix_print(f'[Распознано] {text}', delay=0.003)
        if text and is_barn_door_confirmation(text):
            return True
        if text and is_barn_door_cancel(text):
            return False
        if attempt == 0:
            matrix_print('[Пятница] Не расслышала подтверждение. Повторите.', delay=0.003)

    matrix_print(
        f'[Подсказка] Запустите с --text и наберите «{barn_door_word()}» '
        'или с --yes (без подтверждения).',
        delay=0.003,
    )
    return False


def barn_door_protocol(since: float | None = None, dry_run: bool = False,
                       assume_yes: bool = False) -> bool:
    since = SESSION_START if since is None else since
    mode = os.environ.get('JARVIS_BARN_DOOR_MODE', 'recycle').strip().lower()
    if mode not in {'recycle', 'delete'}:
        mode = 'recycle'

    matrix_print('', delay=0)
    matrix_print('  ПРОТОКОЛ «АМБАРНАЯ ДВЕРЬ»', delay=0.004)
    scope = 'указанные папки' if os.environ.get(
        'JARVIS_BARN_DOOR_DIRS', ''
    ).strip() else 'профиль пользователя'
    matrix_print(f'  Сканирую {scope} и стираю файлы текущей сессии.', delay=0.003)
    matrix_print('  Затем выключаю ПК.', delay=0.003)

    files = collect_session_files(since)
    total_size = 0.0
    for path in files:
        try:
            total_size += path.stat().st_size
        except OSError:
            pass

    if files:
        matrix_print(f'[Джарвис] Найдено файлов: {len(files)} ({format_size(total_size)}).', delay=0.003)
        for path in files[:40]:
            matrix_print(f'    - {path}', delay=0.001)
        if len(files) > 40:
            matrix_print(f'    ... и ещё {len(files) - 40}', delay=0.001)
    else:
        matrix_print('[Джарвис] Недавних файлов не найдено — стирать нечего.', delay=0.003)

    if dry_run:
        matrix_print(
            f'[Тест] Режим проверки: удаление ({mode}) и выключение ПК пропущены.',
            delay=0.003,
        )
        return True

    if not assume_yes and not confirm_barn_door():
        matrix_print('[Джарвис] Протокол отменён. Ничего не тронуто.', delay=0.003)
        return False

    deleted, failed, errors = delete_files(files, mode)
    matrix_print(
        f'[Джарвис] Удалено файлов: {deleted}. Ошибок: {failed}. Режим: {mode}.',
        delay=0.003,
    )
    write_audit([
        f'{time.strftime("%Y-%m-%d %H:%M:%S")} barn_door start={int(since)}',
        f'  mode={mode} deleted={deleted} failed={failed} total={len(files)}',
        *[f'  file: {path}' for path in files[:200]],
        *[f'  error: {item}' for item in errors[:50]],
    ])

    shutdown_enabled = os.environ.get('JARVIS_BARN_DOOR_SHUTDOWN', '1').strip().lower() not in {
        '0', 'false', 'no', 'off',
    }
    if not shutdown_enabled:
        matrix_print('[Тест] Выключение ПК отключено (JARVIS_BARN_DOOR_SHUTDOWN=0).', delay=0.003)
        return True

    try:
        delay = int(os.environ.get('JARVIS_BARN_DOOR_SHUTDOWN_DELAY', '30') or 30)
    except ValueError:
        delay = 30
    delay = max(0, min(delay, 3600))
    if schedule_shutdown(delay):
        matrix_print(
            f'[Джарвис] Питание будет отключено через {delay} с. '
            f'Отмена: shutdown /a',
            delay=0.003,
        )
    else:
        matrix_print('[Ошибка] Не удалось запланировать выключение ПК.', delay=0.003)
    return True


# --------------------------------------------------------------------------
# Выполнение команд
# --------------------------------------------------------------------------

def execute_system_command(command: dict, index: AppIndex | None = None) -> str:
    global LANG
    action = str(command.get('action', 'unknown')).lower()
    targets = command.get('targets') or []
    if not isinstance(targets, list):
        targets = [targets]
    if command.get('target'):
        targets = [command['target']] + [t for t in targets if t != command['target']]
    targets = [str(t) for t in targets if str(t).strip()]
    filename = command.get('filename')

    if action == 'setup':
        if RUNTIME.get('voice_mode'):
            matrix_print(
                'Настройки доступны в текстовом режиме: python client.py --text --setup',
                delay=0,
            )
            return 'ok'
        interactive_setup()
        return 'ok'

    if action == 'set_language':
        code = language_code(command.get('language'))
        if not code:
            matrix_print(h('Supported languages: en and ru',
                           'Поддерживаются en и ru'), delay=0)
            return 'ok'
        update_env_file({'JARVIS_LANG': code})
        LANG = code
        matrix_print(f'{h("Language switched to", "Язык переключён на")} {code}', delay=0)
        return 'ok'

    if action == 'friday_mode':
        enabled = command.get('enabled', True)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() not in {'0', 'false', 'no', 'off', 'не надо'}
        set_friday_mode(bool(enabled))
        return 'ok'

    if action == 'barn_door':
        assume_yes = RUNTIME['barn_door_yes'] or os.environ.get(
            'JARVIS_BARN_DOOR_CONFIRM', '1'
        ).strip().lower() in {'0', 'false', 'no', 'off'}
        executed = barn_door_protocol(assume_yes=assume_yes)
        # Если протокол выполнен (запланировано выключение) — выходим.
        # При отмене подтверждения продолжаем слушать команды.
        return 'exit' if executed else 'ok'

    if action == 'open_app':
        if not targets:
            matrix_print('[Джарвис] Не понял, что открыть.', delay=0.003)
            return 'ok'
        for target in targets:
            find_and_launch_app(target, index)
        return 'ok'

    if action == 'close_app':
        if not targets:
            matrix_print('[Джарвис] Не понял, что закрыть.', delay=0.003)
            return 'ok'
        for target in targets:
            close_app(target, index)
        return 'ok'

    if action == 'read_file_and_open':
        if not filename:
            matrix_print('[Джарвис] Не понял, какой файл читать.', delay=0.003)
            return 'ok'
        success = native_read_and_search_file(str(filename))
        if success and targets:
            matrix_print(f'[Джарвис] Чтение завершено. Запускаю: {targets[0]}...', delay=0)
            find_and_launch_app(targets[0], index)
        return 'ok'

    if action == 'exit':
        matrix_print('[Джарвис] Завершаю работу. До связи.', delay=0.003)
        return 'exit'

    matrix_print(
        '[Джарвис] Не понял команду. Примеры:\n'
        '    «открой steam»\n'
        '    «закрой discord»\n'
        '    «прочитай список и открой notepad»\n'
        '    «выход»',
        delay=0.003,
    )
    return 'ok'


def handle_text(text: str, index: AppIndex | None = None) -> str:
    text = (text or '').strip()
    if not text:
        return 'ok'
    matrix_print(f'\n[Вы] {text}', delay=0.005)
    command = parse_command_locally(text)
    if command.get('action') == 'unknown' and not AI_DISABLED:
        command = ask_jarvis_brain(text)
    return execute_system_command(command, index)


# --------------------------------------------------------------------------
# Точка входа
# --------------------------------------------------------------------------

def show_apps(index: AppIndex, query: str) -> None:
    if not query:
        with index.lock:
            names = sorted(index.entries.values(), key=lambda item: item.name.lower())
        matrix_print(f'[Индекс] Всего приложений: {len(names)}', delay=0.003)
        for entry in names[:80]:
            print(f'  {entry.name:<32} {entry.kind:<8} {entry.target}')
        if len(names) > 80:
            matrix_print(f'  ... и ещё {len(names) - 80}', delay=0.001)
        return

    found = index.suggest(query, limit=10)
    matrix_print(f'[Поиск] «{query}» -> найдено: {len(found)}', delay=0.003)
    for entry in found:
        print(f'  {entry.name:<32} {entry.kind:<8} {entry.target}')


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=h('Jarvis-lite: voice control for Windows',
                      'Jarvis-lite: голосовое управление Windows')
    )
    parser.add_argument('--lang', choices=('en', 'ru'), default=LANG,
                        help=h('interface language: en (default) or ru',
                               'язык интерфейса: en (по умолчанию) или ru'))
    parser.add_argument('--setup', action='store_true',
                        help=h('interactive setup: language, API URL and key',
                               'интерактивная настройка: язык, адрес API и ключ'))
    parser.add_argument('--wake', action='store_true',
                        help=h('wake-word mode (default for voice input)',
                               'режим активации по имени (по умолчанию для голоса)'))
    parser.add_argument('--push-to-talk', action='store_true',
                        help=h('old fixed-length recording mode',
                               'старый режим записи фиксированной длительности'))
    parser.add_argument('--say', nargs='+', metavar='TEXT',
                        help=h('run a command without the microphone',
                               'выполнить команду без микрофона'))
    parser.add_argument('--text', action='store_true',
                        help=h('interactive text mode', 'интерактивный текстовый режим'))
    parser.add_argument('--apps', nargs='?', const='', metavar='QUERY',
                        help=h('search the app index', 'поиск по индексу приложений'))
    parser.add_argument('--rebuild-index', action='store_true',
                        help=h('rebuild the application index', 'пересобрать индекс приложений'))
    parser.add_argument('--seconds', type=float, default=RECORD_SECONDS,
                        help=h('recording length, seconds', 'длина записи, сек'))
    parser.add_argument('--cinema', action='store_true',
                        help=h('decorative matrix-style windows',
                               'декоративные окна в стиле матрицы'))
    parser.add_argument('--friday', action='store_true',
                        help=h('enable Friday mode at startup',
                               'сразу включить режим «Пятница»'))
    parser.add_argument('--barn-door', action='store_true',
                        help=h('run the Barn Door protocol',
                               'запустить протокол «Амбарная дверь»'))
    parser.add_argument('--barn-door-dry-run', action='store_true',
                        help=h('list what would be deleted, without deleting',
                               'показать, что будет удалено, без удаления'))
    parser.add_argument('--yes', action='store_true',
                        help=h('skip confirmation (dangerous)',
                               'без запроса подтверждения (опасно)'))
    parser.add_argument('--session-minutes', type=int, default=0,
                        help=h('look for files from the last N minutes',
                               'искать файлы за последние N минут'))
    return parser


def main(argv: list[str] | None = None) -> int:
    global LANG
    LANG = detect_lang(argv)  # чтобы help и первые сообщения были на нужном языке
    args = build_arg_parser().parse_args(argv)
    LANG = normalize_lang(args.lang)
    RUNTIME['barn_door_yes'] = args.yes
    RUNTIME['voice_mode'] = not (
        args.text or args.say or args.setup or args.apps is not None
    )
    load_state()

    if args.setup:
        interactive_setup()
        return 0

    if args.friday:
        set_friday_mode(True)

    if args.barn_door:
        since = time.time() - args.session_minutes * 60 if args.session_minutes else SESSION_START
        barn_door_protocol(since=since, dry_run=args.barn_door_dry_run, assume_yes=args.yes)
        return 0

    interactive = args.apps is None and not args.say
    load_or_build_index(APP_INDEX, rebuild=args.rebuild_index, background=interactive)

    if args.apps is not None:
        show_apps(APP_INDEX, args.apps)
        return 0

    if args.say:
        for text in args.say:
            if handle_text(text, APP_INDEX) == 'exit':
                break
        return 0

    if args.text:
        matrix_print('[Текстовый режим] Введите команду (пустая строка — выход).', delay=0.003)
        while True:
            try:
                line = input('> ')
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line.strip():
                break
            if handle_text(line, APP_INDEX) == 'exit':
                break
        return 0

    if args.cinema:
        open_decorative_terminals()

    matrix_print('=' * 58, delay=0)
    if FRIDAY_MODE['enabled']:
        matrix_print('   F . R . I . D . A . Y   |   режим «Пятница тринадцать»', delay=0.005)
        matrix_print('   доступ: индекс приложений, протоколы, ИИ', delay=0.005)
    else:
        matrix_print('   J A R V I S   |   голосовое управление Windows', delay=0.005)
        matrix_print('   источник: локальный индекс + ИИ (опционально)', delay=0.005)
    matrix_print('=' * 58, delay=0)
    if not API_KEY:
        matrix_print('[Инфо] API-ключ не задан: работают только оффлайн-команды.', delay=0.003)

    try:
        if args.wake or not args.push_to_talk:
            # Режим «Алисы»: слушаем имя, затем команду без фиксированной задержки.
            listen_wake_word_loop(APP_INDEX)
        else:
            while True:
                text = listen_voice_command(args.seconds)
                if not text:
                    continue
                if handle_text(text, APP_INDEX) == 'exit':
                    break
    except KeyboardInterrupt:
        matrix_print('\n[Джарвис] Остановлено пользователем.', delay=0)
    return 0


if __name__ == '__main__':
    sys.exit(main())
