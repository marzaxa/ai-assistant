#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
install.py — скрипт установки всех файлов проекта из репозитория.

Что делает:
  1. Проверяет версию Python (>= 3.9).
  2. Клонирует (или обновляет через git pull) репозиторий в целевую папку.
     Если запускать из уже скачанной копии репо — клонирование пропускается.
  3. Создаёт виртуальное окружение .venv внутри папки проекта.
  4. Ставит зависимости из requirements.txt (и дополнительные, если нужно).
  5. Проверяет наличие всех ключевых файлов проекта.
  6. Логирует каждый шаг в all_logs.txt (единый лог проекта).

Запуск:
  python install.py                          # установка в текущую папку (если это репо)
  python install.py --repo https://github.com/user/repo.git --dest ~/my-nn
  python install.py --no-venv                # ставить пакеты в системный Python

Кроссплатформенно: Linux / macOS / Windows.
"""

import argparse
import os
import shutil
import subprocess
import sys
import venv
from datetime import datetime
from pathlib import Path

# ------------------------------------------------------------------ лог
LOG_FILE = "all_logs.txt"


def log(msg: str, also_print: bool = True) -> None:
    """Пишет строку с таймстампом в единый лог all_logs.txt."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [INSTALL] {msg}"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if also_print:
        print(line)


def run(cmd: list, cwd: Path | None = None) -> int:
    """Выполняет команду, возвращает код возврата; вывод — в консоль и лог."""
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if proc.returncode != 0:
        log(f"команда завершилась с кодом {proc.returncode}")
    return proc.returncode


# ------------------------------------------------------------------ шаги
KEY_FILES = [
    "tiny_nn.py",      # базовая сеть (XOR)
    "chat_nn.py",      # чат-сеть
    "code_nn.py",      # кодящая сеть
    "nn_cache.py",     # кэш ответов
    "nn_server.py",    # сервер с белым списком устройств
    "client.py",       # клиент
    "requirements.txt",
    "start.bat",
    "README.md",
]


def check_python() -> None:
    if sys.version_info < (3, 9):
        log(f"нужен Python >= 3.9, найден {sys.version.split()[0]}")
        sys.exit(1)
    log(f"Python OK: {sys.version.split()[0]} ({sys.executable})")


def get_repo_dir(dest: Path, repo_url: str | None) -> Path:
    """Определяет/создаёт папку проекта: существующий репо или git clone."""
    # Если рядом уже лежит nn_server.py — работаем в текущем репо
    if (Path.cwd() / "nn_server.py").exists():
        log("текущая папка уже содержит файлы проекта — клонирование не требуется")
        return Path.cwd()

    if not repo_url:
        log("ошибка: файлы проекта не найдены и --repo не указан")
        sys.exit(1)

    dest.mkdir(parents=True, exist_ok=True)
    target = dest / Path(repo_url.rstrip("/")).stem.replace(".git", "")

    if (target / ".git").exists():
        log(f"репозиторий уже клонирован в {target} — обновляю (git pull)")
        run(["git", "-C", str(target), "pull", "--ff-only"])
    else:
        log(f"клонирую {repo_url} -> {target}")
        if run(["git", "clone", repo_url, str(target)]) != 0:
            sys.exit(1)
    return target


def make_venv(project_dir: Path, use_venv: bool) -> Path:
    """Создаёт .venv и возвращает путь к python внутри него (или системный)."""
    if not use_venv:
        log("виртуальное окружение пропущено (--no-venv), ставлю в системный Python")
        return Path(sys.executable)

    venv_dir = project_dir / ".venv"
    if not venv_dir.exists():
        log(f"создаю виртуальное окружение {venv_dir}")
        venv.EnvBuilder(with_pip=True, clear=False).create(str(venv_dir))
    else:
        log(f"виртуальное окружение уже существует: {venv_dir}")

    py = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        log(f"python в venv не найден: {py}")
        sys.exit(1)
    log(f"venv python: {py}")
    return py


def install_requirements(py: Path, project_dir: Path) -> None:
    req = project_dir / "requirements.txt"
    if not req.exists():
        log(f"{req} не найден — пропускаю установку зависимостей")
        return
    log("устанавливаю зависимости из requirements.txt")
    cmd = [str(py), "-m", "pip", "install", "--upgrade", "-r", str(req)]
    if run(cmd) != 0:
        log("pip install завершился с ошибкой — проверьте интернет/антивирус")
        sys.exit(1)


def verify_files(project_dir: Path) -> None:
    log("--- проверка целостности файлов проекта ---")
    missing = []
    for name in KEY_FILES:
        p = project_dir / name
        status = "OK" if p.exists() else "ОТСУТСТВУЕТ"
        size = f"{p.stat().st_size} байт" if p.exists() else "-"
        log(f"  {name:<20} [{status}] {size}")
        if not p.exists():
            missing.append(name)
    if missing:
        log(f"внимание: не хватает файлов: {', '.join(missing)}")
    else:
        log("все ключевые файлы на месте ✔")


def write_launcher(project_dir: Path, py: Path) -> None:
    """Создаёт простой шорткат для запуска сервера."""
    if os.name == "nt":
        bat = project_dir / "run_server.bat"
        bat.write_text(
            "@echo off\r\nchcp 65001 >nul\r\ncd /d \"%~dp0\"\r\n"
            f"\"{py}\" nn_server.py serve\r\nif errorlevel 1 pause\r\n",
            encoding="utf-8",
        )
        log(f"создан запускальник: {bat}")
    else:
        sh = project_dir / "run_server.sh"
        sh.write_text(
            "#!/usr/bin/env bash\n"
            f'exec "{py}" "$(dirname "$0")/nn_server.py" serve\n',
            encoding="utf-8",
        )
        sh.chmod(0o755)
        log(f"создан запускальник: {sh}")


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description="Установка проекта нейросети из репозитория")
    ap.add_argument("--repo", help="URL git-репозитория (если файлов ещё нет локально)")
    ap.add_argument("--dest", default=".", help="куда клонировать (по умолчанию текущая папка)")
    ap.add_argument("--no-venv", action="store_true", help="не создавать виртуальное окружение")
    args = ap.parse_args()

    log("=" * 60)
    log(f"начало установки | ОС: {sys.platform} | cwd: {Path.cwd()}")

    check_python()
    project_dir = get_repo_dir(Path(args.dest).expanduser().resolve(), args.repo)
    os.chdir(project_dir)
    global LOG_FILE  # теперь лог пишется в папку проекта
    LOG_FILE = str(project_dir / "all_logs.txt")
    log(f"папка проекта: {project_dir}")

    py = make_venv(project_dir, use_venv=not args.no_venv)
    install_requirements(py, project_dir)
    verify_files(project_dir)
    write_launcher(project_dir, py)

    log("установка завершена успешно ✔")
    log("запуск сервера:  python nn_server.py serve")
    log("регистрация устройства:  python nn_server.py register phone-andrey")


if __name__ == "__main__":
    main()
