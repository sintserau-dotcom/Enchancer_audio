# Установка и запуск

## Требования

- Windows;
- Python 3.11+;
- компонент `Tcl/Tk` в установке Python (он нужен `tkinter` для GUI);
- интернет и несколько гигабайт свободного места для установки зависимостей.

`run.bat` автоматизирует настройку виртуального окружения и Python-пакетов, но не устанавливает сам Python и системный `Tcl/Tk`.

## Автоматическая установка и запуск

1. Установите Python 3.11+ с [python.org](https://www.python.org/downloads/windows/). В установщике включите Python Launcher/`Add Python to PATH` и компонент `Tcl/Tk and IDLE`.
2. Распакуйте или клонируйте проект.
3. **После этого достаточно запустить `run.bat` двойным щелчком** — вводить команды и вручную активировать `.venv` не нужно. В PowerShell можно запустить `start.ps1`; он вызывает тот же сценарий.

При первом запуске скрипт создаст `.venv`, обновит `pip`, установит пакеты из `requirements.txt` и откроет приложение. При последующих запусках он проверит/доустановит зависимости перед запуском. Установка `torch` и связанных AI-пакетов может занять несколько минут и загрузить несколько гигабайт данных. При первом разделении стемов Demucs дополнительно скачает модель.

Если Python не найден или в нём нет `tkinter`, скрипт покажет сообщение и остановится: эти системные компоненты нельзя установить командой `pip`.

## Ручная установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Если PowerShell блокирует активацию окружения:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

## Проверка окружения

```powershell
.\.venv\Scripts\python.exe system_check.py
```

Диагностика выводит версии Python/платформы и статус импорта зависимостей.

## Тесты

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

GitHub Actions запускает эти проверки на Windows/Python 3.11.

## Примечания

- Для интерфейса требуется `tkinter`, который поставляется с компонентом `Tcl/Tk and IDLE` установщика Python для Windows.
- Восстановление и Demucs принимают mono/stereo. Для surround-файла сначала выполните явный downmix в стерео.
- LUFS/LRA не рассчитываются для слишком коротких клипов и файлов с неизвестной многоканальной раскладкой.
- Папки `logs/`, `separated/`, `.tmp_tests/` и временные аудиофайлы не следует коммитить.
