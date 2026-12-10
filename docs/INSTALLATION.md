# Установка и запуск

## Требования

- Windows;
- Python 3.11+ с `tkinter`;
- подключение к интернету для установки зависимостей и первоначальной загрузки модели Demucs.

## Установка

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

При первом разделении Demucs загрузит выбранную модель. Пакеты `torch` и `torchaudio` большие; установка может занять время. Если PowerShell блокирует активацию окружения:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

## Запуск

```powershell
python main.py
```

Альтернативные скрипты: `start.ps1` (PowerShell) и `run.bat` (`cmd`).

## Проверка окружения

```powershell
python system_check.py
```

Диагностика выводит версии Python/платформы и статус импорта зависимостей.

## Тесты

Локальный набор core-тестов использует отдельный ограниченный набор зависимостей:

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

Те же тесты запускаются GitHub Actions на Windows/Python 3.11.

## Примечания

- Для интерфейса требуется `tkinter`, который поставляется с обычной установкой Python для Windows.
- Восстановление и Demucs принимают mono/stereo. Для surround-файла сначала выполните явный downmix в стерео.
- LUFS/LRA не рассчитываются для слишком коротких клипов и файлов с неизвестной многоканальной раскладкой.
- Папки `logs/`, `separated/`, `.tmp_tests/` и временные аудиофайлы не следует коммитить.
