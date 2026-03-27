# Структура проекта

## Корень проекта

- [`main.py`](../main.py) - точка входа GUI-приложения
- [`system_check.py`](../system_check.py) - запуск системной проверки зависимостей
- [`requirements.txt`](../requirements.txt) - список Python-зависимостей
- [`run.bat`](../run.bat) - запуск из `cmd`
- [`start.ps1`](../start.ps1) - запуск из PowerShell

## Папка `core/`

Основная аудиообработка:

- [`core/restorer.py`](../core/restorer.py) - восстановление и базовая цепочка эффектов
- [`core/analyzer.py`](../core/analyzer.py) - анализ трека и рекомендации
- [`core/realtime_eq.py`](../core/realtime_eq.py) - realtime preview для EQ/обработки
- [`core/separator.py`](../core/separator.py) - AI-разделение трека на стемы через Demucs
- [`core/antidetect.py`](../core/antidetect.py) - дополнительная постобработка

## Папка `shared/`

Общие утилиты:

- [`shared/audio_io.py`](../shared/audio_io.py) - чтение, запись, ресемплинг и информация об аудио
- [`shared/logging_utils.py`](../shared/logging_utils.py) - настройка логирования
- [`shared/system_check.py`](../shared/system_check.py) - отчёт по окружению и импорту модулей

## Папка `ui/`

Пользовательский интерфейс:

- [`ui/gui.py`](../ui/gui.py) - основное окно и логика вкладок
- [`ui/theme.py`](../ui/theme.py) - тема и стили интерфейса
- [`ui/tooltip.py`](../ui/tooltip.py) - всплывающие подсказки

## Папка `tests/`

- [`tests/smoke_test.py`](../tests/smoke_test.py) - минимальная smoke-проверка аудиоопераций и пайплайна

## Что не входит в репозиторий

Исключается через `.gitignore`:

- `__pycache__/`
- `logs/`
- `separated/`
- `.tmp_tests/`
- временные папки и экспортированные аудиофайлы

## Практический сценарий работы

1. Пользователь открывает аудиофайл в GUI.
2. Приложение читает данные через `shared/audio_io.py`.
3. По выбранному режиму вызывается один из модулей из `core/`.
4. Результат сохраняется на диск или показывается в интерфейсе.
5. Логи записываются в `logs/app.log`.
