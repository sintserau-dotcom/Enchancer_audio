# Установка и запуск

## Требования

- Windows
- Python 3.11+
- установленный `tkinter`

## Установка зависимостей

Рекомендуемый способ:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Если PowerShell блокирует активацию:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

## Что ставится

Из [`requirements.txt`](../requirements.txt) устанавливаются:

- `librosa` для загрузки, ресемплинга и части DSP-операций
- `matplotlib` для графиков в интерфейсе
- `noisereduce` для шумоподавления
- `numpy` для численных операций
- `pedalboard` для аудиоэффектов
- `pygame-ce` для воспроизведения аудио в GUI
- `scipy` для фильтров и спектрального анализа
- `soundfile` для чтения и записи аудио
- `torch` и `torchaudio` для работы AI-моделей
- `demucs` для разделения на стемы

## Запуск приложения

Основной способ:

```powershell
python main.py
```

Скрипты-обёртки:

```powershell
.\start.ps1
```

```bat
run.bat
```

## Проверка окружения

Можно выполнить:

```powershell
python system_check.py
```

Команда покажет:

- версию Python;
- платформу;
- статус импорта зависимостей.

## Тесты

Для быстрой локальной проверки:

```powershell
python -m unittest tests.smoke_test
```

## Важные замечания

- При первом использовании Demucs модель может скачиваться автоматически.
- Папки `logs/`, `separated/`, `.tmp_tests/` и временные аудиофайлы не должны коммититься в репозиторий.
- Если у пользователя нет `tkinter`, GUI не запустится даже при установленных pip-зависимостях.
