# Структура проекта

## Корень

- [`main.py`](../main.py) — запуск GUI;
- [`system_check.py`](../system_check.py) — CLI-проверка окружения;
- [`mcp_server.py`](../mcp_server.py) — необязательный MCP-сервер по stdio;
- [`run.bat`](../run.bat) и [`start.ps1`](../start.ps1) — установка зависимостей и запуск GUI;
- [`requirements.txt`](../requirements.txt) — ограничения версий обязательных runtime-зависимостей;
- [`requirements-extras.txt`](../requirements-extras.txt) — необязательные пакеты (перетаскивание файлов); их сбой не мешает запуску;
- [`requirements-mcp.txt`](../requirements-mcp.txt) — зависимости MCP-сервера и DSP-восстановления без GUI, Demucs и Torch;
- [`requirements-test.txt`](../requirements-test.txt) — версии для core- и MCP-тестов;
- [`CHANGELOG.md`](../CHANGELOG.md) — заметки к релизам;
- [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) — Windows CI: `compileall`, `ruff check --select F,E9`, тесты.

## `app/`

- [`settings.py`](../app/settings.py) — чтение и атомарная запись `settings.json`, санитайзер значений и список недавних файлов;
- [`presets.py`](../app/presets.py) — пресеты «Восстановления» и «Улучшения» с описаниями;
- [`dpi.py`](../app/dpi.py) — DPI-awareness для Windows и подстройка масштаба Tk.

## `core/`

- [`restorer.py`](../core/restorer.py) — восстановление и DSP-цепочка, `noise_report` о применённом шумоподавлении;
- [`denoise.py`](../core/denoise.py) — профиль шума по тихим участкам и мягкий спектральный гейт (собственная реализация на `numpy`, без `noisereduce`): `NoiseProfile` (хранит отдельные кадры тихих участков), `estimate_noise_profile`, `reduce_noise`, «плоскость» спектра в полосе 300–6000 Гц;
- [`cancel.py`](../core/cancel.py) — кооперативная отмена долгих задач (`CancelToken`, `Cancelled`), используется разделением стемов;
- [`antidetect_settings.py`](../core/antidetect_settings.py) — чистая сборка настроек постобработки из виджетов: отображение имён, полный набор ключей, ограничение значений;
- [`noise_estimate.py`](../core/noise_estimate.py) — две независимые оценки шумового пола: по паузам и по нетональной части звучащего материала; согласие оценок как мера доверия;
- [`room.py`](../core/room.py) — измерение комнаты по эху (`measure_room`: RT60 по полосам, согласие полос как мера уверенности) и сокращение хвоста (`reduce_reverb`), которое запускается только на подтверждённом измерении;
- [`confidence.py`](../core/confidence.py) — карта уверенности: независимые проверки (паузы, устойчивость тона, постоянство между паузой и речью) дают по каждой ячейке вердикт «шум / материал / неизвестно», который можно посмотреть и которым можно ограничить гейт;
- [`limiter.py`](../core/limiter.py) — прозрачный пиковый лимитер `peak_limit`: общая для каналов огибающая, материал ниже порога проходит с усилением 1.0 (замена `pedalboard.Limiter`, который поднимал уровень до порога);
- [`analyzer.py`](../core/analyzer.py) — спектр, громкость и эвристические рекомендации;
- [`auto_master.py`](../core/auto_master.py) — gain-only LUFS-нормализация с 4× true-peak ceiling;
- [`mcp_tools.py`](../core/mcp_tools.py) — ограниченный локальный анализ, восстановление и мастеринг для MCP;
- [`mixer.py`](../core/mixer.py) — сведение стемов Demucs на 4/6 дорожек, возвращает `(audio, sr, headroom_db)`;
- [`realtime_eq.py`](../core/realtime_eq.py) — рендер живого превью той же цепочкой, что и экспорт: шумоподавление, гейт, сибилянты, EQ, компрессор, gain, reverb, лимитер;
- [`separator.py`](../core/separator.py) — AI-разделение через Demucs;
- [`antidetect.py`](../core/antidetect.py) — постобработка (антидетект): ресемплинг, pitch/tempo, окраска, room tone, dither.

## `shared/`

- [`audio_io.py`](../shared/audio_io.py) — чтение (включая `duration=` без декодирования всего файла), запись с TPDF-дизерингом, проверка `NaN`/`inf` и информация об аудиофайлах;
- [`spectral.py`](../shared/spectral.py) — Welch-усреднение спектра;
- [`loudness.py`](../shared/loudness.py) — BS.1770 LUFS и EBU R 128 LRA;
- [`logging_utils.py`](../shared/logging_utils.py) — настройка логирования;
- [`system_check.py`](../shared/system_check.py) — диагностика зависимостей.

## `ui/`

- [`gui.py`](../ui/gui.py) — GUI и запуск фоновых задач;
- [`theme.py`](../ui/theme.py) — стили;
- [`tooltip.py`](../ui/tooltip.py) — подсказки;
- [`menubar.py`](../ui/menubar.py) — меню и горячие клавиши;
- [`dnd.py`](../ui/dnd.py) — необязательное перетаскивание файлов (tkinterdnd2).

## `tests/`

- [`test_smoke.py`](../tests/test_smoke.py) — roundtrip I/O и базовый pipeline;
- [`test_audio_metrics.py`](../tests/test_audio_metrics.py) — спектр, метрики, полные DSP-цепочки и микшер;
- [`test_auto_master.py`](../tests/test_auto_master.py) — LUFS-цели, true-peak safety и некорректные входы;
- [`test_gui_smoke.py`](../tests/test_gui_smoke.py) — сборка окна и вкладок в Windows CI;
- [`test_separator.py`](../tests/test_separator.py) — защита от неподдерживаемого surround;
- [`test_mcp_tools.py`](../tests/test_mcp_tools.py) — ограничения доступа, защита исходников, сквозная обработка и MCP-регистрация;
- [`test_antidetect_settings.py`](../tests/test_antidetect_settings.py) — соответствие имён виджетов ключам процессора, полнота словаря, ограничения диапазонов;
- [`test_noise_estimate.py`](../tests/test_noise_estimate.py) — оценка следует за реальным шумом, согласие на обычном материале, громкий шум не выдаётся за измерение;
- [`test_room.py`](../tests/test_room.py) — RT60 против известного импульсного отклика, согласие полос, отказ на сухой записи, укорочение хвоста, сохранность прямого звука;
- [`test_confidence_map.py`](../tests/test_confidence_map.py) — карта уверенности, её классы и вердикты, ограничение гейта маской, защита тихого устойчивого тона в паузах;
- [`test_denoise_and_balance.py`](../tests/test_denoise_and_balance.py) — снижение шумового порога без потери сигнала, мягкость гейта, монотонность ползунка силы, тональный баланс и дизеринг;
- [`test_limiter_and_preview.py`](../tests/test_limiter_and_preview.py) — прозрачность лимитера, сохранение стереообраза, независимость гейта от частоты дискретизации и совпадение превью с экспортом;
- [`test_ui_fixes.py`](../tests/test_ui_fixes.py) — нейтральная оценка громкости, единый фильтр диалогов, сообщение для `.m4a` и подбор размера окна;
- [`test_cancel_and_dnd.py`](../tests/test_cancel_and_dnd.py) — отмена разделения, очистка недописанных стемов, разбор путей при перетаскивании и зум графиков;
- [`test_settings_and_presets.py`](../tests/test_settings_and_presets.py) — сохранение и восстановление настроек, устойчивость к повреждённому файлу, диапазоны пресетов, горячие клавиши и DPI.

Всего 285 тестов, два GUI-теста пропускаются вне Windows. Временные тестовые файлы, логи, стемы и экспорты исключены через [`.gitignore`](../.gitignore).

## Android

- [`android/`](../android/) — приложение для телефона. Перенесённые на Kotlin измерения (`Room.kt`, `Limiter.kt`, `Resampler.kt`, `Fft.kt`), чтение и запись WAV, экран из трёх кнопок;
- [`android/reference/`](../android/reference/) — Python-эталон: детерминированные сигналы и генератор `reference.json`, с которым сверяется Kotlin;
- [`android/app/src/test/resources/reference.json`](../android/app/src/test/resources/reference.json) — создаётся скриптом, руками не правится; CI падает, если файл устарел.

Подробности, ограничения и сборка — [`docs/ANDROID.md`](./ANDROID.md).
