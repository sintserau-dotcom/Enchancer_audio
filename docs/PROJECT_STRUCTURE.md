# Структура проекта

## Корень

- [`main.py`](../main.py) — запуск GUI;
- [`system_check.py`](../system_check.py) — CLI-проверка окружения;
- [`mcp_server.py`](../mcp_server.py) — необязательный MCP-сервер по stdio;
- [`requirements.txt`](../requirements.txt) — ограничения версий runtime-зависимостей;
- [`requirements-mcp.txt`](../requirements-mcp.txt) — зависимости MCP-сервера и DSP-восстановления без GUI, Demucs и Torch;
- [`requirements-test.txt`](../requirements-test.txt) — версии для core- и MCP-тестов;
- [`CHANGELOG.md`](../CHANGELOG.md) — заметки к релизам.
- [`.github/workflows/tests.yml`](../.github/workflows/tests.yml) — Windows CI.

## `core/`

- [`restorer.py`](../core/restorer.py) — восстановление и DSP-цепочка;
- [`denoise.py`](../core/denoise.py) — профиль шума по тихим участкам и стационарный спектральный гейт;
- [`analyzer.py`](../core/analyzer.py) — спектр, громкость и эвристические рекомендации;
- [`auto_master.py`](../core/auto_master.py) — gain-only LUFS-нормализация с 4× true-peak ceiling;
- [`mcp_tools.py`](../core/mcp_tools.py) — ограниченный локальный анализ, восстановление и мастеринг для MCP;
- [`mixer.py`](../core/mixer.py) — сведение стемов Demucs на 4/6 дорожек;
- [`realtime_eq.py`](../core/realtime_eq.py) — рендер EQ-превью;
- [`separator.py`](../core/separator.py) — AI-разделение через Demucs;
- [`antidetect.py`](../core/antidetect.py) — дополнительная постобработка аудио.

## `shared/`

- [`audio_io.py`](../shared/audio_io.py) — чтение, запись и информация об аудиофайлах;
- [`spectral.py`](../shared/spectral.py) — Welch-усреднение спектра;
- [`loudness.py`](../shared/loudness.py) — BS.1770 LUFS и EBU R 128 LRA;
- [`logging_utils.py`](../shared/logging_utils.py) — настройка логирования;
- [`system_check.py`](../shared/system_check.py) — диагностика зависимостей.

## `ui/`

- [`gui.py`](../ui/gui.py) — GUI и запуск фоновых задач;
- [`theme.py`](../ui/theme.py) — стили;
- [`tooltip.py`](../ui/tooltip.py) — подсказки.

## `tests/`

- [`test_smoke.py`](../tests/test_smoke.py) — roundtrip I/O и базовый pipeline;
- [`test_audio_metrics.py`](../tests/test_audio_metrics.py) — спектр, метрики, полные DSP-цепочки и микшер;
- [`test_auto_master.py`](../tests/test_auto_master.py) — LUFS-цели, true-peak safety и некорректные входы;
- [`test_gui_smoke.py`](../tests/test_gui_smoke.py) — сборка окна и вкладок в Windows CI;
- [`test_separator.py`](../tests/test_separator.py) — защита от неподдерживаемого surround;
- [`test_mcp_tools.py`](../tests/test_mcp_tools.py) — ограничения доступа, защита исходников, сквозная обработка и MCP-регистрация;
- [`test_denoise_and_balance.py`](../tests/test_denoise_and_balance.py) — снижение шумового порога без потери сигнала, тональный баланс и дизеринг.

Временные тестовые файлы, логи, стемы и экспорты исключены через [`.gitignore`](../.gitignore).
