# Audio App Full

Desktop Python application for audio restoration and AI stem separation.

## Features

- Audio restoration and cleanup
- AI stem separation with Demucs
- Realtime EQ and basic processing
- Track analysis tools
- Tkinter desktop UI

## Requirements

- Python 3.11+
- `tkinter`
- Dependencies from `requirements.txt`

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

Or use:

```powershell
.\start.ps1
```

On Windows CMD:

```bat
run.bat
```

## Notes

- Demucs models are downloaded automatically on first use.
- Output stems and logs are intentionally excluded from git.
