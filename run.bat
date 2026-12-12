@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 goto :working_dir_error

set "ROOT=%~dp0"
set "VENV_DIR=%ROOT%.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "PYTHON_LAUNCHER="
set "PYTHON_FOUND="

rem Prefer the Python launcher, then fall back to python.exe on PATH.
where py >nul 2>&1
if not errorlevel 1 (
    py -3 -c "import sys; assert sys.version_info.major > 3 or sys.version_info.major == 3 and sys.version_info.minor >= 11" >nul 2>&1
    if not errorlevel 1 (
        set "PYTHON_FOUND=1"
        py -3 -c "import tkinter; tkinter.Tcl()" >nul 2>&1
        if not errorlevel 1 set "PYTHON_LAUNCHER=py -3"
    )
)
if not defined PYTHON_LAUNCHER (
    where python >nul 2>&1
    if not errorlevel 1 (
        python -c "import sys; assert sys.version_info.major > 3 or sys.version_info.major == 3 and sys.version_info.minor >= 11" >nul 2>&1
        if not errorlevel 1 (
            set "PYTHON_FOUND=1"
            python -c "import tkinter; tkinter.Tcl()" >nul 2>&1
            if not errorlevel 1 set "PYTHON_LAUNCHER=python"
        )
    )
)
if not defined PYTHON_LAUNCHER (
    if defined PYTHON_FOUND goto :tkinter_missing
    goto :python_missing
)

rem tkinter ships with the Windows Python installer, not with pip requirements.

if not exist "%VENV_PY%" (
    echo Creating the local Python environment...
    call %PYTHON_LAUNCHER% -m venv "%VENV_DIR%"
    if errorlevel 1 goto :venv_error
    echo Updating pip...
    "%VENV_PY%" -m pip install --disable-pip-version-check --upgrade pip
    if errorlevel 1 goto :pip_error
)

"%VENV_PY%" -c "import sys; assert sys.version_info.major > 3 or sys.version_info.major == 3 and sys.version_info.minor >= 11" >nul 2>&1
if errorlevel 1 goto :venv_python_error
"%VENV_PY%" -c "import tkinter; tkinter.Tcl()" >nul 2>&1
if errorlevel 1 goto :tkinter_missing

echo.
echo Installing or checking application dependencies.
echo The first install may take a while; PyTorch and AI packages are large.
"%VENV_PY%" -m pip install --disable-pip-version-check -r "%ROOT%requirements.txt"
if errorlevel 1 goto :pip_error

rem Extras are optional: drag-and-drop must never stop the app from starting.
echo.
echo Installing optional extras.
"%VENV_PY%" -m pip install --disable-pip-version-check -r "%ROOT%requirements-extras.txt"
if errorlevel 1 goto :extras_warning
goto :launch

:extras_warning
echo.
echo Optional extras were not installed. The app will start without them;
echo dragging files onto the window will be unavailable until they install.

:launch

echo.
echo Starting Audio Restorer + AI...
"%VENV_PY%" "%ROOT%main.py"
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" (
    echo.
    echo The application closed with an error. Review the message above.
    pause
)
exit /b %APP_EXIT%

:python_missing
echo Python 3.11 or newer was not found.
echo Install Python for Windows, enable the Python launcher or Add Python to PATH,
echo and include the Tcl/Tk and IDLE feature. Then run this file again.
echo https://www.python.org/downloads/windows/
pause
exit /b 2

:tkinter_missing
echo tkinter is missing from this Python installation.
echo Modify or reinstall Python and include the Tcl/Tk and IDLE feature.
echo The launcher cannot install tkinter with pip.
pause
exit /b 3

:venv_error
echo Could not create the .venv environment. Check Python permissions and free disk space.
pause
exit /b 4

:venv_python_error
echo The existing .venv uses an unsupported or broken Python installation.
echo Remove the .venv folder and run this file again after installing Python 3.11 or newer.
pause
exit /b 5

:pip_error
echo Dependency installation failed. Check the internet connection and available disk space,
echo then run this file again.
pause
exit /b 6

:working_dir_error
echo Could not open the application folder.
pause
exit /b 7
