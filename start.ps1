$ErrorActionPreference = "Stop"

$launcher = Join-Path $PSScriptRoot "run.bat"
& $launcher
exit $LASTEXITCODE
