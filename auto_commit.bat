@echo off
setlocal

echo Automatic staging, commits, and pushes are disabled for safety.
echo Review the current worktree before deciding what to commit.
echo.

git status --short
if errorlevel 1 exit /b %errorlevel%

echo.
echo When ready, stage only reviewed files with: git add -p
echo Then inspect with: git diff --cached
pause
