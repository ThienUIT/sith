@echo off
setlocal
cd /d "%~dp0"
where cl.exe > nul 2> nul
if errorlevel 1 (
  echo Run this script in an x64 Visual Studio Developer Command Prompt.
  exit /b 1
)
cl /nologo /O2 /fp:precise /LD coordinate_descent.c /link /OUT:coordinate_descent.dll
exit /b %errorlevel%
