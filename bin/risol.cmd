@echo off
rem RiSol launcher: runs the engine with the Python that has thermo / numpy / scipy (the SimData virtual environment).
rem Same arguments as "python -m risol":  risol --version | risol run MODEL.json --out RESULTS.json | risol check MODEL.json | risol selftest
rem The Python is taken from the RISOL_PYTHON environment variable, else from the line  RISOL_PYTHON=C:\path\to\python.exe  in risol.config (next to this file).
rem Works from any folder: relative file names in the arguments are relative to the folder you call it from. Exit code 9 = RiSol could not be started.
setlocal EnableExtensions
set "RISOL_BIN=%~dp0"
for %%I in ("%RISOL_BIN%..") do set "RISOL_ENGINE=%%~fI"
set "RISOL_PY=%RISOL_PYTHON%"
if defined RISOL_PY goto havepy
if not exist "%RISOL_BIN%risol.config" goto nopy
for /f "usebackq eol=# tokens=1* delims==" %%A in ("%RISOL_BIN%risol.config") do if /i "%%A"=="RISOL_PYTHON" set "RISOL_PY=%%B"
if defined RISOL_PY goto havepy
:nopy
echo risol: no Python is configured. Set the RISOL_PYTHON environment variable, or put the line RISOL_PYTHON=C:\path\to\python.exe in "%RISOL_BIN%risol.config". 1>&2
exit /b 9
:havepy
if exist "%RISOL_PY%" goto runit
echo risol: the configured Python was not found: %RISOL_PY% 1>&2
echo risol: fix RISOL_PYTHON or "%RISOL_BIN%risol.config" (it must point to a python.exe that has thermo, numpy and scipy). 1>&2
exit /b 9
:runit
set "PYTHONPATH=%RISOL_ENGINE%;%PYTHONPATH%"
"%RISOL_PY%" -P -m risol %*
exit /b %ERRORLEVEL%
