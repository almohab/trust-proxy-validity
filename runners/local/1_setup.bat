@echo off
REM Step 1 (once): make a private Python environment "tpv" and unpack the frozen code (v1.3.1).
REM Double-click it, or run it inside "Anaconda Prompt" from this folder.
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3") else (if exist "%ProgramData%\anaconda3\Scripts\activate.bat" call "%ProgramData%\anaconda3\Scripts\activate.bat" "%ProgramData%\anaconda3")
call conda create -y -n tpv python=3.13
if errorlevel 1 goto fail
call conda activate tpv
if errorlevel 1 goto fail
if exist code rmdir /s /q code
powershell -NoProfile -Command "Expand-Archive -Force 'tpv-stage6-v1.3.1.zip' 'code'"
if not exist code\tpv-stage6\src\tpv\unseal.py goto fail
python -m pip install -r code\tpv-stage6\requirements-local.txt
if errorlevel 1 goto fail
echo.
echo SETUP OK
goto end
:fail
echo.
echo SETUP FAILED - copy the red/last lines of this window into the chat.
:end
pause
