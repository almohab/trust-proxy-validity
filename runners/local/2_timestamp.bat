@echo off
REM Step 2: private RFC 3161 timestamp of the freeze digest.
REM Only the SHA-256 hash of FREEZE_DIGEST.txt (64 characters) leaves this computer, to an RSA-signing public TSA (DigiCert first).
REM Nothing about data, models, results or the manuscript is sent or published.
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3") else (if exist "%ProgramData%\anaconda3\Scripts\activate.bat" call "%ProgramData%\anaconda3\Scripts\activate.bat" "%ProgramData%\anaconda3")
call conda activate tpv
if not exist freeze\FREEZE_MANIFEST.json (
  echo The folder "freeze" is missing. Unzip the Kaggle output of tpv-05-freeze here first, so that
  echo freeze\FREEZE_MANIFEST.json and freeze\FREEZE_DIGEST.txt exist.
  goto end
)
if exist commitment\FREEZE_DIGEST.tsr (
  echo A timestamp already exists in the folder "commitment". Not making a second one.
  goto end
)
mkdir commitment 2>nul
copy /y freeze\FREEZE_DIGEST.txt commitment\FREEZE_DIGEST.txt >nul
python ts_rsa_tsa.py commitment\FREEZE_DIGEST.txt
if errorlevel 1 (
  echo TIMESTAMP FAILED - copy the last lines of this window into the chat.
  goto end
)
echo.
echo TIMESTAMP OK - write down the "timestamp_utc" time shown above.
:end
pause
