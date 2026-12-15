@echo off
REM Step 3: decrypt the external labels and compute the external outcomes, on THIS computer only.
REM You will be asked for the passphrase of your private key. Type it (nothing appears on screen) and press Enter.
REM The passphrase is not stored anywhere. Never paste it into a chat, a notebook or a file.
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3") else (if exist "%ProgramData%\anaconda3\Scripts\activate.bat" call "%ProgramData%\anaconda3\Scripts\activate.bat" "%ProgramData%\anaconda3")
call conda activate tpv
REM v2: use the key set in Downloads\my_tpv_keys first (its public key was checked against the seal key 0dce2afb...c094).
set KEY=%USERPROFILE%\Downloads\my_tpv_keys\private_key.pem
if not exist "%KEY%" set KEY=%USERPROFILE%\Documents\my_tpv_keys\private_key.pem
if not exist "%KEY%" (
  echo private_key.pem not found in Documents\my_tpv_keys or Downloads\my_tpv_keys.
  echo Edit the "set KEY=" line of this file to point to it.
  goto end
)
if not exist commitment\FREEZE_DIGEST.tsr (
  echo Run 2_timestamp.bat first.
  goto end
)
if exist unsealed\UNSEAL_LOG.json (
  echo "unsealed" already exists. Not unsealing twice.
  goto end
)
set PYTHONPATH=%~dp0code\tpv-stage6\src
echo Using key: %KEY%
for %%D in ("%KEY%") do python -c "import hashlib,sys;h=hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest();print('Public key next to it:',h[:8]+'...'+h[-4:],'(must be 0dce2afb...c094)')" "%%~dpDpublic_key.pem"
echo.
echo This takes about 20-40 minutes. DO NOT CLOSE THIS WINDOW until it says UNSEAL OK.
echo Paste the passphrase with a RIGHT-CLICK inside this window (nothing will appear), then press Enter.
python -m tpv.unseal --freeze freeze --out unsealed --commitment-file commitment\FREEZE_DIGEST.tsr --tsa-cert commitment\tsa.crt --private-key "%KEY%"
if errorlevel 1 (
  echo.
  echo UNSEAL REFUSED OR FAILED - copy the lines after "unseal refused" into the chat. Do not change any file.
  goto end
)
echo.
echo UNSEAL OK - tell Claude "done". The folder "unsealed" holds the scored outcomes and the per-image binary labels; keep it private.
:end
pause
