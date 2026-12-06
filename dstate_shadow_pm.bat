@echo off
rem duncan-state-shadow-1 (DSTATE_SHADOW.md). Started by daily_pc_pm.bat via "schtasks /run /tn DStateShadowPm" only AFTER the
rem duncan-2 pm forecast is written, committed and pushed. Separate task: it cannot delay or change that forecast.
rem   dstate_shadow_pm.bat [DATE] [DRY]   DRY = write to results\latent\dstate_dry_DATE.json, no git
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set LIVE=C:\Users\LukeB\dev\court-live
set D=%1
if "%D%"=="" for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set D=%%d
cd /d C:\Users\LukeB\dev\court-model
echo ==== dstate shadow %D% %date% %time% >> logs\dstate_shadow.log
if /i "%2"=="DRY" (
  python dstate_shadow.py --date %D% --live %LIVE% --out results\latent\dstate_dry_%D%.json >> logs\dstate_shadow.log 2>&1
  echo ---- dry exit %errorlevel% %time% >> logs\dstate_shadow.log
  exit /b 0
)
python dstate_shadow.py --date %D% --live %LIVE% >> logs\dstate_shadow.log 2>&1
if errorlevel 1 goto :end
cd /d %LIVE%
if not exist forecasts\shadow\%D%-pm-dstate.json goto :end
git add forecasts/shadow/%D%-pm-dstate.json >> C:\Users\LukeB\dev\court-model\logs\dstate_shadow.log 2>&1
git -c user.name=lblommesteyn -c user.email=lblommesteyn@icloud.com commit -q -m "shadow dstate pm %D%" -- forecasts/shadow/%D%-pm-dstate.json >> C:\Users\LukeB\dev\court-model\logs\dstate_shadow.log 2>&1
for /l %%i in (1,1,3) do (
  git pull --rebase -q >> C:\Users\LukeB\dev\court-model\logs\dstate_shadow.log 2>&1
  if exist .git\rebase-merge git rebase --abort
  if exist .git\rebase-apply git rebase --abort
  git push -q >> C:\Users\LukeB\dev\court-model\logs\dstate_shadow.log 2>&1 && goto :pushed
  timeout /t 20 /nobreak >nul
)
echo ---- shadow push FAILED %time% >> C:\Users\LukeB\dev\court-model\logs\dstate_shadow.log
goto :end
:pushed
echo ---- shadow pushed %time% >> C:\Users\LukeB\dev\court-model\logs\dstate_shadow.log
:end
exit /b 0
