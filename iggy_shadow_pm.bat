@echo off
rem iggy-b2-shadow-1 (IGGY_SHADOW.md). Started by daily_pc_pm.bat via "schtasks /run /tn IggyShadowPm" only AFTER the
rem duncan-2 pm forecast is written, committed and pushed. Separate task: it cannot delay or change that forecast.
rem   iggy_shadow_pm.bat [DATE] [DRY]   DRY = write to results\iggy_shadow\dry, no git
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set LIVE=C:\Users\LukeB\dev\court-live
set D=%1
if "%D%"=="" for /f %%d in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd"') do set D=%%d
cd /d C:\Users\LukeB\dev\court-model
echo ==== iggy shadow %D% %date% %time% >> logs\iggy_shadow.log
if /i "%2"=="DRY" (
  python iggy_shadow.py --date %D% --live %LIVE% --out results\iggy_shadow\dry\%D%-pm-iggy-hooktest.json >> logs\iggy_shadow.log 2>&1
  echo ---- dry exit %errorlevel% %time% >> logs\iggy_shadow.log
  exit /b 0
)
python iggy_shadow.py --date %D% --live %LIVE% >> logs\iggy_shadow.log 2>&1
if errorlevel 1 goto :end
cd /d %LIVE%
if not exist forecasts\shadow\%D%-pm-iggy.json goto :end
git add forecasts/shadow/%D%-pm-iggy.json >> C:\Users\LukeB\dev\court-model\logs\iggy_shadow.log 2>&1
git -c user.name=lblommesteyn -c user.email=lblommesteyn@icloud.com commit -q -m "shadow iggy pm %D%" -- forecasts/shadow/%D%-pm-iggy.json >> C:\Users\LukeB\dev\court-model\logs\iggy_shadow.log 2>&1
for /l %%i in (1,1,3) do (
  git pull --rebase -q >> C:\Users\LukeB\dev\court-model\logs\iggy_shadow.log 2>&1
  if exist .git\rebase-merge git rebase --abort
  if exist .git\rebase-apply git rebase --abort
  git push -q >> C:\Users\LukeB\dev\court-model\logs\iggy_shadow.log 2>&1 && goto :pushed
  timeout /t 20 /nobreak >nul
)
echo ---- shadow push FAILED %time% >> C:\Users\LukeB\dev\court-model\logs\iggy_shadow.log
goto :end
:pushed
echo ---- shadow pushed %time% >> C:\Users\LukeB\dev\court-model\logs\iggy_shadow.log
:end
exit /b 0
