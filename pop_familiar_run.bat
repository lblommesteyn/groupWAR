@echo off
cd /d C:\Users\LukeB\dev\court-model
echo start %date% %time% > results\pop\familiar.log
python pop_familiar.py >> results\pop\familiar.log 2>&1 || goto :fail
echo DONE %date% %time% >> results\pop\familiar.log
exit /b 0
:fail
echo FAILED %date% %time% >> results\pop\familiar.log
exit /b 1
