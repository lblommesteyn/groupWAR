@echo off
cd /d C:\Users\LukeB\dev\court-model
set CUDA_VISIBLE_DEVICES=-1
set PYTHONIOENCODING=utf-8
if not exist results\avail mkdir results\avail
echo start %date% %time% > results\avail\run.log
python -u avail_bench.py >> results\avail\run.log 2>&1 || goto :fail
echo DONE %date% %time% >> results\avail\run.log
exit /b 0
:fail
echo FAILED %date% %time% >> results\avail\run.log
exit /b 1
