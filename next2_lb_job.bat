@echo off
cd /d C:\Users\LukeB\dev\court-model
set CUDA_VISIBLE_DEVICES=-1
set PYTHONIOENCODING=utf-8
if not exist results\next2 mkdir results\next2
echo start %date% %time% > results\next2\%1_%2.log
python -u %1.py %2 %3 >> results\next2\%1_%2.log 2>&1 || goto :fail
echo DONE %date% %time% >> results\next2\%1_%2.log
exit /b 0
:fail
echo FAILED %date% %time% >> results\next2\%1_%2.log
exit /b 1
