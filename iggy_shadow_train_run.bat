@echo off
cd /d C:\Users\LukeB\dev\court-model
set CUDA_VISIBLE_DEVICES=-1
set PYTHONIOENCODING=utf-8
if not exist results\iggy_shadow mkdir results\iggy_shadow
echo start %date% %time% > results\iggy_shadow\train.log
python -u iggy_shadow.py train >> results\iggy_shadow\train.log 2>&1 || goto :fail
echo DONE %date% %time% >> results\iggy_shadow\train.log
exit /b 0
:fail
echo FAILED %date% %time% >> results\iggy_shadow\train.log
exit /b 1
