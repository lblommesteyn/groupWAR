@echo off
cd /d C:\Users\LukeB\dev\court-model
set CUDA_VISIBLE_DEVICES=-1
if not exist results\iggy_pick mkdir results\iggy_pick
echo start %date% %time% > results\iggy_pick\run.log
python iggy_pick.py run >> results\iggy_pick\run.log 2>&1 || goto :fail
echo DONE %date% %time% >> results\iggy_pick\run.log
exit /b 0
:fail
echo FAILED %date% %time% >> results\iggy_pick\run.log
exit /b 1
