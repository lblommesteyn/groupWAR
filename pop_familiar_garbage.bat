@echo off
cd /d C:\Users\LukeB\dev\court-model
echo start %date% %time% > results\pop\familiar_garbage.log
python pop_familiar.py 3 g20 >> results\pop\familiar_garbage.log 2>&1 || goto :fail
python pop_familiar.py 3 h15 >> results\pop\familiar_garbage.log 2>&1 || goto :fail
echo DONE %date% %time% >> results\pop\familiar_garbage.log
exit /b 0
:fail
echo FAILED %date% %time% >> results\pop\familiar_garbage.log
exit /b 1
