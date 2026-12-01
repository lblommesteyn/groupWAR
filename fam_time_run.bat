@echo off
cd /d C:\Users\LukeB\dev\court-model
echo start %date% %time% > results\pop\fam_time.log
python fam_time.py >> results\pop\fam_time.log 2>&1 || goto :fail
echo DONE %date% %time% >> results\pop\fam_time.log
exit /b 0
:fail
echo FAILED %date% %time% >> results\pop\fam_time.log
exit /b 1
