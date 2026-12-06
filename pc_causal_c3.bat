cd /d C:\Users\LukeB\dev\court-model
set "PYTHONUTF8=1"
python -u causal_c3.py > logs\causal_c3.log 2>&1
set "RATINGS_DIR=c3_ratings"
set "C1_OUT=c1_c3.json"
python -u causal_c1.py > logs\causal_c1_c3.log 2>&1
set "C2_OUT=c2_c3"
python -u causal_c2.py > logs\causal_c2_c3.log 2>&1
echo done > logs\causal_c3.done
