"""DARKO history for players in the 2013-16 game logs who are not in darko_history.json (FRESH1516.md).
Same fetcher as fetch_darko.py, written to a separate file so the existing history is untouched.
  python fetch_darko_1316.py PID_FILE   -> results/benchmarks/darko_history_1316.json
"""
import sys
import fetch_darko as fd
from masked_paths import ROOT

fd.OUT = ROOT / 'results/benchmarks/darko_history_1316.json'
if __name__ == '__main__':
    fd.main()
