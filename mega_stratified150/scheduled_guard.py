"""Task Scheduler entry point for the independent watchdog."""
import runpy
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/mega150-qwen-v2/raw'
if __name__=='__main__':
    with (OUT/'watchdog.log').open('a',encoding='utf8',buffering=1) as log:
        sys.stdout=sys.stderr=log
        sys.argv[0]=str(HERE/'watchdog.py')
        runpy.run_path(str(HERE/'watchdog.py'),run_name='__main__')
