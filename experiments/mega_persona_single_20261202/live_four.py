"""Run four batches from the original, untrained policy weights."""
import getpass
import os
import sys
from pathlib import Path
from run import main

os.chdir(Path(__file__).resolve().parent)
for name in ("SII_QWEN_KEY", "SII_NEX_KEY"):
    os.environ[name] = getpass.getpass(name + ": ")
sys.argv = ["run.py", "input-four.json", "--run", "u1448-four-batches", "--train"]
main()
