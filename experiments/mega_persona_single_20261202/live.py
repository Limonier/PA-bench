import getpass, os, sys
from pathlib import Path
from run import main
os.chdir(Path(__file__).resolve().parent)
for name in ("SII_QWEN_KEY","SII_NEX_KEY"):
    os.environ[name]=getpass.getpass(name+": ")
sys.argv=["run.py","input.json","--run","live-1448","--train"]
main()
