"""One explicit Python 3.13 environment; no inherited PYTHONPATH or model loading."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def configure():
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError('FingerTip requires the configured Python 3.13 environment')
    # Own environment site-packages retain priority over the memory add-ons.
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT/'scripts'))
    sys.path.append(str(ROOT/'digital_twin_methods/.deps'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ['MEM0_TELEMETRY'] = 'False'
    os.environ['PA_BENCH_REUSE_HTTPS'] = '1'
    os.environ['VITA_DIAGNOSTIC_2048'] = '0'


def launch(arguments):
    cfg = json.loads((Path(__file__).parent/'config.json').read_text(encoding='utf8'))
    env = dict(os.environ, PYTHONUTF8='1', USE_TORCH='1', USE_TF='0', USE_FLAX='0')
    env.pop('PYTHONPATH', None)
    return subprocess.call([str(ROOT/cfg['python']), '-E', '-X', 'utf8', '-B',
        str(Path(__file__).parent/'run.py'), *arguments], cwd=ROOT, env=env)


if __name__ == '__main__':
    raise SystemExit(launch(sys.argv[1:]))
