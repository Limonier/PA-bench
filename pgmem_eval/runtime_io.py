"""Atomic status updates with bounded Windows sharing-violation recovery."""
import json,os,tempfile,time
from pathlib import Path

def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2)
        for attempt in range(20):
            try:os.replace(tmp,path);return
            except PermissionError:
                if attempt==19:raise
                time.sleep(.1)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
