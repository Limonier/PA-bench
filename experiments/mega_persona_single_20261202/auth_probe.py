import json,sys
from pathlib import Path
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parents[1]/"mega_stratified150"))
import transport
if __name__=="__main__":
    for model,effort in ((transport.QWEN,"none"),(transport.MODEL,"medium")):
        try:
            r=transport.ask('Return only JSON {"ok":true}.',effort,model=model)
            print(model,"content_received",bool(r["answer"]),flush=True)
        except Exception as e: print(model,type(e).__name__,str(e)[:100],flush=True)
