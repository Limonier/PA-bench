"""Line-oriented local MiniLM encoder; lives in the existing torch environment."""
import json
import sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModel

torch.set_num_threads(2)
model_path=Path(__file__).resolve().parents[1]/'digital_twin_methods/models/all-MiniLM-L6-v2'
tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
model=AutoModel.from_pretrained(model_path,local_files_only=True).eval()
print('ready',flush=True)
for line in sys.stdin:
    items=json.loads(line)
    vectors=[]
    with torch.inference_mode():
        for i in range(0,len(items),32):
            t=tokenizer(items[i:i+32],padding=True,truncation=True,max_length=256,return_tensors='pt')
            hidden=model(**t).last_hidden_state
            mask=t['attention_mask'].unsqueeze(-1)
            vectors.extend(torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1),dim=1).tolist())
    print(json.dumps(vectors),flush=True)
