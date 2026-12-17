"""Pair collection uses SII. Local LoRA/DPO requires a trainable chat-model checkpoint."""
import argparse
import json
import re
from main.client import ROOT,Client
from main.preference import candidate_pair
from run import read,save

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode",required=True)
    c = sub.add_parser("collect")
    c.add_argument("cases",help="JSON list of independent training cutoffs")
    c.add_argument("--count",type=int,default=3)
    c.add_argument("--margin",type=float,default=0)
    d = sub.add_parser("fit")
    d.add_argument("pairs")
    d.add_argument("--model",required=True,help="local trainable causal chat checkpoint")
    d.add_argument("--max-length",required=True,type=int)
    for cmd in (c,d): cmd.add_argument("--run",required=True)
    a = p.parse_args()
    if not re.fullmatch(r"[\w-]+",a.run): p.error("invalid run name")
    dest = ROOT/"runs"/a.run
    dest.mkdir(parents=True,exist_ok=False)
    if a.mode=="collect":
        client = Client()
        with (dest/"pairs.jsonl").open("w",encoding="utf8") as stream:
            for i,cut in enumerate(read(a.cases)):
                rows,pair = candidate_pair(client,cut["state"],cut["future"],a.count,a.margin)
                save(dest/f"cut-{i}.json",rows)
                if pair: stream.write(json.dumps(pair,ensure_ascii=False)+"\n")
        save(dest/"calls.json",client.calls)
        return
    from datasets import Dataset
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from trl import DPOTrainer,DPOConfig
    from peft import LoraConfig
    from pathlib import Path
    pairs = [json.loads(line) for line in Path(a.pairs).read_text(encoding="utf8").splitlines() if line.strip()]
    if not pairs: raise ValueError("no strict preference pairs")
    tokenizer = AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    if tokenizer.pad_token is None: tokenizer.pad_token=tokenizer.eos_token
    for pair in pairs:
        for side in ("chosen","rejected"):
            if len(tokenizer.apply_chat_template(pair["prompt"]+pair[side]))>a.max_length:
                raise ValueError("training example exceeds context; do not silently truncate history")
    model = AutoModelForCausalLM.from_pretrained(a.model,local_files_only=True)
    trainer = DPOTrainer(model=model,processing_class=tokenizer,train_dataset=Dataset.from_list(pairs),
        args=DPOConfig(output_dir=str(dest),max_length=a.max_length,max_prompt_length=a.max_length,
            learning_rate=1e-5,per_device_train_batch_size=1,report_to="none",bf16=False),
        peft_config=LoraConfig(r=8,lora_alpha=16,target_modules="all-linear",task_type="CAUSAL_LM"))
    trainer.train()
    trainer.save_model(str(dest/"adapter"))

if __name__=="__main__": main()
