from pathlib import Path
import json
p=Path(__file__).resolve().parent
s=(p/'main/client.py').read_text(encoding='utf8')
s=s.replace('return json.loads("".join(chunks))','''content = "".join(chunks).strip()
            import uuid, re
            folder = ROOT/"runs"/"raw-responses"
            folder.mkdir(exist_ok=True,parents=True)
            (folder/(role+"-"+uuid.uuid4().hex+".txt")).write_text(content,encoding="utf8")
            fenced = re.fullmatch(r"`{3}(?:json)?\\s*(.*?)\\s*`{3}",content,re.S|re.I)
            return json.loads(fenced[1] if fenced else content)''')
(p/'main/client.py').write_text(s,encoding='utf8')
d=json.loads((p/'input.json').read_text(encoding='utf8'))
# Four prior records selected by history question type only, independent of the target answers.
h=json.loads((p.parents[1]/'mega_stratified150/dataset.json').read_text(encoding='utf8'))['histories'][d['user']]
ids=[r['id'] for r in h if r['qid'].startswith('QID35#')][:4]
rows=[r for b in d['batches'] for r in b['records'] if r['id'] in ids]
assert len(rows)==4
d['batches']=[{'records':rows}]+d['batches'][-2:]
(p/'smoke.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf8')
