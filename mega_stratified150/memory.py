"""Offline adaptations of Mem0 and O-Mem for questionnaire records."""
import json
from collections import defaultdict

def dumps(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'))

def record_text(r):
    return dumps({k:r[k] for k in ('id','qid','text','options','answer')})

def batches(history):
    groups=defaultdict(list)
    for r in history:
        key=r['qid'].split('#')[0]
        if key.startswith('QID9_'):key='QID9_product_choices'
        groups[key].append(r)
    batch=[]
    for group in groups.values():
        if batch and len(batch)+len(group)>85:
            yield batch
            batch=[]
        batch.extend(group)
    if batch:yield batch

def read_json(text):
    text=text.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    return json.loads(text)

def parse_entries(text, allowed, allow_empty=False):
    entries=read_json(text)
    if not isinstance(entries,list) or (not entries and not allow_empty):raise ValueError('empty memory')
    for e in entries:
        if not isinstance(e.get('text'),str) or not e['text'].strip() or not isinstance(e.get('sources'),list) or not e['sources'] or not set(e['sources'])<=allowed:
            raise ValueError('invalid memory provenance')
    return entries

def mem0(history, call):
    facts=[]
    for batch in batches(history):
        prompt=('Extract atomic PERSONAL FACTS from these questionnaire answers, not objective claims in the questions. '
                'Retain concrete context, options, chosen answer, numerical conditions and repeated decision frequencies. '
                'Keep differing contexts separate. Provide exhaustive relevant facts as JSON array [{"text":"...","sources":["H001"]}]. '
                'Every record ID should be covered, including negative or neutral choices.\n'+ '\n'.join(map(record_text,batch)))
        extracted=parse_entries(call(prompt),{r['id'] for r in batch})
        missing={r['id'] for r in batch}-{s for e in extracted for s in e['sources']}
        # Lossless fallback for records omitted by the extractor.
        extracted += [dict(text=record_text(r),sources=[r['id']]) for r in batch if r['id'] in missing]
        facts.extend(extracted)
    # Consolidate duplicate facts in semantically grouped batches. No temporal
    # invalidation is inferred from questionnaire order.
    merged=[]
    audit=[]
    for first in range(0,len(facts),70):
        group=facts[first:first+70]
        payload=[dict(index=i,**f) for i,f in enumerate(group)]
        prompt=('Mem0 consolidation: return JSON array of operations covering every index once, '
                'each {"event":"ADD|UPDATE|NONE|DELETE","indices":[0],"text":"resulting fact"}. '
                'ADD preserves a unique fact, UPDATE combines semantically equivalent facts with all conditions, '
                'NONE retains identical duplicate evidence, DELETE only removes a demonstrably invalid entry. '
                'No timestamp is known, so do not delete conflicting preferences; preserve both with their conditions. '
                'Do not invent facts.\n'+dumps(payload))
        ops=read_json(call(prompt))
        seen=[]
        for op in ops:
            idx=op['indices']; event=op['event']
            if not idx or any(type(i)!=int or i<0 or i>=len(group) for i in idx) or event not in ('ADD','UPDATE','NONE','DELETE'):raise ValueError('invalid update operation')
            seen.extend(idx)
            # Static records cannot be invalidated on the available evidence.
            if event=='DELETE':raise ValueError('unjustified deletion')
            if not isinstance(op['text'],str) or not op['text'].strip():raise ValueError('invalid merged fact')
            merged.append(dict(text=op['text'],sources=sorted({s for i in idx for s in group[i]['sources']})))
            audit.append(dict(event=event,sources=merged[-1]['sources']))
        if sorted(seen)!=list(range(len(group))):raise ValueError('incomplete consolidation')
    return dict(facts=merged,operations=audit)

def omem(history, call):
    attrs=[]; episodes=[]
    for batch in batches(history):
        prompt=('Build O-Mem layers for a static questionnaire. Extract personal attributes and preferences, '
                'and topic-related decision patterns including numbers, conditions, exceptions and frequency. '
                'Return JSON object {"attributes":[{"text":"...","sources":["H001"]}],'
                '"episodes":[{"text":"...","sources":["H001"]}]}. Cite only provided IDs; '
                'do not infer dates or treat survey scenarios as lived events.\n'+'\n'.join(map(record_text,batch)))
        v=read_json(call(prompt)); allowed={r['id'] for r in batch}
        attrs.extend(parse_entries(dumps(v['attributes']),allowed,allow_empty=True))
        episodes.extend(parse_entries(dumps(v['episodes']),allowed,allow_empty=True))
    if not attrs:raise ValueError('no persona attributes extracted')
    prompt=('Consolidate equivalent O-Mem persona attributes into a concise set. Preserve context, contrary evidence, '
            'strength and uncertainty; merge source IDs. Return JSON array [{"text":"...","sources":["H001"]}].\n'+dumps(attrs))
    profile=parse_entries(call(prompt),{r['id'] for r in history})
    return dict(attributes=profile,episodes=episodes)

def retrieve(method, model, history, query, semantic, lexical):
    if method=='mem0':
        return dumps(semantic(model['facts'],query,10))
    # Three channels: persona attributes, topic summaries with source records,
    # and independently scored rare keyword matches.
    attrs=semantic(model['attributes'],query,5)
    episodes=semantic(model['episodes'],query,5) if model['episodes'] else []
    ids={s for e in episodes for s in e['sources']}
    snippets=semantic([dict(text=record_text(r),sources=[r['id']]) for r in history if r['id'] in ids],query,8) if ids else []
    keywords=lexical(history,query,5)
    return dumps(dict(persona=attrs,topics=episodes,topic_records=snippets,keyword_records=keywords))
