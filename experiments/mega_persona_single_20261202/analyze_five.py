"""Export frozen training parameters and descriptive statistics, including partial final evaluation."""
from collections import Counter
import json
import numpy as np
from five_users import OUT, USERS, ROOT, read
from main.attention import Policy, render, tokens
from run import save

FEATURES = ['select_intercept','bm25_similarity','support_degree','conflict_degree','raw_source','reference_cost','profile_overlap','redundancy']


def size(value):
    return len(tokens(render(value)))


def main():
    initial = Policy().w.tolist()
    parameters = dict(policy='V1 sequential linear REINFORCE with STOP', features=FEATURES, initial=initial, users={})
    profiles = {}
    statistics = {}
    for user in USERS:
        folder = OUT / user
        weights, versions, batches = [], [], []
        for n in range(1,5):
            cp = read(folder/f'batch-{n:02}.json')
            state = cp['state']; profile = state['profile']; events = state['events']; history = state['history']
            weights.append(cp['stats']['weights'])
            versions.append(dict(batch=n, profile=profile))
            entry = dict(batch=n, history=len(history), events=len(events), history_word_units=size(history), event_word_units=size(events), profile_word_units=size(profile['traits']), traits=len(profile['traits']), support_refs=sum(len(a['support']) for a in profile['audit']), counterexample_refs=sum(len(a['counterexamples']) for a in profile['audit']), event_support_links=sum(len(e['related']['support']) for e in events)//2, event_conflict_links=sum(len(e['related']['conflict']) for e in events)//2, event_multisource=sum(len(e['sources'])>1 for e in events))
            if n<4:
                pred=read(folder/f'predictions-{n:02}.json')
                flips=Counter((p['empty_score'],p['score']) for p in pred)
                entry.update(answers=len(pred), helpful=flips[(0.,1.)], harmful=flips[(1.,0.)], zero_evidence=sum(p['reference_tokens']==0 for p in pred), mean_cost=float(np.mean([p['reference_tokens'] for p in pred])), mean_reward=float(np.mean([p['reward'] for p in pred])))
            batches.append(entry)
        parameters['users'][user]=dict(by_batch=weights, final=weights[-1], delta=(np.array(weights[-1])-initial).tolist())
        profiles[user]=versions
        final=read(folder/'final-predictions.json')
        actions=Counter(a['action'][0] for p in final for a in p['trace'] if isinstance(a['action'],list))
        statistics[user]=dict(batches=batches,final=dict(answered=len(final),hits=sum(p['score'] for p in final),zero_evidence=sum(len(p['trace'])==1 for p in final),actions=dict(actions)))
    save(OUT/'trained_parameters.json',parameters)
    save(OUT/'profile_versions.json',profiles)
    save(OUT/'component_analysis.json',statistics)
    print(json.dumps(statistics,ensure_ascii=False))


if __name__=='__main__':
    main()
