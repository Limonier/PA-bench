"""Regression checks for the published scoring mistakes, no model calls."""
from repair_results import locomo_scorer
from bench import CATEGORY_NAMES
import score

assert CATEGORY_NAMES=={1:'multi-hop',2:'temporal',3:'open-domain',4:'single-hop',5:'adversarial'}
assert score.token_f1('','')==0 and score.score_answer('','')['exact']==0
cases=[dict(category=1,answer='red, blue',prediction='red',evidence=[]),
       dict(category=5,answer='',prediction='',evidence=[]),
       dict(category=5,answer='',prediction='No information available',evidence=[])]
values,_,_=locomo_scorer()['eval_question_answering'](cases)
assert list(values)==[.5,0,1],values
from types import SimpleNamespace as N
import retrieve
seed=N(node_id='seed',conv_id=0,turn_id=0);expanded=N(node_id='expanded',conv_id=1,turn_id=0)
retrieval=N(all_final_nodes=[seed,expanded],seed_contexts=[seed],seed_episodes=[],seed_states=[],seed_traits=[],active_persona=[],node_scores={'seed':.9,'expanded':.8},pool_nodes=[seed,expanded])
instance=N(qid='test',bench='test',qtype='test',gold_sessions={1},gold_pairs={(1,0)})
assert retrieve.measure(instance,retrieval)['graph_contrib']==1.0
print('Corrected scoring regression checks passed')
