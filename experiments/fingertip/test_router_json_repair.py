"""Regression for router JSON followed by explanatory text; no model calls."""
import ast
import json
from pathlib import Path

source=Path(__file__).resolve().parents[2]/'digital_twin_methods/upstream/O-Mem/memory_chain/memory_manager.py'
tree=ast.parse(source.read_text(encoding='utf8'))
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parse_event_router_decision')
scope={'json':json}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
parse=scope[node.name]
expected={'Action':'ADD','Target':'None'}
assert parse(json.dumps(expected))==expected
assert parse('\n'+json.dumps(expected)+'\nReasoning: This is a new topic.')==expected
for invalid in [json.dumps(expected)+' {}','{"Action":"DELETE","Target":"x"}','{"Action":"ADD"}']:
    try:parse(invalid)
    except ValueError:pass
    else:raise AssertionError('Invalid router content was accepted')
print('Router JSON compatibility checks passed.')
