# PGMem native benchmark cost pilot

Scope: two uniformly sampled distinct-history questions each from original
PersonaMem-v1 32K, PersonaMem-v1 128K and ImplexConv opposed. This is an API
adaptation and cost pilot, not a reproduction of the paper's original backbone
scores. Eighteen final answers are planned: Empty, Raw and PGMem for six cases.

Official code is exported without modifications from commit
`879a7a964f898c2f654977f871041bf20d09c7ca` into
`research_sources/pgmem-bench-pinned`. Existing upstream data are reused and
hashed, without modifying the legacy adapters or active experiments. The official
loaders, message pairing, graph, updater, retriever, generator and evaluation
source are retained. Nex-N2.6-W8A8 none replaces vLLM inference. Construction and
answers use temperature zero. V2 removes the API output cap after the calibration
showed Nex exhausting the native 800-token cap without a final answer; the
native requested cap is logged separately. Retrieval budgets and graph/chunk
parameters remain native. Client none is requested, but server usage can report
reasoning tokens, so zero server reasoning is not asserted.

PersonaMem history is sliced at each question's `end_index_in_shared_context`
before official parsing. System boundaries define blocks, but their contents are
not given as personal history. Chunk factors are 2/4 for 32K/128K, with the native
time conversion. ImplexConv preserves official conversation/turn order. Target
answers and annotated reasoning/evidence are stored separately and never enter
the graph, retrieval query or answer prompts. Raw and Empty use the same official
answer template/schema as PGMem, changing only the memory slot. Raw is never
silently truncated. An unsupported Raw context is recorded as an arm failure
and does not suppress graph construction.

One process per case avoids module-name collisions between the two native PGMem
implementations. Six synchronous case workers imply at most six simultaneous
API requests. Graph updates remain ordered; no unrelated inference runs are
started by this pilot. The launcher requests prevention of automatic idle sleep.

`manifest.json` freezes sample IDs, input hashes and source hashes. Each case's
`calls.jsonl` records actual wire attempts, usage, elapsed time, stage and errors;
successful schema-validated outputs are cached. Missing usage remains unknown.
Raw, graph construction and retrieval use a 180-second first-content timeout;
the other answer arms retain 30 seconds. A controlled recovery probe of the
stalled native judgment request returned valid output with its first answer
at 71.2 seconds (84.6 seconds total); 30 seconds was too short. Total request time
remains bounded at 300 seconds. Initial 30-second Raw failures remain in the
cost ledger; this pilot is not described as a clean uninterrupted latency trial.
Three invalid schema responses stop the case instead of silently accepting an
empty graph. Network failures use bounded per-request timeouts and deferred
backoff. Reproducible opaque UUIDs permit exact prompt-cache replay after a
restart; graph state is rebuilt from the beginning with cached responses,
because native snapshots do not preserve all updater state. Snapshot files are
for inspection, not unsafe mid-turn restart.

`cost-report.json` updates during the run. Construction is charged per history;
retrieval and answering are separate. Preloading the encoder/NLP is timed
separately. Reports sum retries and all real calls, excluding replay from newly
incurred usage. No currency conversion is provided without a verified price
schedule. PersonaMem exact match is included; ImplexConv judge calls are not
part of this construction/answer cost pilot. Official judge/evaluation scripts
are present for the subsequent full evaluation.

Prepare: `.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/pgmem_cost/prepare.py`

Offline check: `.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/pgmem_cost/test_cost.py`

Run (hidden credential input): `.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/pgmem_cost/run.py --launch`

Output: `results/pgmem-native-cost6-nex26-none-20261129-v2`.
The earlier calibration is preserved in the adjacent directory without `-v2`.
Recovery probes are stored separately under `recovery-diagnostics`; their usage
is additional diagnostic cost, not included in case-level `calls.jsonl` totals.
