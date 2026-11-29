# FingerTip: Mem0 and O-Mem

This is the current two-method entry point. PGMem is excluded from this evaluation configuration; its source, adapters and historical results remain available for other experiments.

## Environment audit and cleanup policy

Observed on 2026-11-27:

| Location | Role | Action |
| --- | --- | --- |
| `.fingertip-venv` | Python 3.13.9, CPU Torch, Transformers, sentence-transformers, fuzzywuzzy | Canonical runtime for this entry point |
| `digital_twin_methods/.deps` | Memory SDK additions, including OpenAI/Qdrant/aiofiles | Append after the runtime's own packages; never prepend globally |
| `.retrieval-venv` | Python 3.13.9, distinct pandas and package set; used by the active raw baseline and other benchmarks | Preserve while referenced; not the new memory entry point |
| `.mega-venv` | Python 3.11.7 and NumPy 1.26.4 | Mega only; do not mix its compiled packages into FingerTip |
| `scripts/run_memory_pairing.py` | Existing shared prediction, input and scoring implementation | Reused without modifying active jobs |
| `scripts/run_fingertip_direct_queue.py` | Legacy multi-method queue including PGMem | Historical entry, not selected by this configuration |
| `digital_twin_methods/upstream` | Runtime research implementations with compatibility patches | Preserve |
| `research_sources/*-pinned` | Separate pristine official source snapshots | Reference only; not runtime imports |
| `results` / frozen sample manifests / model directories | Experiment evidence and shared inputs | Preserve; no bulk deletion or relocation |

Cleanup here consolidates configuration, launch rules and module search order. It does not delete shared environments or experimental evidence. No packages are installed into the active baseline environment. `runtime.py` uses `-E` to ignore inherited Python variables and explicitly appends the memory add-ons. Credentials are never stored in configuration files.

## Commands

Run from the repository root:

```powershell
.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/fingertip/runtime.py --doctor
.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/fingertip/runtime.py --check
.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/fingertip/test_preparation.py
```

An explicit model run requires the authorized Nex2.6 credential already in the process environment. Do not put credentials in command arguments or files. The default pilot size is two tracks; no model call occurs with `--doctor` or `--check`.

```powershell
.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/fingertip/runtime.py --method mem0 --optimization prefetch --limit 2 --output results/fingertip-mem0-prefetch-pilot
.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/fingertip/runtime.py --method omem --optimization sequential --limit 2 --output results/fingertip-omem-sequential-pilot
.fingertip-venv/Scripts/python.exe -E -X utf8 -B experiments/fingertip/runtime.py --score --output results/fingertip-mem0-prefetch-pilot
```

The scoring command retains Sim1 and the configured Qwen3.8-27B none SR1 judge. It uses the existing standard SII credential loader, without logging the credential. A new paid preparation/evaluation run has not been started as part of this refactor.

## Semantics and verification boundary

- Mem0 prefetches each event's original fact-extraction prompt. Retrieval of previous memory and ADD/UPDATE/DELETE/NONE decisions remain chronological.
- O-Mem prefetches the original per-message understanding prompt. Original working-memory insertion, eviction, episodic updates, persona updates and retrieval remain in their original order.
- Every event has its own result even when two events contain identical text. A retry cannot consume another event's prefetched response. Stateful prompts and uncached extraction retries execute through the normal client.
- `--resume` requires the exact original configuration and source hashes, preserves successful predictions, and uses the per-track/per-method `preparation-cache` for completed independent extractions. Cache entries include event identity, exact prompt, model, effort, temperature and optimizer hash. They are atomically saved; memory updates themselves are rebuilt in order in fresh stores. This does not claim arbitrary Qdrant/episodic state checkpoint restoration or cross-window reuse.
- The API gate permits at most ten concurrent calls in this process. One mutable per-track store is constructed at a time; cross-track mutable-store parallelism is deferred until storage isolation is independently tested.
- Extraction calls use separate task ledgers so the existing per-task lock does not accidentally serialize prefetch. All actual calls, including prefetch failures, are added to the preparation cost ledger. Prefetch retains the number of extraction calls; it changes scheduling, not the prompts or update rules.
- Algorithmic dependency preservation does not guarantee byte-identical live LLM output. Offline replay tests cover response ownership and fallback. Real upstream final-memory equivalence and live timing/quality still require a controlled sequential/prefetch pilot before a formal run.
- A cache shared merely by user ID is prohibited: each target may have a different last-20 history window. No memory built with later events may be reused for an earlier target.

## Current answer-input contract (latest user revision)

Both methods receive the same twenty strictly prior historical intents during construction. The user restored the raw history to the answer input to measure incremental ability: the answer agent receives official profile/time/scenario, all twenty raw historical intents, and the method's native retrieved memory artifact. The **512-reference-token truncation remains removed** for the exploratory size measurement. Both methods use the same outer `memory_evidence` field without an extra summarization step. Empty memory remains empty and raw history remains present.

The legacy adapter still implements raw20 plus a capped memory augmentation; it is not edited. Keep capped and uncapped augmentation experiments separate. Working-memory thresholds and per-event extraction prompts remain unchanged. Record native artifact size, the reference-token difference between augmented and identical raw-only prompts, full input reference tokens and actual API prompt tokens separately. The reference tokenizer is the existing Nex2.5 tokenizer, not a verified Nex2.6 tokenizer. Server context failures must be reported rather than silently truncated.

## Five-track pilot

`pilot5.py` uses the identical seeded five-track manifest for O-Mem first and then Mem0. Each method runs five track workers sharing an API gate of five. Per-track stores are private, including Mem0 telemetry-store paths; constructors are serialized and shared encoders are preloaded before track timing. Results are written to `results/fingertip-memory-pilot5-20261127`, including `measurements.json`, `measurements.csv`, raw predictions, Qwen scoring outputs and `protocol.json`. The concurrently running raw300 baseline is recorded as an ambient load condition. This is a small descriptive latency/context-size pilot, not an isolated throughput or general accuracy claim.

Latest scheduling revision: the overlapping pilot above was interrupted at the user's request and excluded from formal timing. Its files remain archived. `queue_pilot5.py` now waits for raw300 generation and scoring to finish (300 valid predictions and 300 SR1 judgments), verifies the baseline process has exited, and respects a 30-minute cooldown from the interruption to reduce possible residual upstream work. It then starts a fresh uncached pilot in `results/fingertip-memory-pilot5-after-baseline-20261127`, using O-Mem followed by Mem0 with five-track/five-API concurrency. No checkpoint from the overlapping trial is reused for the formal latency measurement.

## Network recovery (2026-11-27)

New generation runs default to `--network-policy resilient`; `legacy` retains
the previous transport and scheduling. The policy is recorded in
`experiment.json`, so an old experiment cannot silently resume under new rules.
No model, effort, prompt, or output-token limit changes are introduced.

- Connect timeout: 10 seconds. First meaningful content: 30 seconds from request
  start. Subsequent content idle timeout: 30 seconds. Total request: 300 seconds.
  Empty SSE events and heartbeats do not reset the content timer. Reasoning,
  answer text, and tool deltas count as meaningful progress.
- Transient errors get at most two quick retries within a ten-second window,
  with exponential backoff and jitter. Empty/incomplete streams and content
  watchdog timeouts yield immediately instead. HTTP 401/403, invalid parameters,
  certificate errors, and model length limits are not automatically retried.
  `Retry-After` is respected, including HTTP-date values.
- Failed tracks are persisted and deferred for at least 30 then 120 seconds
  (with jitter), at most three track attempts and 1800 accumulated active
  seconds. All requests share the existing API semaphore. At most one deferred
  track runs alongside fresh work. Consecutive transient failures pause new
  submissions; one request probes recovery after cooldown. This is a per-process
  circuit; it cannot cancel work already accepted by the upstream server.
- Answer retries use the exact saved prompt and skip memory construction.
  Preparation retries build a fresh private store and replay successful
  extraction/planner outputs only when the ordered call and full inputs match.
  This avoids applying an update twice to the same mutable store. Cache misses
  are real calls. Cached replay has no newly incurred token usage.
- Every attempt is appended to `predictions.jsonl`; retry deadlines survive
  `--resume`. `recovery-summary.json` lists unresolved tracks. Partial answers
  are never marked complete or scored. Transport retry attempts retain usage
  and diagnostics; do not equate local cancellation with upstream cancellation.

This entry point enables the shared transport policy only inside its own
generation process. Existing baseline runners and separate scoring workers
are not silently migrated. Offline verification:
`.fingertip-venv/Scripts/python.exe -B scripts/test_network_recovery.py`.

## Active baseline

## 100-track extension (2026-11-28)

### Failure reports and method switching

The running queue refreshes `failure-report.md`, `failure-report.json` and each
method's `failure-events.jsonl` every thirty seconds. Reports distinguish wire
attempts from track attempts, include router/format failures without failed HTTP
calls, preserve eventual recovery state, and flag elapsed times exceeding the
configured request limit. Raw prompts, model responses, credentials and arbitrary
error strings are excluded. Verified power events are stored separately in
`environment-events.json`; elapsed wall time during suspension is not described
as confirmed upstream execution time. New attempts record start/end timestamps.

`--only-method mem0` resumes Mem0 independently of an incomplete O-Mem stage.
The switch is recorded in `queue-transition.json`; O-Mem results remain intact.
Selected-method completion is distinct from completion of both methods. The
foreground launcher inhibits automatic idle sleep while running and restores
the prior execution-state request on exit; manual sleep can still suspend work.
To regenerate reports offline:
`.fingertip-venv/Scripts/python.exe -B scripts/failure_report.py results/fingertip-memory-profile100-nex26-20261128`.
Offline report checks: `scripts/test_failure_report.py`.

`pilot100.py` reuses the same sequential method queue and scoring code, with a
frozen 100-track/80-user subset in `data/fingertip_memory_profile100_20261128.json`.
It retains the twenty completed tracks for each method, covers the remaining
sixty users, then draws twenty additional distinct tracks. The 80 new tracks per
method receive fresh private stores. Inherited rows, profile-ready markers,
context snapshots and judge labels retain their source provenance; the original
20-track files are unchanged. Inherited preparation timing must not be counted
as freshly measured timing in this extension.

Output: `results/fingertip-memory-profile100-nex26-20261128`. O-Mem runs before
Mem0, each with ten track workers and a shared ten-call API gate. Continuous
completion mode is enabled. O-Mem receives raw20 plus full native attribute and
preference profiles without recalled raw context; Mem0 receives raw20 plus
retrieved facts. Profile refresh and all model/input settings match the prior
trial. After both reach 100 complete answers, Qwen3.8-27B none scoring runs and
the same-track raw baseline is exported to `answer-comparison.json/.csv`.

### Continuous completion mode

The user-authorized `--retry-until-complete` mode removes track attempt and
accumulated active-time limits for transient failures. Successful tracks remain
final. With no fresh work, deferred tracks may fill every available track worker
while sharing the same API semaphore. Per-call timeouts, cooldowns, Retry-After,
and the service circuit remain active. Permanent authentication/input errors
remain explicitly unresolved instead of being hammered indefinitely.
`--resume --upgrade-recovery` migrates only recovery settings/hashes, retaining
the previous settings in `recovery-policy-history.jsonl`; changes to the model,
subset, memory adapter or input protocol are rejected.

`results/fingertip-B-raw300-nex26-none-random-20261127` is a separate no-memory run: 300 newly sampled tracks from the original 80 users, seed 20261127, Nex2.6 none answers, Qwen SR1. Its existing process and files are not moved or replaced by this entry point. Do not remove `.retrieval-venv` or `.deps` while that run is active.
