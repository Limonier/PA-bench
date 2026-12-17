# pgmem_eval

PGMem 的**组件归因**评测包：在 CPU 可跑、带金标证据的长程记忆 bench 上，判断
"persona 节点 / 事件节点 / 图扩展 / 三类证据边" 各自贡献了多少，而不是只复现一张总分表。

- 主 bench：**LongMemEval**（120 题，唯一标注 knowledge-update 且有 turn/session 级证据）
- 辅 bench：**LoCoMo10**（全部 10 段对话，多跳 + 对抗题，`dia_id` 轮级证据）
- 建图：`Qwen3.8-27B`（关 thinking，已确认）· 答题：`Nex-N2.6-W8A8` + medium

已冻结的协议与规模见 `config.json`；冻结后的样本清单由 `manifest.json` 记录（含数据 sha256）。

---

## 1. 目录

```text
pgmem_eval/
├── config.json          冻结的模型/规模/预算/消融清单
├── manifest.json        首次运行生成：120 题 + LoCoMo 全部 QA，含分层与 hash
├── manifest.py          分层抽样与冻结（拒绝覆盖已有 manifest）
├── bench/               两个 adapter，统一成 (session, pair) 视图
│   ├── __init__.py        Instance/Pair、build_key
│   ├── longmemeval.py     题目→实例；保留全部证据 session + 补 distractor 到 12 个
│   └── locomo.py          conversation/qa→实例；speaker_a 记为 user
├── build.py             每题建一张 PGMem 图（调用 vendor 官方模块）
├── retrieve.py          检索层指标 + 消融开关（一次建图，多次检索）
├── score.py             答案 EM/F1/contain + bootstrap CI + markdown 表
├── run.py               唯一入口（manifest/build/retrieve/answer/score）
├── test_offline.py      无网络无模型自检
├── vendor/pgmem/        官方 personamem 模块 @879a7a9（与 upstream 同源，未改）
└── runs/<run-id>/       产物：build/ retrieval/ answers/ scores.json report.md
```

`vendor/pgmem/` 是官方代码的**只读副本**。我们只通过 `GraphMemModule` 的公开方法调用它，
消融通过运行时 monkeypatch 与 cfg 覆盖实现，因此永远不会产生"改过的算法"。

## 2. 执行位置（先读这条）

需要 **Python ≥ 3.10**：官方 `config_0.py` 用了 `str | None` 语法，3.9 直接语法错误。

| 机器 | 可用性 |
|---|---|
| 本机 Windows `.fingertip-venv`（3.13.9） | ✅ 有 torch / sentence-transformers / spacy，仓库既定运行环境 |
| 远端 notebook 内核（3.9） | ❌ 语法与依赖都不满足；且无 GPU、SSL 证书被拦，只适合当"另一份 checkout" |

本包**默认在本机跑**。远端那份 `PA-bench` 是另一个 git clone（`010e902`），与本机不共享文件系统；
要在远端跑需要先同步代码并另建 venv。

## 3. 数据

放到 `pgmem_eval/data/`（目录不存在就建）。一条命令搞定：

```powershell
$py = '..\.fingertip-venv\Scripts\python.exe'
& $py -E -X utf8 -B fetch_data.py            # 国内网络加 --mirror（走 hf-mirror.com）
& $py -E -X utf8 -B fetch_data.py --check     # 只校验，不下载
```

```text
data/longmemeval_s_cleaned.json      # HF: xiaowu0162/longmemeval-cleaned, ~200MB+
data/longmemeval_oracle.json         # 同一仓库，oracle 版（只含证据 session），~5MB
data/locomo10.json                   # github.com/snap-research/locomo/blob/main/data/locomo10.json, ~10MB
```

`manifest.py` 会按 `data/`、`data/longmemeval/`、`data/locomo/` 三个位置查找。
两者都不入库（`.gitignore`）。

## 4. 凭据

只从进程环境读取，任何文件里都不出现：

```powershell
$env:PGMEM_EVAL_BUILDER_KEY  = '<Qwen 端点 key>'
$env:PGMEM_EVAL_ANSWERER_KEY = '<Nex 端点 key>'
# 或统一用 $env:SII_API_KEY
# 内网自签证书/代理拦截时：$env:PGMEM_EVAL_INSECURE_TLS='1'
```

端点已在 `config.json` 里写死（来自仓库 `scripts/timed_nex.py` 的既有配置），**不含密钥**。

## 5. 运行

```powershell
cd pgmem_eval
$py = '..\.fingertip-venv\Scripts\python.exe'

& $py -E -X utf8 -B test_offline.py                       # 1) 离线自检（不联网）
& $py -E -X utf8 -B fetch_data.py                         # 2) 下载数据（首次）
& $py -E -X utf8 -B run.py manifest                       # 3) 冻结 120 题 + LoCoMo
& $py -E -X utf8 -B run.py build    --bench longmemeval --limit 3 --embed stub   # 4) 干跑
& $py -E -X utf8 -B run.py retrieve --bench longmemeval --limit 3 --embed stub   # 5) 干跑检索
$env:PGMEM_EVAL_EMBED = 'hf'                              # 6) 正式：切到论文编码器
& $py -E -X utf8 -B run.py build    --bench longmemeval
& $py -E -X utf8 -B run.py build    --bench locomo
& $py -E -X utf8 -B run.py retrieve --bench longmemeval
& $py -E -X utf8 -B run.py retrieve --bench locomo
& $py -E -X utf8 -B run.py answer   --bench locomo        # 可选：端到端
& $py -E -X utf8 -B run.py score                          # 汇总 + report.md
```

断点续跑：图已存在就跳过（`build.json` 记录 calls/seconds）；LLM 调用按
`(role, model, prompt, schema)` 哈希缓存到 `cache/builder_calls.jsonl`，重跑不再花钱。

## 6. 指标口径

检索层（不需要 judge，CPU 可算）：

| 指标 | 含义 |
|---|---|
| `session_recall` | 最终记忆集命中的 gold session 比例 |
| `pair_recall` | 命中的 gold `(session, pair)` 轮次比例（LongMemEval 的 `has_answer` / LoCoMo 的 `dia_id`） |
| `graph_contrib` | **只靠边扩展进入最终集**（seed 分数=0）的 gold session 占比 —— 图结构自己的贡献 |
| `aps_contrib` | 只靠 APS 高优先级 persona 槽进入的 gold session 占比 |
| `pre_evidence_ratio` | 最终集里来自"早于最早证据 session"的比例（越旧越容易被当有效证据 = validity 失效） |

端到端：`f1 / contains / exact`，按 qtype 分组，全部带 2000 次 bootstrap 95% CI。
论文只报点估计，本包报区间——在小样本上这是能说"差异是否真实"的唯一办法。

## 7. 消融清单

| 变体 | 做什么 | 是否需要重建图 |
|---|---|---|
| `full` | 原生 | – |
| `no_expansion` | `_expand_from` 置空（只剩 seed + APS） | 否 |
| `no_persona_level` | 临时剔除 State/Trait 节点及其全部边（论文 w/o Persona-level） | 否（图裁剪） |
| `no_event_level` | 临时剔除 Context/Episode 节点及其全部边（论文 w/o Event-level） | 否（图裁剪） |
| `no_support` / `no_contradict` / `no_shift` | 把该类证据边在图上临时改写为 IRRELEVANT | 否 |
| `seed_only_no_aps` | `K_APS=0` | 否 |
| `lambda_0.0 / 0.25 / 1.0` | `W_SR`（有效性权重） | 否 |
| `hop_1` | `SIGN_PROP_HOP_CAP=1` | 否 |
| `budget_0.5x` | 全部 K 减半 | 否 |

**除 `no_expansion` 外全部是"检索时开关"，同一张图反复用**：13 个变体的边际成本 ≈ 检索一次。
这就是本包能在 CPU 上做组件归因的原因。

### 7.1 `no_persona_level` / `no_event_level` 是图裁剪，不是重建——原因要说清

论文 Table 2 上半张表是**建图时**就不抽那类节点。本包改成在已建好的图上临时剔除节点类型
（`retrieve.node_prune`，退出时逐字段还原），因为：

- 对**检索阶段**，两者等价：节点不在了，SOURCE/证据边也随之消失，序列化分区同样消失，
  seed/APS 槽位自然落空。
- 对**建图阶段**，两者**不等价**，而且官方代码把 Trait 抽取挂在 Episode 调用链上
  （`apply_call_result('episode')` 里按 `_chunk_count % TRAIT_EXTRACTION_CHUNKS` 触发 ④，
  ⑤a 的 state/episode 清单也来自 `_completed_chunks`）。
  所以真正的"建图时去掉事件级"会连带把 Trait 和 ⑤a 一起废掉，语义会从
  "无事件节点" 漂成 "只剩对话轮 + 零散 state"。
- 因此本包选择图裁剪，并在报告里把它标为 **`w/o persona-level (graph-deletion)`**，
  与论文的 build-time 版本区分开。代价是这两行保留了完整建图的开销——对归因无影响，
  对成本表要注意别看这两行。

## 8. 规模与成本

| 项 | 估计 |
|---|---|
| LongMemEval | 120 题 × 12 session × ≈5 pair ≈ **7 200 pair** |
| LoCoMo | 10 段对话 × ≈200 pair ≈ **2 000 pair** |
| 建图调用 | ≈5 次/pair ⇒ **约 4.5 万次**，≈7 000 万 prompt token（8B 模型，thinking 关闭） |
| 检索 | 9 200 题 × 11 变体，纯 CPU 向量运算，分钟级 |
| 答题（可选） | 9 200 次 Nex 调用 |

LoCoMo 的 ≈2 000 道题**共享 10 张图**（`bench.build_key` 按 conversation 归并），否则会重复建图 200 倍。

## 9. 已验证 / 未验证

已验证（远端 py3.12 探针，`/tmp/probe_vendor.py`、`/tmp/probe_ablate.py`）：

- 官方模块在本包注入的 stub encoder/NLP/LLM 下能完整跑通：5 pair → `{'c':5,'e':3,'s':5,'t':1}`，41 次内部调用
- `save_snapshot` / `load_snapshot` 往返一致，快照后检索正常
- 四种消融机制全部生效且不污染图（`budget_0.5x` 使 final 8→7；边改写后图完整还原）

未验证（需要真实数据 + 真实模型，本机执行）：

- 两个 adapter 在真实 `longmemeval_s` / `locomo10.json` 上的解析（字段名按官方 README 写，未对真文件跑过）
- 真实 Qwen/Nex 端点在本包 transport 下的返回格式与 `reasoning_effort` 兼容性
- 端到端答题质量

## 10. 与论文口径的差异（必须写进报告）

1. **builder 不是论文 backbone**。论文用 Qwen3-1.7B/Gemma-3-1B 自己抽记忆；这里用 `Qwen3.8-27B`
   （网关唯一 Qwen 端点）。这拆开了"结构收益"与"抽取质量收益"，但与 Table 1 不可直接比。
   若坚持论文口径，需另配一个 1.7B 端点（`config.json` 一行改动）。
2. **LongMemEval 每题限 12 个 session**（原生 ≈40）。证据 session 全保留，只砍 distractor 数量。
3. **LoCoMo 的 speaker_a→user 映射**是唯一有损步骤。
4. **答案判分不是官方脚本**：LongMemEval 官方用 GPT-4o 判 yes/no，这里先用 F1/contains，
   judge 版本作为后续开关。
5. 时间归一化沿用论文方案（1 session = 1 天，1 turn = 10 分钟），LongMemEval 的真实时间戳只记录不用。
