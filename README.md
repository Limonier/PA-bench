# PA-bench

个人化 / 数字分身方向的 benchmark 实验仓库。仓库把四套上游 bench、五个记忆方法的统一适配层、若干相互隔离的实验包，以及各自的结果归档放在一起；每个实验包拥有自己的入口、环境约定和结果目录。

---

## 0. 仓库约定（先读）

### 0.1 一组实验 = 一个独立包 + 一个独立环境

- 每组实验在独立目录中自包含：`README.md`、运行入口、配置、测试和结果都放在该目录内。
- 每组实验只使用自己的 Python 环境，不把依赖装进其他组的环境，不跨组复用编译包。
- 共享代码只放在 `scripts/`（传输、评分、队列、安全启动）和 `digital_twin_methods/`（记忆方法适配层），实验包通过显式路径调用它们。

推荐模板：

```text
<experiment-group>/
├── README.md          # 目的、数据、协议、复现命令
├── run.py             # 唯一入口
├── config.json        # 冻结参数（不含凭据）
├── test_*.py          # 离线自检，不调用模型
└── results/
    └── <run-id>/      # 本次实验的全部产物
```

### 0.2 结果只写各自的目录

- 新实验的结果必须写在实验包自己的 `results/`（或 `runs/`）下，不写到仓库根目录或其他实验包。
- 仓库根的 `results/` 是早期共享归档，只读保留；新运行不要继续往里写。
- 推荐命名：`<bench>-<method>-<model>-<YYYYMMDD>[-suffix]`；报告文档用 `YYYYMMDD-NN-<主题>.md`。
- 单次运行至少保留：`status.json`、`predictions.jsonl`、`scores.json`、汇总报告；支持断点续跑。

当前已经自包含的例子：

| 实验包 | 结果位置 |
|---|---|
| `mega_stratified150/` | `mega_stratified150/results/`（`mega150-v1`、`mega150-qwen-v2`） |
| `isolated_abcd/` | `isolated_abcd/runs/<timestamp>-<exp>/` |
| `diagnose/` | `diagnose/runs/` |
| `experiments/pgmem_cost/` | 包内运行目录 |

例外：`experiments/fingertip/` 的历史运行仍写在根 `results/`；后续新运行应使用 `--output experiments/fingertip/results/<run>`。

### 0.3 凭据只放在根目录的 `LLM_used.md`

- 根目录的 **`LLM_used.md`** 保存所有模型凭据（Nex、SII/Qwen 等）。
- 该文件**只保留在本地，禁止提交**；`.gitignore` 已加入 `LLM_used.md` / `LLM_used*`。
- 不要在 `configs/`、`results/`、脚本、命令行参数、日志或聊天中复制 key。
- 运行脚本通过隐藏输入（`scripts/start_*_secure.py`）或进程环境变量读取凭据，例如 `PA_BENCH_ALT_KEY`、`INF_API_KEY`；脚本不会从 `LLM_used.md` 自动读取。
- 轮换或新增模型时只修改这一处；如果误提交过，先轮换 key，再 `git rm --cached LLM_used.md`。

---

## 1. 目录结构

```text
PA-bench/
├── README.md                     # 本文件
├── LLM_used.md                   # 模型凭据总表（本地，禁止提交）
├── .gitignore
├── configs/                      # 运行配置（如 vita.yaml）
├── patches/                      # 上游适配补丁（如 vita-adaptation.patch）
├── upstream/                     # 四套官方 bench 源码（只读，gitignored）
│   ├── FingerTip-20K/
│   ├── LaMP/
│   ├── Twin-2K-500-Mega-Study-main/
│   └── VitaBench-2.0/
├── data/                         # 数据快照（gitignored，除两个冻结清单）
│   ├── fingertip-screenshots/
│   ├── lamp/
│   ├── mega/
│   ├── models/
│   ├── twin/
│   └── vita/
├── scripts/                      # 共享入口、传输、评分、队列、安全启动
├── digital_twin_methods/         # 五个记忆方法的统一适配层（非实验包）
│   ├── methods.py
│   ├── bench_inputs.py
│   ├── vita_adapter.py
│   ├── upstream/                 # 运行时官方源码
│   ├── models/                   # 本地编码器
│   ├── .deps/                    # 记忆 SDK 追加依赖
│   └── runtime/                  # 每用户运行状态
├── experiments/                  # 独立实验包
│   ├── fingertip/                # FingerTip 记忆方法入口（Mem0/O-Mem/GPG）
│   └── pgmem_cost/               # PGMem 原生成本 pilot
├── mega_stratified150/           # Mega 150 人分层实验（自包含）
├── isolated_abcd/                # A–D 离线决策实验（自包含）
├── diagnose/                     # P0 证据有效性诊断（自包含）
├── research_sources/             # 官方源码 pinned 快照（只读审计）
├── results/                      # 早期共享结果归档（gitignored，只读）
└── .screenshots/                 # 本地截图缓存
```

### 1.1 各目录用途

| 目录 | 用途 | 结果/是否入库 |
|---|---|---|
| `upstream/` | 四套官方 bench 原始源码，只读；修改通过 `patches/` 或 `research_sources/` | gitignored |
| `data/` | LaMP/Mega/Twin/FingerTip/Vita 数据与本地模型 | gitignored，仅 `initial_eval_set_v1.json`、`memory_eval_subset_v1.json` 入库 |
| `scripts/` | 共享入口、Nex 传输、官方评分、队列、恢复、安全启动；不存放实验结果 | 入库 |
| `digital_twin_methods/` | 五个记忆方法的统一工厂、官方源码与输入适配；不是实验包 | 代码入库，`.deps`/`models`/`runtime` 本地 |
| `experiments/fingertip/` | 当前 FingerTip 两方法入口（Mem0、O-Mem；GPG 适配已保留） | 包入库；历史结果在根 `results/` |
| `experiments/pgmem_cost/` | PGMem 原生 PersonaMem/ImplexConv 成本 pilot | 包入库，产物在包内 |
| `mega_stratified150/` | Mega 150 人分层预测（Empty/Full/BM25/Mem0/O-Mem） | 代码与三文件结果包入库 |
| `isolated_abcd/` | Twin/Mega 上的 A–D 离线决策实验 | 代码与 `runs/` 入库 |
| `diagnose/` | FingerTip/Mega 的 P0 证据诊断（写入/读取/使用） | 代码与 `runs/` 入库 |
| `research_sources/` | mem0/O-Mem/pgmem 的 pinned 官方源码，用于版本审计 | 入库，只读 |
| `results/` | 早期共享结果归档（按 bench/method/日期） | gitignored，只读 |
| `configs/` | 运行配置（目前为 `vita.yaml`） | 入库，不含凭据 |
| `patches/` | 上游适配补丁（目前为 Vita） | 入库 |
| `LLM_used.md` | 所有模型凭据 | **禁止提交** |

---

## 2. 四套 benchmark

| Bench | 上游 | 数据 | 主要入口 | 说明 |
|---|---|---|---|---|
| FingerTip-20K | `upstream/FingerTip-20K` | `data/fingertip-screenshots/` | `scripts/fingertip*.py`、`experiments/fingertip/` | 依据前 20 条手机历史预测当前意图；0 截图档 |
| LaMP 1/2/3/4/5/7 | `upstream/LaMP` | `data/lamp/LaMP_{1,2,3,4,5,7}` | `scripts/lamp.py`、`lamp_bm25.py`、`run_lamp_*.py` | 个性化分类/生成；官方评分 |
| Twin-2K-500 / Mega-Study | `upstream/Twin-2K-500-Mega-Study-main` | `data/twin/`、`data/mega/` | `scripts/mega.py`、`mega_scoring.py`、`mega_stratified150/`、`isolated_abcd/` | 用 Twin 历史预测 Mega 新问卷；只计单选题 |
| VitaBench 2.0 | `upstream/VitaBench-2.0` | `data/vita/` | `scripts/run_vita*.py`、`scripts/run_vita.ps1`、`configs/vita.yaml` | 个性化域多轮 agent；记忆类型 null/groundtruth/full_context/rewrite/rag |

`upstream/` 与 `data/` 默认不入库；需要改动上游时，补丁放 `patches/`，不要把修改直接写进 `upstream/`。

---

## 3. 记忆方法层：`digital_twin_methods/`

统一入口是 `digital_twin_methods.methods.create(method, **kwargs)`，返回同一个 `update / retrieve` 接口。

| 方法 | 来源 | 代码位置 | 说明 |
|---|---|---|---|
| `gpg` | 论文 §3/§5.2 重写 | `digital_twin_methods/methods.py`（`class GPG`） | 画像 + 原文证据；各 bench 有独立引导语 |
| `alignxplore_plus` | AlignX-Family 官方 | `digital_twin_methods/upstream/AlignX-Family` | 官方 prompt 函数；需专用 checkpoint |
| `pgmem` | pgmem 官方 | `upstream/pgmem`；审计快照 `research_sources/pgmem-pinned` | PersonaMem 图/更新器/检索器 |
| `omem` | O-Mem 官方 | `upstream/O-Mem`；补丁 `omem-compat.patch` | working/episodic/persona 三段记忆 |
| `mem0` | mem0 v0.1.94 | `upstream/mem0`；审计快照 `research_sources/mem0-pinned` | ADD/UPDATE/DELETE/NONE 向量记忆 |

补充：

- `bench_inputs.py` 统一构造 LaMP/Mega/FingerTip/Vita 的可见历史；`vita_adapter.py` 把方法接到 Vita。
- 方法层只负责产生记忆上下文；最终 prompt、题目格式和评分仍由各 bench 入口负责。
- `research_sources/` 是 pinned 审计副本，不是运行时导入源；运行时使用 `upstream/`。
- `digital_twin_methods/.deps` 只追加记忆 SDK，不能覆盖运行时已有包。

---

## 4. Python 环境

| 环境 | Python | 归属 | 用途 |
|---|---|---|---|
| `.fingertip-venv/` | 3.13.9 | FingerTip 记忆入口 | `experiments/fingertip` 的规范运行环境 |
| `.retrieval-venv/` | 3.13.9 | LaMP/Mega 检索与基线 | LaMP raw、Mega BM25、isolated 本地读取器 |
| `.mega-venv/` | 3.11.7 | Mega / isolated | Mega 数据、`mega_stratified150`、`isolated_abcd`；NumPy 1.26 |
| `.mega-tools-venv/` | — | Mega 工具链 | Mega 辅助工具，不与运行环境混用 |
| `.venv/` | — | Vita | Vita CLI / 兼容环境 |
| `digital_twin_methods/.deps/` | — | 方法层 | 记忆 SDK 追加依赖，不是独立 venv |

规则：

- 一个实验包只用一个环境；不要把 A 组的包装进 B 组。
- 运行入口尽量用 `-E` 忽略继承的 `PYTHONPATH`，再显式追加 `.deps` 或 `scripts`。
- 新增依赖前先确认归属环境；不要把编译包跨 Python 版本复制。

---

## 5. 快速开始

```powershell
# FingerTip：离线自检（不调用模型）
.\.fingertip-venv\Scripts\python.exe -E -X utf8 -B experiments\fingertip\runtime.py --doctor
.\.fingertip-venv\Scripts\python.exe -E -X utf8 -B experiments\fingertip\runtime.py --check
.\.fingertip-venv\Scripts\python.exe -E -X utf8 -B experiments\fingertip\test_preparation.py

# LaMP 基线（需要隐藏输入凭据）
.\.retrieval-venv\Scripts\python.exe -X utf8 -B scripts\run_lamp_baselines_nex26.py --help

# Mega 分层实验：先核验冻结数据，再运行
.\.mega-venv\Scripts\python.exe -X utf8 -B mega_stratified150\freeze.py
.\.mega-venv\Scripts\python.exe -X utf8 -B mega_stratified150\run.py --run

# isolated A–D：只跑离线 smoke
.\.mega-venv\Scripts\python.exe -X utf8 -B isolated_abcd\cli.py smoke

# P0 诊断：只冻结/核验本地 manifest
.\.mega-venv\Scripts\python.exe -X utf8 -B diagnose\freeze_pilot.py
```

需要模型调用的命令，凭据输入方式见各包 README；不要把 key 写进命令行。

---

## 6. 结果与报告

- 单次实验：`<experiment>/results/<run-id>/` 或 `<experiment>/runs/<run-id>/`。
- 至少保留：`status.json`（状态/计数）、`predictions.jsonl`（逐题）、`scores.json`（指标）、汇总报告。
- 报告文件名用日期 + 序号：`YYYYMMDD-NN-<主题>.md`；放在实验包内，或在根目录仅放跨实验汇总。
- 根 `results/` 只用于历史归档；不要新增。它的子目录按 `<bench>-<method>-<model>-<date>` 命名。
- 结果是否入库由实验包决定；大数据、原始模型输出和缓存默认不入库，只提交可审计的 summary/report。

---

## 7. Git 与安全

- `.gitignore` 已忽略：`.venv*`、`data/*`（两个冻结清单除外）、`results/`、`upstream/`、`.env`、`*.local.*`、`__pycache__/`、`LLM_used.md`。
- `research_sources/` 入库，用于固定官方版本；`upstream/` 不入库，保持可替换。
- 不要在 issue、日志、截图、提交信息中粘贴 `LLM_used.md` 的内容。
- 如果凭据误入版本库：立即轮换，再清理历史；仅 `git rm --cached` 不能消除已泄露的 key。
- 修改上游行为时使用 `patches/` 或方法层适配，不要直接改 `upstream/` 中的原始文件。
