# isolated_abcd 实验报告（A–D 离线决策实验）

- 日期：2026-11-30
- 范围：`isolated_abcd` 实验包
- 性质：离线、本地冻结读取器/条件 logit，不调用 Nex 主实验
- 结果根目录：`isolated_abcd/runs/`

---

## 1. 实验目的

验证“把用户历史/画像以不同方式选择、结构化、校准后，是否能提升个体决策预测”，并把问题拆成四个可独立复现的实验：

- **A**：应该揭示哪些历史问答，才能最好地预测同一用户在新问卷上的选择？
- **B**：同一用户两波问卷之间，哪些信息能提升复测预测？
- **C**：在带菜单的选择题中，个人效用、菜单特征、画像交互各自贡献多少？
- **D**：跨用户的学习率是否能迁移到新用户的学习曲线？

所有实验只使用当前可见历史；标签只在评分阶段使用。

---

## 2. Bench 与实验矩阵

| 实验 | Bench / 数据 | 任务 | 样本 | 读取器 | 状态 |
|---|---|---|---|---|---|
| A（A2 主结果） | Twin `full_persona` → Mega `context_effects`/`default_eric` | 从历史问答中选题，预测 Mega 单选 | 232 用户 / 1029 行 | `roberta-large` masked + BM25 | complete |
| A（小样本复现） | 同上 | 同上 | 113 用户 / 503 行 | 同上 | complete |
| B | Twin `wave_split` | 早期波 → 后期波复测 | 72 用户 / 432 行 | `roberta-large` masked | complete |
| C（C4 主结果） | Mega `context_effects` 的 Bin/Attr/Comp 单选 | 菜单选择 | 193 用户 / 579 行 | 条件 logit（0 次模型调用） | complete |
| C（早期/变体） | 同上 | 同上 | 100 用户 / 300 行；C2/C3 为 193/579 | 条件 logit / 冻结读取器 | complete |
| D | Cross-Psych-101 | 学习率迁移 | — | 共享/个人/打乱学习率 | **未运行** |
| Mega 三基线（主项目参照） | Mega `context_effects` | 3 道单选题 | 100 用户 / 300 行 | Nex2.6 none | complete |

说明：
- A/B 的读取器是本地 `roberta-large` 掩码模型（A2 共 5,100 次模型调用、约 4,003 秒；B 共 2,357 次、约 1,417 秒）。
- C 使用条件 logit 与菜单特征，`model_calls=0`，不是 LLM 推理。
- Mega 三基线来自主项目 `results/mega-three-baselines-nex26-none-20261127`，与本包共用输入口径，但模型是 Nex2.6，不能与 A/B/C 的本地读取器直接合表。

---

## 3. 基线与比较方法

### 3.1 A：历史选题

| 方法 | 含义 |
|---|---|
| `empty` | 不揭示历史 |
| `fixed@k` | 按问卷顺序揭示前 k 题（k=1/3/5/10） |
| `random@k` | 随机揭示 k 题，同一用户序列固定 |
| `relevant@k` | 按 BM25 相关性选 k 题 |
| `information@k` | 最大化参考组回答熵 |
| `adaptive@k` | 在与当前回答一致的分支上选题 |
| `uncertainty@k` | 选择预测不确定性最高的题 |
| `matched@3` | 相近他人的三题证据 |

基准：`fixed@3`；`empty` 作为无历史下界。

### 3.2 B：Twin 两波复测

| 方法 | 含义 |
|---|---|
| `fixed` | 固定基线 |
| `personal` | 用开发用户训练“能否重复”分类器 |
| `temperature` | 校准温度 + 全局/分层混合 |
| `reference` | 参考组答案 |
| `adaptive` | 自适应选择 |
| `matched` | 相近他人 |
| `copy_previous` | 直接复制上次同题选择 |
| `personal_seen` | 在已见题面上的个人模型（诊断用，不是独立泛化） |

基准：`fixed`。

### 3.3 C：Mega 菜单选择

| 方法 | 含义 |
|---|---|
| `shared` | 全体共享效用 |
| `independent` | 每人独立效用 |
| `personal` | 画像的固定哈希投影 |
| `hash` / `semantic` | 画像哈希 / 语义特征 |
| `structured` / `structured_c2` | 结构化菜单与画像特征 |
| `hybrid` | 结构化 + 画像交互 |
| `decision_domains` | 决策域特征 |
| `raw` | 冻结读取器直接读整组菜单 |
| `whole_menu` / `matched_menu` | 冻结读取器读全菜单 / 匹配菜单 |
| `joint` / `conditional` / `structured_full` / `conditional_shuffled` | 联合/条件/完整结构化/打乱对照 |

基准：`shared`。

### 3.4 Mega 三基线

| 方法 | 含义 |
|---|---|
| `empty` | 不给历史 |
| `direct` | 历史直接放入 prompt |
| `bm25` | 检索 top-k 历史 |

基准：`direct`。

---

## 4. 结果

### 4.1 A：固定揭示 5 题有小幅正收益，复杂选题策略没有超过它

A2（232 用户 / 1029 行，vs `fixed@3`）：

| 方法 | Agreement | NLL | 每百题净改善 | 95% CI | 改正/改错 |
|---|---|---|---|---|---|
| `empty` | 0.3276 | 0.9015 | -5.57 | [-9.61, -1.21] | 147 / 210 |
| `fixed@1` | 0.3776 | 0.9607 | -0.57 | [-3.51, 2.11] | 92 / 98 |
| `fixed@3` | 0.3833 | 0.9406 | 0.00 | — | 0 / 0 |
| **`fixed@5`** | **0.4095** | **0.9261** | **+2.61** | **[0.22, 4.94]** | 84 / 61 |
| `fixed@10` | 0.3879 | 0.9180 | +0.46 | [-0.92, 1.90] | 35 / 31 |
| `random@1` | 0.3448 | 0.9643 | -3.85 | [-7.08, -0.73] | 106 / 147 |
| `random@5` | 0.3739 | 0.9444 | -0.95 | [-4.18, 2.37] | 124 / 138 |
| `relevant@5` | 0.3914 | 0.9226 | +0.80 | [-2.46, 4.12] | 140 / 136 |
| `uncertainty@10` | 0.3540 | 0.9426 | -2.93 | [-5.65, -0.04] | 72 / 106 |

A 小样本复现（113 用户 / 503 行）：

| 方法 | Agreement | 每百题净改善 | 95% CI |
|---|---|---|---|
| `empty` | 0.3183 | -6.08 | [-12.18, 0.29] |
| `fixed@3` | 0.3791 | 0.00 | — |
| `fixed@5` | 0.4130 | +3.39 | [-0.18, 7.02] |
| `information@5` | 0.3979 | +1.89 | [0.18, 3.60] |
| `adaptive@10` | 0.4032 | +2.42 | [-0.86, 5.66] |

解读：
- `fixed@5` 在两个样本上都最好，但只有 A2 的区间排除 0（+2.61，CI 0.22–4.94）；复现实验区间跨 0。
- `information`/`adaptive` 没有稳定超过 `fixed@5`；`uncertainty` 反而显著低于 `fixed@3`。
- 揭示历史本身明显优于 `empty`（A2 `empty` 为 -5.57/100）。

### 4.2 B：Twin 复测没有可用的个人化增益

72 用户 / 432 行，vs `fixed`：

| 方法 | Agreement | NLL | Brier | 每百题净改善 | 95% CI |
|---|---|---|---|---|---|
| `fixed` | 0.3542 | 1.3280 | 0.6997 | 0.00 | — |
| `personal` | 0.3565 | 1.3310 | 0.7012 | +0.23 | [-0.93, 1.39] |
| `temperature` | 0.3565 | 1.2347 | 0.6721 | +0.23 | [-0.93, 1.39] |
| `reference` | 0.3125 | 1.3507 | 0.7072 | -4.17 | [-9.49, 1.62] |
| `adaptive` | 0.3380 | 1.3251 | 0.6960 | -1.62 | [-5.33, 2.08] |
| `matched` | 0.3519 | 1.3343 | 0.7025 | -0.23 | [-4.17, 3.70] |
| `copy_previous` | **0.6551** | 9.5301 | 0.6898 | —（平凡复制，不参与净改善） | — |
| `personal_seen` | 0.3981 | 1.2816 | 0.6826 | -25.69 | [-31.48, -19.44] |

解读：
- `personal`/`temperature` 只有 +0.23/100，区间跨 0；自适应选择反而更差。
- `copy_previous` 准确率高，但 NLL 9.53，属于“直接复制上次答案”的平凡强基线，不是个人化建模。
- `personal_seen` 在已见题面上准确率 0.3981，但净改善 -25.69，不能视为泛化增益。
- 12 用户小样本里 `adaptive` 曾 +6.94（CI 1.39–13.89），扩到 72 用户后消失，属于小样本波动。

### 4.3 C：结构化菜单特征是唯一稳健的正收益

C4（193 用户 / 579 行，vs `shared`）：

| 方法 | Agreement | NLL | Brier | 每百题净改善 | 95% CI | 改正/改错 |
|---|---|---|---|---|---|---|
| `shared` | 0.5596 | 0.7803 | 0.5162 | 0.00 | — | 0 / 0 |
| **`structured_c2`** | **0.5924** | **0.7604** | **0.5006** | **+3.28** | **[0.69, 6.04]** | 33 / 14 |
| `decision_domains` | 0.5769 | 0.7607 | 0.5015 | +1.73 | [-0.17, 3.80] | 21 / 11 |
| `shuffled` | 0.5527 | 0.7873 | 0.5235 | -0.69 | [-2.94, 1.55] | 17 / 21 |

C3 变体（193 / 579）：

| 方法 | Agreement | 每百题净改善 | 95% CI |
|---|---|---|---|
| **`hybrid`** | **0.5976** | **+3.80** | **[0.86, 6.91]** |
| `structured_full` | 0.5924 | +3.28 | [0.52, 6.22] |
| `joint` | 0.5838 | +2.42 | [-0.35, 5.18] |
| `conditional` | 0.5803 | +2.07 | [-1.04, 5.35] |
| `conditional_shuffled` | 0.5475 | -1.21 | [-4.15, 1.90] |

早期 C 与 C2 的对照：

| 方法 | 样本 | Agreement | 每百题净改善 | 95% CI |
|---|---|---|---|---|
| `personal` | 100 / 300 | 0.5867 | +1.67 | [-1.33, 5.00] |
| `hash` | 193 / 579 | 0.5769 | +1.73 | [-0.52, 3.97] |
| `semantic` | 193 / 579 | 0.5630 | +0.35 | [-1.39, 2.07] |
| `raw`（冻结读取器读整组菜单） | 193 / 579 | 0.2660 | -29.36 | [-35.23, -23.66] |
| `whole_menu` | 100 / 300 | 0.2533 | -31.67 | [-39.34, -23.33] |
| `independent` | 100 / 300 | 0.4133 | -15.67 | [-27.33, -4.66] |

解读：
- `structured_c2` / `hybrid` 是唯一在 95% 区间上稳定为正的改进（+3.28 / +3.80）。
- `decision_domains` 方向为正但不显著；`joint`/`conditional` 也未过 0。
- `raw`、`whole_menu`、`independent` 大幅负向，说明“把整组菜单/全部历史直接交给冻结读取器”不是有效方法；收益来自结构化特征，而不是信息量本身。
- `shuffled` 为负，说明结构化特征不是随便打乱就能产生效果。

### 4.4 AC3：历史改善校准，但不改变 top-1

193 用户 / 579 行：

| 方法 | Agreement | NLL | Brier |
|---|---|---|---|
| `empty` | 0.5596 | 0.7803 | 0.5162 |
| `full_history` | 0.5596 | **0.7748** | 0.5124 |
| `active@10` | 0.5596 | 0.7804 | 0.5165 |
| `fixed@10` | 0.5596 | 0.7790 | 0.5154 |

`full_history vs empty`：NLL 改善 -0.00544（95% CI -0.00813 至 -0.00277），准确率变化 0。即：历史能改善概率校准，但在当前读取器下不足以改变最高分选项。

### 4.5 Mega 三基线（主项目参照）

100 用户 / 300 行，Nex2.6 none：

| 方法 | 完成用户 | 用户宏平均准确率 | 全期望口径 | vs `direct`（pp） | 95% CI |
|---|---|---|---|---|---|
| `empty` | 94 / 100 | 0.5426 | 0.5100 | +4.96 | [-1.42, 11.35] |
| `direct` | 100 / 100 | 0.4967 | 0.4967 | 0.00 | — |
| **`bm25`** | 98 / 100 | **0.5918** | 0.5800 | **+9.52** | **[3.74, 15.65]** |

分题型（官方评分，n=94/100/98）：

| 题型 | `empty` | `direct` | `bm25` |
|---|---|---|---|
| `choice_target_binary` | 0.4255 | 0.5300 | 0.5714 |
| `choice_target_attraction` | 0.6489 | 0.6000 | 0.7041 |
| `choice_target_compromise` | 0.5851 | 0.4900 | 0.5408 |

解读：
- `bm25` 相对 `direct` +9.52pp，区间排除 0，是稳定的正向结果。
- `direct`（历史直接入 prompt）反而低于 `empty` 4.96pp（区间跨 0）；“把全部历史直接塞进 prompt”没有优势，检索式历史才有效。
- `empty` 只有 94 个完成用户，`bm25` 98 个；比较时使用完成用户口径，全期望口径另列。

### 4.6 D：未运行

- Cross-Psych-101 的 `train/test` 数据已在 `isolated_abcd/local/cross/` 准备好。
- 没有 `runs/*D*` 结果；`two_armed_bandit`/`restless_bandit`/`correlated_bandit` 的正式运行尚未执行。
- 因此本报告不给出 D 的任何数值结论。

---

## 5. 结论

1. **C 的结构化菜单特征是唯一稳健的正收益**：`structured_c2` +3.28pp（CI 0.69–6.04），`hybrid` +3.80pp（CI 0.86–6.91）；`decision_domains`、`joint`、`conditional` 未过 0。
2. **A 的选题策略收益有限**：`fixed@5` 在 232 用户上 +2.61pp（CI 0.22–4.94），但 113 用户复现为 +3.39pp（CI 跨 0）；`information`/`adaptive` 没有稳定超过固定揭示，`uncertainty` 显著更差。
3. **B 没有可用的个人化增益**：`personal`/`temperature` +0.23pp（CI 跨 0），`adaptive` 为负；`copy_previous` 的高准确率是平凡复制，不是建模能力。
4. **Mega 上检索优于直塞**：`bm25` 比 `direct` +9.52pp（CI 3.74–15.65）；`direct` 甚至低于 `empty` 4.96pp（不显著）。
5. **D 尚未运行**，不能给出跨用户学习率迁移的结论。
6. **A/B/C 与主项目 Nex 结果不可直接合表**：A/B 是 `roberta-large` 掩码读取器，C 是条件 logit，Mega 三基线是 Nex2.6；三套读取器/样本不同。

---

## 6. 限制

- **读取器不同**：A/B 为本地 `roberta-large` 掩码模型，C 为条件 logit，Mega 为 Nex2.6；同一指标不能跨读取器直接比较。
- **样本不同**：A2 232 用户/1029 行；A 113/503；B 72/432；C4 193/579；C 100/300；Mega 100/300（empty 94、bm25 98 完成）。小样本结果（如 B 的 12 用户 `adaptive` +6.94）未复现。
- **区间口径**：A/B/C 的 CI 为用户配对 bootstrap；除 Mega 外未做 familywise 校正，多个方法比较时应视为探索性。
- **C 的负向结果**：`raw`/`whole_menu`/`independent` 是冻结读取器/独立效用失败，不等价于“历史有害”。
- **形式化方法包未评分**：`mega_method_formal_100x60_v1.json`、`mega_method_preliminary_20x60_v1.json`、`mega_cost_pilot_2x60_v2.json`、`twin_method_test72_v1.json` 是输入包；`runs/next-stage-method-p0-20261126` 日志显示 M01 重试并出现 Nex DNS 解析失败，未形成可引用的正式方法成绩。

---

## 7. 产物

| 内容 | 路径 |
|---|---|
| A2 主结果 | `isolated_abcd/runs/20261126T000737999135Z-A2/summary.json` |
| A 小样本复现 | `isolated_abcd/runs/20261125T084128640084Z-A/summary.json` |
| B 主结果 | `isolated_abcd/runs/20261125T133619659966Z-B/summary.json` |
| C4 主结果 | `isolated_abcd/runs/20261126T045339936800Z-C4/summary.json` |
| C3 变体 | `isolated_abcd/runs/20261126T023017796829Z-C3/summary.json` |
| C2 变体 | `isolated_abcd/runs/20261126T011649303716Z-C2/summary.json` |
| AC3 校准对照 | `isolated_abcd/runs/20261126T045558482014Z-AC3/contrasts.json` |
| Mega 三基线 | `results/mega-three-baselines-nex26-none-20261127/combined-100u/final_report.json` |
| 方法输入包 | `isolated_abcd/mega_method_formal_100x60_v1.json`、`mega_method_preliminary_20x60_v1.json`、`mega_cost_pilot_2x60_v2.json`、`twin_method_test72_v1.json` |
| 设计说明 | `isolated_abcd/README.md` |

---

## 8. 复现入口

```powershell
$py = '.\.mega-venv\Scripts\python.exe'

# 冒烟
& $py -B isolated_abcd\cli.py smoke

# A / B / C / D（示例；正式运行需按 README 锁定 reader 与模型）
& $py -B isolated_abcd\cli.py run A --studies context_effects default_eric --holdout default_eric --reader bm25
& $py -B isolated_abcd\cli.py run B --reader bm25
& $py -B isolated_abcd\cli.py run C --reader bm25
& $py -B isolated_abcd\cli.py run D --source two_armed_bandit --reader bm25
& $py -B isolated_abcd\cli.py run D --source restless_bandit --reader bm25
```

正式结果只写入 `isolated_abcd/runs/<时间戳>-<实验>/`；`status=incomplete` 时不应把部分输出当作正式结果。
