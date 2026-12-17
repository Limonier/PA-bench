# Twin Wave Split：动态画像更新实验（Wave 1 → Wave 4）

独立实验包；不修改原始主实验、原始评测结果或 Wave Split 数据。

## 数据和时间边界

- 100 道复测题、50 名用户。每人同一类矩阵内一题稳定、另一题变化至少两个等级；风险及收益各 25 人。目标的 Wave 4 答案只有 gold.json 持有。
- T0：Wave 1 风险与收益矩阵同页完成后。初始历史共 89 个结构化记录（含问卷上下文，约 82 个带 Answers 的记录），包含第一次真实选择。
- Update 1：Wave 1 同页后剩余的 1 个记录（QID290）+ Wave 2 的 63 个记录。
- Update 2：Wave 3 的 83 个记录 + Wave 4 复测矩阵之前的全部 18 个可用记录。
- T2 限定在 Wave 4 目标页之前，整页 QID288/289 均排除；同页内答题时间不可观测，不能使用其他矩阵行的 Wave 4 答案作为历史。保留 Matrix、自由文本、数值等原始字段，不做抽样和相关性过滤；记录数不是矩阵子题数。
- “全部”指公开 Wave Split 在该区间提供的实际记录。问卷流程以 source 中的官方下载问卷为依据，而非将分组后的 JSON 当作真实时间序列。未入公开 persona 数据的行政同意/质量检查及未实现随机分支不构造为用户历史。没有个体逐题时间戳，故不推断同页顺序。

官方数据：https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500  
官方论文：https://arxiv.org/html/2505.17479v1  
问卷来源版本：f883165a3026fde855dfd448e0cd16443ab257b6

## 条件和调用

| 条件 | 历史 |
|---|---|
| empty | 无 |
| raw_t0 | 初始完整原始记录 |
| raw_t2 | 初始及两次更新的完整原始记录 |
| mem0_t0 | 初始原子事实画像 |
| mem0_t2 | 经过两次增量更新的画像 |

每个用户一次初始化、两次批量增量更新（每阶段仅一次正常 Qwen 调用，失败重试除外）。状态不依赖目标题；Qwen3.8-27B none 输出 ADD/UPDATE/DELETE/NONE 操作，带真实来源记录 ID，本地应用且持久化，不每次重写整个画像。预测时复用旧实验本地 MiniLM 模型按语义选择 12 条事实；Nex-N2.6-W8A8 medium 输出选项序号。10 并发，不设置 max_tokens，独立请求上下文。SSL/DNS/网络连接等异常最多四次尝试；连续 300 秒无 token 则标记失败，后续条件继续。复用上一轮 endpoint 配置、现有 Python 环境和模型文件，不复制或读取凭据，执行正式实验时从环境变量或隐式输入读取。

正常计划共 150 次画像调用及 500 次预测调用。两次更新仅输出变更，输入侧保留完整时间区间；实际速度必须由实验测量。

## 操作

在 PA-bench 根目录执行以下离线命令（不会读取凭据或发送模型请求）：

```powershell
.mega-venv\Scripts\python.exe -X utf8 -B mega_wave_mem0_dynamic\run.py
```

如需重新提取冻结数据（无模型调用）：

```powershell
.mega-venv\Scripts\python.exe -X utf8 -B mega_wave_mem0_dynamic\build_dataset.py
```

**仅在正式授权运行时**添加 `--run --run-id wave100-v1`。同一 run-id 可继续失败或未完成的阶段，已成功的画像与预测维持不变。

## 结果

每次实验写入 results/<run-id>/，包括 accuracy_report.json（准确率、标准化 ordinal 1-MAD/range、有效分母、稳定/变化分层、配对前后转移与收益）、answers_by_question.json（100题各条件答案/状态）及 memory_intermediates.zip（50 用户的全部状态/patch、与100题的映射及检索记录）。判分不需要额外 LLM；不将缺失结果当作正确，报告有效预测和配对分母以避免误读。原子事实中心的 Mem0 是功能迁移版本，不声称与官方完整实现逐行一致。
