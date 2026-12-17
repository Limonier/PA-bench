# Mega-Study 完整历史独立检索

从冻结的 mega150-v1 清单按原序取 repeat、transfer、novel 各前两题。repeat 和 transfer 共享用户。所有输入限于清单内该用户的合法历史。查询由当前题干和全部选项组成。选取和答题均未使用目标题的金标、证据标注或分层名。

BM25 复用项目 lexical 函数。另一组对每条历史的题干和本人实际回答，用本地 RoBERTa-large 掩码模型计算回答 Yes 与 No 的对数概率差，按降序独立取前 5 或 25 条。分数相同时按历史原序排列。两组均将所选原题干和实际回答按原序送入同一冻结的 RoBERTa-large。答题器以选项字母为单词完形填空，在合法字母中选得分最高者。超出上下文的材料按 token 顺序分段，每段附完整当前题干和选项，平均各段的对数概率。这样覆盖全部所选文字，但不同段不能彼此注意。没有为该任务微调模型。

使用项目 .retrieval-venv 中的 Python 运行 experiment.py，再运行 summarize.py。results.json 含逐题证据 ID、选项下标（从 0 开始）、计时与读入历史 token。summary.json 中 fixed/broken 为相对同条数 BM25 的改对/改错，mean_overlap 指两组平均共有的记录条数。检索计时仅包含模型已载入后的检索，用同一次排序读取两个 k。未把构建和载入模型的时间计入。
