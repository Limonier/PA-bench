"""Prepare validated corrected results and bounded text attachments for Notion."""
import argparse,hashlib,json
from pathlib import Path
from publish_bundle import table
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'runs/qwen38-nex26-20261201';OUT=BASE/'corrected-v2';PUB=OUT/'notion-publication'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def prepare():
 assert read(OUT/'status.json')['stage']=='complete'
 assert read(OUT/'retrieval-rescore-status.json')['stage']=='complete'
 scores=read(OUT/'scores.json');allanswers=[]
 for b,n in [('longmemeval',120),('locomo',1986)]:
  data=rows(OUT/'answers'/b/'answers.jsonl');assert len(data)==n and len({x['qid'] for x in data})==n and all(x['prediction'].strip() for x in data)
  allanswers.extend(data)
  retrieval=rows(OUT/'retrieval'/b/'retrieval.jsonl');assert len(retrieval)==n*13 and len({(x['qid'],x['variant']) for x in retrieval})==n*13
 judgments=[read(p) for p in (OUT/'judgments').glob('*.json')];assert len(judgments)==120 and all(x['judgment'] in ['yes','no'] for x in judgments)
 reruns=[read(p) for p in (OUT/'reruns').glob('*.json')];assert len(reruns)==4 and all(x['finish_reason']=='stop' and x['prediction'].strip() for x in reruns)
 report=f'''# PGMem 补齐与重评版 corrected-v2

更新：<date start="2026-12-02" />。本轮完整图130张，答案2106份，均非空；LongMemEval语义判分120份均有效，检索消融27378条完整且无重复。原始结果未覆盖。模式名称按客户端请求参数记录，不宣称服务端实际推理token为0。

## 协议与边界

- 建图 Qwen3.8-27B（enable_thinking=false），答题 Nex-N2.6-W8A8 medium，temperature=0。强制 Tailscale，连接复用，失败原请求持续重试，连续失败超过5次弹窗。
- 原始答题2106次中4次达到4096 token预算且无正文。本轮仅这4题取消客户端 max_tokens，维持原题、模型、推理强度和提示词，并按原问题顺序回放检索以恢复检索计数。其余2102份预测逐条保留。当前补齐版与原始4096预算快照分别保存，不能假称预算协议完全一致。
- LongMemEval：冻结120题，至多12个会话；先保留金标证据再补干扰会话，属于证据辅助的缩减协议，不是官方完整S版本。
- LongMemEval评分：原版 EM/F1 仅作补充；本次按官方 get_anscheck_prompt 模板用 Qwen3.8-27B 关闭thinking判yes/no。是替代裁判成绩，不是官方GPT-4o成绩。
- LoCoMo：10段双人对话、1986题共用10张图；speaker_a映射用户，speaker_b映射助手。修正 category 1/2/3/4/5 为多跳/时间/开放域/单跳/对抗。
- LoCoMo评分：使用下载的官方评分函数，含词干化、多跳分项F1、开放域标答处理、对抗题拒答规则。保留原来的自由作答提示词，未改成作者的对抗选择题生成，因此属于官方评分规则作用于适配后的预测，不宣称完整官方端到端复现。
- 444道对抗题无普通answer字段，不能算数据损坏，也不与空预测比对得满分；对抗题按官方规则单独判分，词法EM/F1置空。
- 13种检索消融均复用完整图。画像/事件删除是建图后裁剪，不等同建图时消融；本轮没有同协议Empty/Raw基线，不据此宣称相对增益。
- 置信区间是当前脚本的题目级bootstrap，LoCoMo同对话题目相关，不是对话聚类稳健区间。

## LongMemEval 语义重评

总体正确率 **{scores['longmemeval_overall'][0]['judge_correct_mean']:.2%}**，95%区间 {scores['longmemeval_overall'][0]['judge_correct_ci']}。

{table(scores['longmemeval'],['qtype','n','judge_correct_mean','judge_correct_ci','f1_mean','exact_mean','contains_mean'])}

## LoCoMo 重评

总体混合规则分数 **{scores['locomo_overall'][0]['official_score_mean']:.2%}**，95%区间 {scores['locomo_overall'][0]['official_score_ci']}。普通题使用F1，对抗题使用二元拒答分，不统一称作准确率。

{table(scores['locomo'],['qtype','n','official_score_mean','official_score_ci'])}

## 检索消融重算

旧报告按node_scores等于0识别扩展节点不正确；新报告按实际种子节点及APS集合排除后，统计最终非种子节点覆盖的金标会话。graph_contrib是诊断覆盖指标，不是因果增益；pre_evidence_ratio是较早证据占比，不是真实过时记忆错误率。

{table(scores['retrieval_by_variant'],['bench','variant','n','session_recall_mean','pair_recall_mean','graph_contrib_mean','aps_contrib_mean','pre_evidence_ratio_mean','mean_n_final'])}

## 已知调用成本

下表为账本中已知成功响应的用量，含原有尝试。并发请求秒数相加不等于墙钟时间，网络中断未返回usage的费用未知；测试探针另存，不混入题目分母。

{table([dict(stage=k,**v) for k,v in read(OUT/'known-cost-summary.json').items()],['stage','calls','prompt_tokens','completion_tokens','summed_seconds'])}

## 4题补跑

{table(reruns,['bench','qid','finish_reason','seconds','prediction'])}

## 数据与复现

权威修正版本地路径：`C:/Users/朱汉文/PA-bench/pgmem_eval/runs/qwen38-nex26-20261201/corrected-v2`。原始版本保留在上一级目录。附件含逐题预测与分数、逐题裁判结论、完整汇总（包括分题型检索）、逐图构建时间及配置/来源哈希；不上传凭据或原始对话历史。

建图快照和缓存经过中断复用，build.json秒数不是独立从零耗时；其llm_calls=0是包装计数缺陷，不能当真实调用次数。货币单价未核实，不报货币费用。

官方来源：[LongMemEval评分模板](https://github.com/xiaowu0162/LongMemEval/blob/main/src/evaluation/evaluate_qa.py)、[LoCoMo评分代码](https://github.com/snap-research/locomo/blob/main/task_eval/evaluation.py)。
'''
 PUB.mkdir(exist_ok=True);(PUB/'report.md').write_text(report,encoding='utf8');attachments=[]
 def chunks(name,items):
  batch=[];size=0
  def flush():
   if batch:attachments.append(dict(filename=f'{name}-{sum(x["filename"].startswith(name+"-") for x in attachments)+1}.json',content=json.dumps(batch,ensure_ascii=False)))
  for item in items:
   n=len(json.dumps(item,ensure_ascii=False).encode())
   if batch and size+n>100000:flush();batch=[];size=0
   batch.append(item);size+=n
  flush()
 chunks('answers',allanswers);chunks('judgments',judgments)
 chunks('scores',[dict(section=k,**x) for k,v in scores.items() if isinstance(v,list) for x in v])
 builds=[dict(bench=b,graph=p.parent.name,n_pairs=read(p)['n_pairs'],wall_seconds=read(p)['seconds'],node_counts=read(p).get('node_counts')) for b in ['longmemeval','locomo'] for p in (BASE/'build'/b).glob('*/build.json')]
 chunks('graph-costs',builds)
 chunks('known-costs',[read(OUT/'known-cost-summary.json')])
 chunks('provenance',[dict(config=read(ROOT/'config.json'),protocol=scores['protocol'],manifest_sha256=hashlib.sha256((OUT/'manifest.json').read_bytes()).hexdigest(),source_hashes=read(OUT/'scoring-source-hashes.json'))])
 for i,item in enumerate(attachments):
  assert len(item['content'].encode())<200*1024
  (PUB/f'attachment-{i}.json').write_text(json.dumps(item,ensure_ascii=False),encoding='utf8')
 doc=dict(title='PGMem｜LongMemEval＋LoCoMo｜补齐与重评 corrected-v2',marker='PGMem corrected-v2 qwen38-nex26-20261201',attachments=len(attachments));(PUB/'bundle.json').write_text(json.dumps(doc,ensure_ascii=False),encoding='utf8');return doc

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--get',type=int);p.add_argument('--report',action='store_true');a=p.parse_args()
 if a.get is not None:print((PUB/f'attachment-{a.get}.json').read_text(encoding='utf8'))
 elif a.report:print(json.dumps(dict(content=(PUB/'report.md').read_text(encoding='utf8')),ensure_ascii=False))
 else:print(json.dumps(prepare(),ensure_ascii=False))
