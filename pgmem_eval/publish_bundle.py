"""Validate complete outputs and prepare a credential-free Notion publication bundle."""
import argparse,collections,datetime,hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/qwen38-nex26-20261201'
PUB=OUT/'notion-publication'

def read(path):return json.loads(path.read_text(encoding='utf8'))
def lines(path):return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
def table(rows,columns):
 def cell(v):return str(v if v is not None else '—').replace('|','\\|').replace('\n',' ')
 return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']+['| '+' | '.join(cell(r.get(k)) for k in columns)+' |' for r in rows])

def prepare():
 assert read(OUT/'launcher.json')['stage']=='complete','Evaluation is not complete'
 config=read(ROOT/'config.json');manifest=read(ROOT/'manifest.json');scores=read(OUT/'scores.json')
 allanswers=[];overview=[];builds=[]
 for bench,n,graphs in [('longmemeval',120,120),('locomo',1986,10)]:
  answers=lines(OUT/'answers'/bench/'answers.jsonl');retrieval=lines(OUT/'retrieval'/bench/'retrieval.jsonl')
  assert len(answers)==n and len({r['qid'] for r in answers})==n,'Incomplete/duplicate answers'
  assert len(retrieval)==n*13 and len({(r['qid'],r['variant']) for r in retrieval})==n*13,'Incomplete/duplicate retrieval'
  files=list((OUT/'build'/bench).glob('*/build.json'));assert len(files)==graphs,'Incomplete graphs'
  for p in files:builds.append(dict(bench=bench,graph=p.parent.name,**read(p)))
  usable=[r for r in answers if str(r['gold']).strip() not in ('','None')]
  overview.append(dict(bench=bench,questions=n,answers=len(answers),graphs=graphs,gold_available=len(usable),empty_gold=n-len(usable),EM_all=round(statistics.mean(r['exact'] for r in answers),4),F1_all=round(statistics.mean(r['f1'] for r in answers),4),contains_all=round(statistics.mean(r['contains'] for r in answers),4),F1_gold_available=round(statistics.mean(r['f1'] for r in usable),4) if usable else None))
  allanswers.extend(answers)
 assert scores['answer_rows']==2106 and scores['retrieval_rows']==27378,'Score coverage mismatch'
 assert all(r.get('finish_reason')=='stop' and str(r.get('content','')).strip() for r in lines(ROOT/'cache/answerer_ledger.jsonl')),'Incomplete answer generation requires review before publication'
 transports={};usage={}
 for role in ['builder','answerer']:
  attempts=lines(ROOT/'cache'/(role+'_ledger_transport.jsonl'))
  legacy=lines(ROOT/'cache'/(role+'_ledger.jsonl'))
  transports[role]=dict(attempts=len(attempts),statuses=dict(collections.Counter(r['status'] for r in attempts)),summed_request_seconds=round(sum(r.get('seconds',0) for r in attempts),2),reused=sum(bool(r.get('connection_reused')) for r in attempts))
  usage[role]={k:sum(r.get('usage',{}).get(k,0) for r in legacy) for k in ['prompt_tokens','completion_tokens']}
 now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
 marker='PGMem qwen38-nex26-20261201'
 report=f'''# {marker}

完成核验时间：{now}。结果独立记录，不覆盖此前 LaMP、Mega 或 FingerTip 实验。

## 实验范围与口径

- 构图 Qwen3.8-27B，enable_thinking=false；答题 Nex-N2.6-W8A8，reasoning_effort=medium，temperature=0。以附件 config.json 与冻结 manifest 为准。
- LongMemEval：120题分层子集，每题至多12个会话，按金标证据保留证据会话并补充干扰会话。这是有证据辅助选择的缩减协议，并非官方完整 S 版本成绩。
- LoCoMo：10段完整双人对话，1986题，共用10张图；speaker_a 映射为用户、speaker_b 映射为助手，存在角色映射适配。
- 本次只有 PGMem；没有同协议 Empty/Raw 对照，不据此宣称相对基线增益。
- 13种变体为检索阶段消融，只有 full 图用于最终答题。删除画像/事件节点属于建图后的裁剪，不等同于官方构图阶段消融。
- 答案采用本地规范化 EM、Token-F1、包含率，属于补充评分；没有调用官方 LongMemEval LLM 裁判。LoCoMo 各题型统一词法评分也不能称作完整官方评分，尤其对抗题缺失 gold 与开放域题须单列解释。
- Bootstrap 区间为当前评分器的题目级重采样；LoCoMo 同对话题目相关，不能把该区间当作对话聚类稳健区间。
- 历史、缓存、完整图存在暂停与恢复复用。建图耗时不是独立从零延迟；build.json 内 llm_calls=0 是包装器计数缺陷，调用次数请以请求账本统计为准。
- 网络最终强制 Tailscale，复用连接并流式记录阶段耗时；非预算异常持续重试，超过5次弹窗告警，属于本轮追加授权协议。较早网络失败与旧链路成本另有记录，不与新传输账本混为首轮统计。

## 完成率与答案汇总

{table(overview,['bench','questions','answers','graphs','gold_available','empty_gold','EM_all','F1_all','contains_all','F1_gold_available'])}

全题指标包括缺失标答样本，仅作当前评分器原始输出展示；empty_gold 不能当作真实答题错误数量。

## 分题型答案评分

{table(scores['answers_by_type'],['bench','qtype','n','exact_mean','exact_ci','f1_mean','f1_ci','contains_mean','contains_ci'])}

## 检索消融

{table(scores['retrieval_by_variant'],['bench','variant','n','session_recall_mean','session_recall_ci','pair_recall_mean','pair_recall_ci','graph_contrib_mean','aps_contrib_mean','pre_evidence_ratio_mean','mean_n_final'])}

pre_evidence_ratio 是金标证据之前的检索比例，不是真正标注的过时记忆错误率。

## 调用与成本

请求累计时间为并发请求的时间之和，不是整次实验墙钟时间；无可靠单价，不计算货币费用。Usage 包括同目录此前重试运行，短请求网络探针另存于 network-burst，不混入正式题目数量。

```json
{json.dumps(dict(transport=transports,usage=usage),ensure_ascii=False,indent=2)}
```

## 可复现产物

本地目录：`C:/Users/朱汉文/PA-bench/pgmem_eval/runs/qwen38-nex26-20261201`。附件包含配置、输入与清单哈希、最终评分及分题型检索、逐题问题/标答/预测/评分、逐图构建统计。原始调用账本及完整图留在本地，不上传任何凭据或原始个人历史。
'''
 payloads=[dict(filename='config-and-provenance.json',content=json.dumps(dict(config=config,manifest_sha256=hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest(),inputs=manifest['inputs'],counts=manifest['counts']),ensure_ascii=False,indent=2))]
 def chunks(name,rows):
  batch=[];size=0;index=1
  for row in rows:
   text=json.dumps(row,ensure_ascii=False)
   if batch and size+len(text)>45000:
    payloads.append(dict(filename=f'{name}-{index}.json',content=json.dumps(batch,ensure_ascii=False)));batch=[];size=0;index+=1
   batch.append(row);size+=len(text)
  if batch:payloads.append(dict(filename=f'{name}-{index}.json',content=json.dumps(batch,ensure_ascii=False)))
 chunks('scores',[dict(section=section,**row) for section in ['answers_by_type','retrieval_by_variant','retrieval_by_qtype'] for row in scores[section]]);chunks('answers',allanswers);chunks('graph-costs',builds)
 PUB.mkdir(exist_ok=True)
 (PUB/'report.md').write_text(report,encoding='utf8')
 for i,item in enumerate(payloads): (PUB/f'attachment-{i}.json').write_text(json.dumps(item,ensure_ascii=False),encoding='utf8')
 bundle=dict(marker=marker,title='PGMem｜LongMemEval＋LoCoMo｜qwen38-nex26-20261201',parent_id='421ee325-0ae1-814a-b9d1-e95cf03dce8e',attachments=len(payloads),overview=overview)
 (PUB/'bundle.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding='utf8')
 return bundle

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--get',type=int);parser.add_argument('--report',action='store_true');parser.add_argument('--status',action='store_true');parser.add_argument('--receipt');args=parser.parse_args()
 if args.status: print(json.dumps(read(OUT/'launcher.json')))
 elif args.get is not None:print((PUB/f'attachment-{args.get}.json').read_text(encoding='utf8'))
 elif args.report:print(json.dumps(dict(content=(PUB/'report.md').read_text(encoding='utf8')),ensure_ascii=False))
 elif args.receipt:(PUB/'published.json').write_text(json.dumps(dict(page_id=args.receipt)),encoding='utf8')
 else:print(json.dumps(prepare(),ensure_ascii=False))
