from collections import Counter
from pathlib import Path
import argparse,json,subprocess,sys,tempfile
p=argparse.ArgumentParser(); p.add_argument('--progress',action='store_true'); a=p.parse_args()
b=Path('/workspace/longharness-drlm-run'); data=Path('/workspace/longharness-data')
tasks=('constraint-solving-search','outlier-memo-detection','program-execution-tracing','equivalent-program-pair-search')
records={t:[json.loads(f.read_text()) for f in sorted((b/'results'/t).glob('*/result.json'))] for t in tasks}
print('completed', {t:len(records[t]) for t in tasks}, flush=True)
if a.progress or not all(len(records[t])==50 for t in tasks): sys.exit(0)
for t, rs in records.items():
    assert {int(r['index']) for r in rs}==set(range(50)) and all(r['task']==t for r in rs)
with tempfile.TemporaryDirectory(prefix='longharness-score-') as td:
    f=Path(td)/'predictions.jsonl'; score=Path(td)/'scores.json'
    f.write_text(''.join(json.dumps({k:r[k] for k in ('task','index','prediction')})+'\n' for rs in records.values() for r in rs))
    subprocess.run([sys.executable,str(data/'score.py'),str(f),'--output',str(score)],check=True,stdout=subprocess.DEVNULL)
    summary=json.loads(score.read_text())
    table={}
    for t,rs in records.items():
        total_in=sum(r['input_tokens'] for r in rs); total_out=sum(r['output_tokens'] for r in rs)
        table[t]=dict(exact_accuracy=summary['summary'][t]['accuracy'],correct=summary['summary'][t]['correct'],n=50,
          input_tokens=total_in,output_tokens=total_out,total_seconds=sum(r['seconds'] for r in rs),
          estimated_mean_usd=(2.48*total_in+7.46*total_out)/50_000_000,
          invalid_format=sum(r['prediction'] is None for r in rs),statuses=dict(Counter(r['status'] for r in rs)))
    attempts=[]
    selected={(r['task'],r['index'],r['attempt']) for rs in records.values() for r in rs}
    for f0 in (b/'results').glob('*/*/attempt-*/attempt-summary.json'):
        r=json.loads(f0.read_text())
        if (r['task'],r['index'],r['attempt']) not in selected:
            attempts.append(r)
    report=dict(model="Qwen3.8-27B BF16 medium",method="D-RLM",tasks=table,
      macro_accuracy=summary['macro_accuracy'],estimated_macro_usd=sum(x['estimated_mean_usd'] for x in table.values())/4,
      estimated_total_completed_usd=sum(x['estimated_mean_usd']*50 for x in table.values()),
      additional_incomplete_attempts=len(attempts),
      additional_recorded_attempt_usd=sum((r['estimated_cost_usd'] or 0) for r in attempts),
      earlier_attempts_missing_usage=sum(r['estimated_cost_usd'] is None for r in attempts))
    out=b/'report.json'; tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(report,indent=2)+'\n'); tmp.replace(out)
    print(json.dumps(report,indent=2))
