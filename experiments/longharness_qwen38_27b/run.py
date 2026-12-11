import argparse, hashlib, json, os, re, time, uuid
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
SCHEMAS = {
 "constraint-solving-search": 'a JSON object {"matches": ["person-id", ...]}',
 "program-execution-tracing": 'a JSON object with "answer" and "evidence" (exact supporting cell IDs)',
 "equivalent-program-pair-search": 'a JSON array of pairs of integer cell IDs',
 "outlier-memo-detection": 'the requested Final Answer: [M-001, ...] format',
}
def build_question(task, context):
    if task == 'outlier-memo-detection':
        question, sep, _ = context.partition('\nMemo packet:')
    else:
        _, sep, question = context.rpartition('\n### Final Query')
    if not sep or not question.strip(): raise ValueError('official query boundary absent')
    return f"Solve this LongHarness instance from the context in your REPL. Follow the original query. Submit the final answer as text using the original answer format ({SCHEMAS[task]}).\n\n" + question.strip()

def prediction(task, answer):
    if not isinstance(answer,str): return None
    answer=answer.strip()
    if task == "outlier-memo-detection":
        m=re.fullmatch(r"Final Answer:\s*\[\s*(M-\d{3}(?:\s*,\s*M-\d{3})*)\s*\]",answer)
        if m: return re.split(r"\s*,\s*", m.group(1))
        return None
    try: x=json.loads(answer)
    except ValueError: return None
    if task=="constraint-solving-search":
        return x if isinstance(x,dict) and set(x)=={"matches"} and isinstance(x["matches"],list) and all(isinstance(y,str) for y in x["matches"]) else None
    if task=="program-execution-tracing":
        return x if isinstance(x,dict) and set(x)=={"answer","evidence"} and isinstance(x["evidence"],list) and all(isinstance(y,(str,int)) and not isinstance(y,bool) for y in x["evidence"]) else None
    return x if isinstance(x,list) else None

def atomic(path,row):
    p=path.with_suffix(".tmp"); p.write_text(json.dumps(row,ensure_ascii=False)+"\n"); os.replace(p,path)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--validate',action='store_true'); p.add_argument('--input',default='/inputs',type=Path); p.add_argument('--out',default='/results',type=Path); a=p.parse_args()
    rows=[json.loads(l) for l in (a.input/'manifest.jsonl').read_text().splitlines() if l]
    assert len(rows)==200 and {(r["task"],int(r["index"])) for r in rows}=={(t,i) for t in SCHEMAS for i in range(50)}
    def load(r):
        f=a.input/r['context_path']; b=f.read_bytes()
        assert hashlib.sha256(b).hexdigest()==r['context_sha256']
        c=b.decode(); q=build_question(r['task'],c)
        assert len(q)<32768,(r['task'],r['index'],len(q))
        return q,c
    if a.validate:
        for r in rows: load(r)
        print('validated 200 original input checksums and query extraction')
        return
    from rlm.supervised_rlm import QwenClient, RunConfig, SessionRuntime
    class MediumQwen(QwenClient):
        def count_tokens(self,messages,thinking):
            r=self.http.post(self.base_url.removesuffix('/v1')+'/tokenize',json={'model':MODEL,'messages':messages,'chat_template_kwargs':{'enable_thinking':True,'reasoning_effort':'medium'}},timeout=20)
            r.raise_for_status()
            return r.json()['count']
        def generation_options(self,thinking):
            return {'reasoning_effort':'medium','chat_template_kwargs':{'enable_thinking':True,'reasoning_effort':'medium'},'top_k':20}
    # Fail closed if the served tokenizer does not actually render a distinct medium setting.
    def preflight(client):
        s=client.http
        msg=[{'role':'user','content':'Reply with the number 2.'}]
        def count(e):
            r=s.post('http://127.0.0.1:8000/tokenize',json={'model':MODEL,'messages':msg,'chat_template_kwargs':{'enable_thinking':True,'reasoning_effort':e}},timeout=20)
            r.raise_for_status()
            return r.json()
        medium=count('medium')
        assert isinstance(medium.get('tokens'),list),'/tokenize did not expose rendered token IDs'
        assert medium['tokens']!=count('xhigh')['tokens'],'Serving template does not honor medium effort'
        rep=client.complete(msg,True,60,a.out/'smoke')
        assert rep.usage.input_tokens==medium['count'] and rep.usage.output_tokens is not None,(rep.usage,medium['count'])
        print('medium preflight succeeded',flush=True)

    conf=dict(max_tokens=3_000_000,context_window=163840,max_output_tokens=4096,max_root_steps=30,max_child_steps=30,max_model_calls=300000,max_tasks=256,max_parallel_children=1,execution_timeout=45)
    a.out.mkdir(exist_ok=True,parents=True)
    stop=float(os.environ['LH_STOP_EPOCH'])
    with MediumQwen('http://127.0.0.1:8000/v1',MODEL,RunConfig(**conf)) as probe:
        preflight(probe)
    # Interleave the four tasks to get progress on all suites even if this allocation ends.
    for row in sorted(rows,key=lambda r:(r['index'],r['task'])):
        if time.time()+120>=stop: raise SystemExit(75)
        t,i=row['task'],int(row['index'])
        folder=a.out/t/f'{i:05d}'; folder.mkdir(exist_ok=True,parents=True)
        final=folder/'result.json'
        if final.exists(): continue
        q,c=load(row)
        run=folder/('attempt-'+uuid.uuid4().hex[:12])
        cfg=RunConfig(**conf,deadline=stop-20)
        began=time.monotonic()
        with MediumQwen('http://127.0.0.1:8000/v1',MODEL,cfg) as client:
            out=SessionRuntime(client,run).solve(q,c,cfg)
        metrics=json.loads((run/'metrics.json').read_text())
        pin,pout=metrics.get('input_tokens'),metrics.get('output_tokens')
        cost=None if pin is None or pout is None else (pin*2.48+pout*7.46)/1_000_000
        record=dict(task=t,index=i,prediction=prediction(t,out.final_text),status=out.status,reason=out.reason,seconds=time.monotonic()-began,input_tokens=pin,output_tokens=pout,estimated_cost_usd=cost,usage_coverage=metrics.get('token_usage_coverage'),llm_calls=metrics.get('llm_calls'),attempt=run.name)
        atomic(run/'attempt-summary.json',record)
        if time.time()+30>=stop or 'deadline' in (out.reason or '').lower():
            raise SystemExit(75)
        if pin is None or pout is None or metrics.get('llm_failures',0)>0:
            raise RuntimeError(f'Provider failure/usage unavailable: {t}/{i}; see {run}')
        atomic(final,record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
