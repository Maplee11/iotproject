"""我们从进程外计时，逐轮发送请求，核对返回的 token ID。"""
import argparse, json, math, statistics, subprocess, time, hashlib
from pathlib import Path
from threading import Timer

FIELDS=('id','task','turn','limit','prefix','suffix')

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def benchmark(cmd,trace,budget,reference=None,timeout=1800,env=None,gap_ms=0):
    require(isinstance(gap_ms,int) and gap_ms>=0,"invalid inter-turn gap")
    raw=trace if isinstance(trace,bytes) else Path(trace).read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    requests=[json.loads(x) for x in raw.splitlines()]
    require(requests and len({r['id'] for r in requests})==len(requests),'empty or duplicate inputs')
    require(len({r['wave'] for r in requests})==len(requests),'batch size must be 1')
    last_task = None
    seen = set()
    for row in requests:
        if row['task'] != last_task:
            require(row['task'] not in seen, 'tasks cannot be interleaved')
            last_task = row['task']
            seen.add(last_task)
            turn, scenario = 1, row['scenario']
        require(row['turn']==turn and row['scenario']==scenario, 'invalid task trajectory')
        turn += 1
    if reference is not None:
        require(reference['sha256']==digest,'reference trace differs')
    records={}
    tasks={}
    peak=largest=0
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0,env=env)
    expired=[]
    def stop():
        expired.append(True)
        proc.kill()
    timer=Timer(timeout,stop)
    timer.start()
    def read():
        line=proc.stdout.readline(4097)
        require(line and line.endswith(b'\n') and len(line)<=4096,'timeout, EOF or oversized response')
        return line.decode('ascii').strip().split()
    try:
        require(read()==['READY'],'startup')
        for r in requests:
            require(not any(x in r['prefix']+r['suffix'] for x in '\r\n\t'),'invalid text')
            payload=('1\n'+'\t'.join(str(r[k]) for k in FIELDS)+'\n').encode()
            rec=records[str(r['id'])]=dict(tokens=[],task=r['task'],turn=r['turn'],scenario=r['scenario'])
            if gap_ms and r['turn']>1:
                time.sleep(gap_ms/1000)  # 仅用于补充实验，等待不计入推理时间。
            start=time.perf_counter_ns()
            while payload:
                written=proc.stdin.write(payload)
                require(written,'pipe write error')
                payload=payload[written:]
            while True:
                parts=read()
                ms=(time.perf_counter_ns()-start)/1e6
                require(len(parts)==3 and parts[0] in ('T','D'),'invalid event')
                kind,q,v=parts[0],int(parts[1]),int(parts[2])
                require(q==r['id'] and v>=0,'unknown id or negative value')
                if kind=='T':
                    if not rec['tokens']:
                        rec['ttft_ms']=ms
                    rec['last_token_ms']=ms
                    rec['tokens'].append(v)
                    require(len(rec['tokens'])<=r['limit'],'too many tokens')
                else:
                    require(rec['tokens'] and (budget>0 or not v),'empty output or reuse at zero budget')
                    if reference is not None:
                        require(rec['tokens']==reference['records'][str(q)]['tokens'],f'token mismatch at {q}')
                    rec.update(done_ms=ms,reused=v)
                    break
            end=read()
            elapsed=(time.perf_counter_ns()-start)/1e6
            require(len(end)==3 and end[0]=='END','missing END')
            new_peak,new_largest=map(int,end[1:])
            require(peak<=new_peak<=budget and largest<=new_largest,'peak invalid or over budget')
            peak,largest=new_peak,new_largest
            require(peak or not rec['reused'],'reuse but zero peak')
            rec.update(elapsed_ms=elapsed,peak=peak)
            if r['turn']==1:
                task=tasks[str(r['task'])]=dict(scenario=r['scenario'],turns=0,elapsed_ms=0,
                                               reused=0,first_ms=rec['ttft_ms'])
            task['turns']+=1
            task['elapsed_ms']+=elapsed
            task['reused']+=rec['reused']
        proc.stdin.close()
        require(proc.stdout.read(1)==b'' and proc.wait()==0 and not expired,'trailing output or engine failure')
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        timer.cancel()
        proc.stdin.close()
        proc.stdout.close()
    ttft=sorted(r['ttft_ms'] for r in records.values())
    times=[x['elapsed_ms'] for x in tasks.values()]
    total=sum(times)
    intervals=sum(len(r['tokens'])-1 for r in records.values())
    decode_ms=sum(r['last_token_ms']-r['ttft_ms'] for r in records.values())
    tpot=decode_ms/intervals if intervals else None
    summary=dict(n=len(records),batch_size=1,gap_ms=gap_ms,task_count=len(tasks),task_p50_ms=statistics.median(times),
        task_max_ms=max(times),tpot_ms=tpot,budget=budget,peak=peak,largest=largest,total_ms=total,
        p50_ms=statistics.median(ttft),p95_ms=ttft[math.ceil(.95*len(ttft))-1],
        tokens_s=sum(len(r['tokens']) for r in records.values())*1000/total,
        verified=reference is not None)
    return dict(sha256=digest,summary=summary,records=records,tasks=tasks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trace')
    p.add_argument('out')
    p.add_argument('model')
    p.add_argument('threads',type=int)
    p.add_argument('budget',type=int)
    p.add_argument('mode',choices=['on','off','probe'])
    p.add_argument('--ref')
    p.add_argument('--runner',default='./framework/runner')
    a=p.parse_args()
    ref=json.loads(Path(a.ref).read_text()) if a.ref else None
    result=benchmark([a.runner,a.model,str(a.threads),str(a.budget),a.mode],a.trace,a.budget,ref)
    Path(a.out).write_text(json.dumps(result,indent=2))
    print(json.dumps(result['summary']))
