"""Run ONE engine process on a trace, time its output externally and verify token IDs."""
import argparse, collections, itertools, json, math, os, statistics, subprocess, time, hashlib
from pathlib import Path

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def benchmark(cmd,trace,budget,reference=None,timeout=1800,env=None):
    raw=Path(trace).read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    requests=[json.loads(x) for x in raw.splitlines()]
    require(requests and len({r['id'] for r in requests})==len(requests),'empty or duplicate inputs')
    if reference is not None:
        require(reference['sha256']==digest,'reference trace differs')
    records={}
    waves=[]
    peak=largest=0
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0,env=env)
    from threading import Timer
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
        for wave,items in itertools.groupby(requests,lambda r:r['wave']):
            items=list(items)
            pending={r['id']:r for r in items}
            require(1<=len(items)<=4,'invalid wave size')
            payload=str(len(items))+'\n'
            for r in items:
                require(not any(x in r['prefix']+r['suffix'] for x in '\r\n\t'),'invalid text')
                payload+='\t'.join(str(r[k]) for k in ('id','tenant','urgent','limit','prefix','suffix'))+'\n'
                records[str(r['id'])]=dict(tokens=[],wave=wave,urgent=r['urgent'],tenant=r['tenant'])
            payload=payload.encode()
            start=time.perf_counter_ns()
            while payload:
                written=proc.stdin.write(payload)
                require(written,'pipe write error')
                payload=payload[written:]
            while pending:
                parts=read()
                ms=(time.perf_counter_ns()-start)/1e6
                require(len(parts)==3 and parts[0] in ('T','D'),'invalid event')
                kind,q,v=parts[0],int(parts[1]),int(parts[2])
                require(q in pending and v>=0,'unknown id or negative value')
                rec=records[str(q)]
                if kind=='T':
                    if not rec['tokens']:
                        rec['ttft_ms']=ms
                    rec['tokens'].append(v)
                    require(len(rec['tokens'])<=pending[q]['limit'],'too many tokens')
                else:
                    require(rec['tokens'] and (budget>0 or not v),'empty output or reuse at zero budget')
                    if reference is not None:
                        require(rec['tokens']==reference['records'][str(q)]['tokens'],f'token mismatch at {q}')
                    rec.update(done_ms=ms,reused=v)
                    del pending[q]
            end=read()
            elapsed=(time.perf_counter_ns()-start)/1e6
            require(len(end)==3 and end[0]=='END','missing END')
            require(peak<=int(end[1])<=budget and largest<=int(end[2]),'peak invalid or over budget')
            peak,largest=map(int,end[1:])
            require(peak or not any(records[str(r['id'])]['reused'] for r in items),'reuse but zero peak')
            waves.append(dict(wave=wave,elapsed_ms=elapsed,peak=peak))
        proc.stdin.close()
        require(proc.stdout.read(1)==b'' and proc.wait()==0 and not expired,'trailing output or engine failure')
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        timer.cancel()
    ttft=sorted(r['ttft_ms'] for r in records.values())
    total=sum(w['elapsed_ms'] for w in waves)
    summary=dict(n=len(records),budget=budget,peak=peak,largest=largest,total_ms=total,
        p50_ms=statistics.median(ttft),p95_ms=ttft[math.ceil(.95*len(ttft))-1],
        tokens_s=sum(len(r['tokens']) for r in records.values())*1000/total,
        verified=reference is not None)
    return dict(sha256=digest,summary=summary,records=records,waves=waves)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trace')
    p.add_argument('out')
    p.add_argument('model')
    p.add_argument('threads',type=int)
    p.add_argument('budget',type=int)
    p.add_argument('mode',choices=['on','off','probe'])
    p.add_argument('--ref')
    p.add_argument('--runner',default='./runner')
    a=p.parse_args()
    ref=json.loads(Path(a.ref).read_text()) if a.ref else None
    result=benchmark([a.runner,a.model,str(a.threads),str(a.budget),a.mode],a.trace,a.budget,ref)
    Path(a.out).write_text(json.dumps(result,indent=2))
    print(json.dumps(result['summary']))
