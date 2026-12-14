"""Synthetic CPU inference workload. No external dependencies."""
import argparse, json, random

def generate(seed):
    rng = random.Random(seed)
    manuals = []
    for device in rng.sample(range(120, 960), 8):
        rules = ''.join(f'通道{k}温度上限{rng.randrange(40,85)}度，超限先复测，再登记工单。'
                        for k in range(rng.choice([2,3,5,8])))
        manuals.append(f'请根据以下园区巡检规程答复，沿用工单原有格式。站点{device//500}。设备{device}。'+rules)
    for phase in range(3):
        order = [0,1,2,3,4,5,6,7] + rng.choices([0,1,2] if phase==0 else [4,5,6],weights=[5,2,1],k=8)
        rng.shuffle(order)
        if phase==1:
            manuals[0] = manuals[0].replace('复测','校准',1)
        if phase==2:
            for j in (0,4,8,12):
                order[j+1]=order[j]
        for j,d in enumerate(order):
            idx=phase*16+j
            copy=phase==2 and j%2==1
            suffix=f' 工单{rng.randint(1000,9999)}，通道0温度{rng.randint(35,94)}度。'
            suffix+=('请逐字复述通道0原文。原文为' if copy else '请给出判定和处理建议。判定为')
            yield dict(id=idx,wave=(idx if phase==0 else 16+(idx-16)//4),
                       tenant=d%3,urgent=int(j%4==3),limit=32 if copy else rng.choice([4,8,12]),
                       prefix=manuals[d],suffix=suffix)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=20261214)
    p.add_argument('--quick',action='store_true')
    args=p.parse_args()
    for r in generate(args.seed):
        if not args.quick or r['id'] in (0,1,32,33,34,35):
            print(json.dumps(r,ensure_ascii=False))
