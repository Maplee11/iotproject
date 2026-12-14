"""Replay one device agent at a time. Recorded tool actions make every run comparable."""
import argparse
import json
import random


def generate(seed):
    rng = random.Random(seed)
    devices = rng.sample(range(120, 960), 4)
    cases = ['连续追问', '长日志', '超时重试', '回退复查']
    # Revisit devices after intervening tasks. One tool schema changes on a revisit.
    order = [0, 1, 2, 3, 2, 0, 3, 1]
    if seed != 20261214:
        rng.shuffle(order)
        rng.shuffle(cases)
    seen = set()
    for task, slot in enumerate(order, 1):
        case = cases[(task - 1) % 4]
        device = devices[slot]
        unit = 'celsius' if slot == 0 and slot in seen else 'C'
        seen.add(slot)
        base = (f'你是设备{device}的本地巡检助手。工具仅供查询，按记录逐步排查。'
                f'工具定义：status(device) 读取当前值，温度单位 {unit}；'
                'logs(device,channel) 读取日志；check(device,channel) 查询复核结果。'
                '复核时以最新有效读数为准。超时后重新查询。')
        ticket = rng.randrange(10000, 99999)
        channel = rng.randrange(1, 6)
        now = rng.randrange(53, 83)
        value = now + rng.choice([-3, -1, 1, 2])
        user = f' 工单{ticket}，通道{channel}读数异常。'
        def action(tool, **params):
            return json.dumps(dict(tool=tool, device=device, **params), separators=(',', ':'))
        def exchange(call, observation):
            return f' 助手调用：{call}。工具返回：{observation}。'
        status = action('status')
        logs = action('logs', channel=channel)
        check = action('check', channel=channel)
        obs = f'温度{now}，阈值65，通道{channel}'
        start = user + exchange(status, obs)
        n = rng.randint(32, 44) if case == '长日志' else rng.randint(3, 6)
        history = ','.join(f'{i}:{now+rng.randint(-6,6)}' for i in range(n))
        report = f'通道{channel}记录[{history}]'
        failure = case == '超时重试'
        branch = case == '回退复查'
        prefix = base + start
        second = exchange(logs, '超时，未取得日志' if failure else report)
        third = exchange(logs, report) if failure else exchange(check, f'通道{channel}复核值{value}')
        active = prefix + second + third
        if branch:
            # Drop the incorrect channel branch, then continue from an earlier checkpoint.
            active = prefix
            edit = f' 用户更正：放弃刚才的日志分支，改查通道{channel+1}。'
            channel += 1
        else:
            edit = ''
        fourth = edit + exchange(action('check', channel=channel), f'最新读数{value+1}')
        fifth = exchange(action('logs', channel=channel), f'末条记录设备{device}，通道{channel}，读数{value+1}')
        # Each prefix+suffix contains only the actions and observations available in this turn.
        prompts = [
            (base, user + '请给出第一步查询的 JSON。', 16),
            (base, start + '请给出日志查询的 JSON。', 16),
            (prefix, second + ('请重试，逐字输出上次的查询 JSON。' if failure else '下一步应核对什么？'), 24 if failure else 8),
            (prefix, second + third + '简述目前的判断。', 12),
            (active, fourth + '给出最后一次日志查询的 JSON。', 16),
            (active, fourth + fifth + '请依据当前有效分支给出结论和处理建议。', 24),
        ]
        for turn, (before, after, limit) in enumerate(prompts, 1):
            idx = (task - 1) * 6 + turn - 1
            yield dict(id=idx, wave=idx, task=task, turn=turn, scenario=case,
                       limit=limit, prefix=before, suffix=after)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=20261214)
    p.add_argument('--quick', action='store_true')
    args = p.parse_args()
    for r in generate(args.seed):
        if not args.quick or r['task'] == 1:
            print(json.dumps(r, ensure_ascii=False))
