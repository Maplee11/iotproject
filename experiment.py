"""在一台 CPU 服务器上编译、校验并比较本组实现。只用 Python 标准库。"""
import argparse
import json
import math
import os
import subprocess
from datetime import datetime
from pathlib import Path

from check import benchmark

ROOT = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def revision():
    def git(*args):
        return subprocess.check_output(['git', '-C', ROOT, *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    try:
        sha = git('rev-parse', 'HEAD')
        return sha + ('（有未提交的改动）' if git('status', '--porcelain') else '')
    except (OSError, subprocess.CalledProcessError):
        return '未找到 Git 版本，请另外记录代码版本'


def by_batch(result):
    """每批只累计一次耗时，不能把同批多个请求的等待时间相加。"""
    groups = {}
    for rec in result['records'].values():
        groups.setdefault(rec['wave'], []).append(rec)
    for n in (1, 4):
        waves = [w for w in result['waves'] if len(groups[w['wave']]) == n]
        if not waves:
            continue
        rows = [r for w in waves for r in groups[w['wave']]]
        total = sum(w['elapsed_ms'] for w in waves)
        ttft = sorted(r['ttft_ms'] for r in rows)
        yield n, len(rows), ttft[math.ceil(.95 * len(rows))-1], sum(len(r['tokens']) for r in rows)*1000/total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.getenv('MODEL'), help='本机 GGUF 文件，默认取环境变量 MODEL')
    parser.add_argument('--threads', type=int, default=8, help='线程上限，默认 8')
    parser.add_argument('--quick', action='store_true', help='只用 6 条样例检查流程')
    parser.add_argument('--size', type=int, help='教师公布的 S，单位为字节，省略时由原程序标定')
    parser.add_argument('--out', type=Path, help='新建结果目录，默认在 results 下按时间命名')
    args = parser.parse_args()
    if not args.model or not Path(args.model).is_file():
        parser.error('请用 --model 指定本机 GGUF 文件，或先设置 MODEL。无权重时可先运行 python3 demo.py。')
    if args.threads <= 0 or (args.size is not None and args.size <= 0):
        parser.error('--threads 和 --size 必须为正整数')
    model = Path(args.model).resolve()
    name = 'quick' if args.quick else 'dev'
    trace = ROOT / (name + '.jsonl')
    out = (args.out or ROOT / 'results' / datetime.now().strftime(name+'-%Y%m%d-%H%M%S-%f')).resolve()
    if out.exists():
        parser.error('结果目录已存在，请指定新目录，以免覆盖先前的实验。')
    commit = revision()
    print('结果目录', out, flush=True)
    out.mkdir(parents=True)
    starter = ROOT / 'starter'
    for folder in (starter, ROOT):
        subprocess.run(['sh', 'build.sh'], cwd=folder, check=True)

    def run(label, folder, budget, mode, ref=None):
        print(f'运行 {label}，限额 {budget} B', flush=True)
        env = os.environ.copy()
        env.pop('AIOT_PROFILE', None)
        if folder == ROOT:
            env['AIOT_PROFILE'] = str(out / (label + '-phases.json'))
        cmd = [str(folder / 'runner'), str(model), str(args.threads), str(budget), mode]
        result = benchmark(cmd, trace, budget, ref, env=env)
        write_json(out / (label + '.json'), result)
        return result

    # Only the unmodified reference measures S and supplies expected tokens.
    reference = run('reference', starter, 0, 'off' if args.size else 'probe')
    size = args.size or reference['summary']['largest']
    if size <= 0:
        raise ValueError('原程序未测到快照容量，请检查模型和输入')
    title = '样例自检（仅供调试）' if args.quick else '公开集单轮对照'
    lines = ['# ' + title, '', f'模型 {model.name}，输入 {trace.name}，线程上限 {args.threads}，S = {size} B。',
             '', '代码版本 ' + commit, '', '## 全部请求', '',
             '| 限额 | 实现 | 首 token P95（ms） | 吞吐量（token/s） | 总耗时（ms） | 缓存峰值（B） | 输出核对 |',
             '| --- | --- | ---: | ---: | ---: | ---: | --- |']
    detail = ['## 按每批请求数统计', '',
              '| 限额 | 实现 | 每批请求数 | 请求总数 | 首 token P95（ms） | 吞吐量（token/s） |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    phases = []
    for k in ((2,) if args.quick else (2, 4)):
        for label, folder, mode in [('starter', starter, 'off'), ('off', ROOT, 'off'), ('on', ROOT, 'on')]:
            stem = f'{label}-{k}S'
            result = run(stem, folder, k*size, mode, reference)
            r = result['summary']
            lines.append(f"| {k}S | {label} | {r['p95_ms']:.3f} | {r['tokens_s']:.2f} | "
                         f"{r['total_ms']:.3f} | {r['peak']} | 通过 |")
            for n, count, p95, tps in by_batch(result):
                detail.append(f'| {k}S | {label} | {n} | {count} | {p95:.3f} | {tps:.2f} |')
            path = out / (stem + '-phases.json')
            if path.exists():
                data = json.loads(path.read_text(encoding='utf-8'))
                ids = [str(row['id']) for row in data]
                if len(ids) == r['n'] and set(ids) == set(result['records']):
                    fields = ('prefill_ns', 'decode_ns', 'restore_ns', 'save_ns')
                    totals = [sum(row[key] for row in data) / 1e6 for key in fields]
                    phases.append(f'| {k}S | {label} | ' + ' | '.join(f'{v:.3f}' for v in totals) + ' |')
    lines += [''] + detail
    if phases:
        lines += ['', '## Python 分段累计时间', '',
                  '各项仅统计相应代码段，单位为毫秒。排队、分词、输出等开销另计。', '',
                  '| 限额 | 实现 | 预填充 | 解码 | 命中恢复 | 保存与淘汰 |',
                  '| --- | --- | ---: | ---: | ---: | ---: |'] + phases
    summary = '\n'.join(lines) + '\n'
    (out / 'summary.md').write_text(summary, encoding='utf-8')
    print(summary)
    print('结果已保存到', out)


if __name__ == '__main__':
    main()
