"""在一台 CPU 服务器上编译、校验并比较本组实现。只用 Python 标准库。"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from check import benchmark

FRAMEWORK = Path(__file__).resolve().parent
ROOT = FRAMEWORK.parent
# 用 python3 framework 启动时，框架目录已经在搜索路径中。再加入仓库根目录以加载 solution。
sys.path.insert(1, str(ROOT))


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


def main():
    parser = argparse.ArgumentParser(prog="python3 framework", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--verify', action='store_true', help='检查固定文件和 Python 接口')
    mode.add_argument('--demo', action='store_true', help='用模拟状态试跑 Python 各阶段，无需模型')
    parser.add_argument('--model', default=os.getenv('MODEL'), help='本机 GGUF 文件，默认取环境变量 MODEL')
    parser.add_argument('--threads', type=int, default=8, help='线程上限，默认 8')
    mode.add_argument('--quick', action='store_true', help='只用 1 个任务的 6 轮输入检查流程')
    parser.add_argument('--gap-ms', type=int, default=0, help='任务内两轮之间等待的毫秒数，仅供补充实验')
    parser.add_argument('--size', type=int, help='课上公布的 S，单位为字节，省略时由原程序标定')
    parser.add_argument('--out', type=Path, help='新建结果目录，默认在 results 下按时间命名')
    args = parser.parse_args()
    if args.verify:
        from verify import verify
        return verify()
    if args.demo:
        from demo import main as demo
        return demo()
    if not args.model or not Path(args.model).is_file():
        parser.error('请用 --model 指定本机 GGUF 文件，或先设置 MODEL。无权重时可先运行 python3 framework --demo。')
    if args.gap_ms < 0:
        parser.error('--gap-ms 不能为负数')
    if args.threads <= 0 or (args.size is not None and args.size <= 0):
        parser.error('--threads 和 --size 必须为正整数')
    model = Path(args.model).resolve()
    name = 'quick' if args.quick else 'dev'
    trace = FRAMEWORK / 'dev.jsonl'
    # 快速测试仅取第一项任务，请保留原始行，便于按摘要核对输入。
    inputs = trace.read_bytes()
    if args.quick:
        lines = inputs.splitlines(keepends=True)
        inputs = b''.join(line for line in lines if json.loads(line)['task'] == 1)
    out = (args.out or ROOT / 'results' / datetime.now().strftime(name+'-%Y%m%d-%H%M%S-%f')).resolve()
    if out.exists():
        parser.error('结果目录已存在，请指定新目录，以免覆盖先前的实验。')
    commit = revision()
    print('结果目录', out, flush=True)
    out.mkdir(parents=True)
    starter = FRAMEWORK / 'starter'
    subprocess.run(['sh','framework/build.sh','--experiment'], cwd=ROOT, check=True)

    def run(label, folder, budget, mode, ref=None):
        print(f'运行 {label}，限额 {budget} B', flush=True)
        env = os.environ.copy()
        env.pop('AIOT_PROFILE', None)
        if folder == FRAMEWORK:
            env['AIOT_PROFILE'] = str(out / (label + '-phases.json'))
        cmd = [str(folder / 'runner'), str(model), str(args.threads), str(budget), mode]
        result = benchmark(cmd, inputs, budget, ref, env=env, gap_ms=args.gap_ms)
        write_json(out / (label + '.json'), result)
        return result

    # 我们以未改动的原程序标定 S，并用它生成逐轮核对的答案。
    reference = run('reference', starter, 0, 'off' if args.size else 'probe')
    size = args.size or reference['summary']['largest']
    if size <= 0:
        raise ValueError('原程序未测到快照容量，请检查模型和输入')
    title = '样例自检（仅供调试）' if args.quick else '公开集多轮任务对照'
    if args.gap_ms:
        title = f'补充实验（轮间等待 {args.gap_ms} ms，等待时间不计入推理）'
    source = 'dev.jsonl 的任务 1' if args.quick else trace.name
    lines = ['# ' + title, '', f'模型 {model.name}，输入 {source}，线程上限 {args.threads}，S = {size} B。',
             '', '代码版本 ' + commit, '', '## 单个端侧 Agent（batch size = 1）', '',
             '| 限额 | 实现 | 任务中位耗时（ms） | 首 token P95（ms） | TPOT（ms） | token/s | 总耗时（ms） | 峰值（B） | 输出 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    detail = ['## 每个任务的推理耗时', '',
              '| 限额 | 实现 | 任务 | 场景 | 轮数 | 首轮首 token（ms） | 总耗时（ms） | 复用 token 数 |',
              '| --- | --- | --- | --- | ---: | ---: | ---: | ---: |']
    phases = []
    for k in ((2,) if args.quick else (2, 4)):
        for label, folder, mode in [('starter', starter, 'off'), ('off', FRAMEWORK, 'off'), ('on', FRAMEWORK, 'on')]:
            stem = f'{label}-{k}S'
            result = run(stem, folder, k*size, mode, reference)
            r = result['summary']
            tpot = '—' if r['tpot_ms'] is None else f"{r['tpot_ms']:.3f}"
            lines.append(f"| {k}S | {label} | {r['task_p50_ms']:.3f} | {r['p95_ms']:.3f} | {tpot} | "
                         f"{r['tokens_s']:.2f} | {r['total_ms']:.3f} | {r['peak']} | 通过 |")
            for task, data in result['tasks'].items():
                detail.append(f"| {k}S | {label} | {task} | {data['scenario']} | {data['turns']} | "
                              f"{data['first_ms']:.3f} | {data['elapsed_ms']:.3f} | {data['reused']} |")
            path = out / (stem + '-phases.json')
            if path.exists():
                data = json.loads(path.read_text(encoding='utf-8'))
                ids = [str(row['id']) for row in data]
                if len(ids) == r['n'] and set(ids) == set(result['records']):
                    fields = ('tokenize_ns', 'lookup_ns', 'prefill_ns', 'decode_ns', 'restore_ns', 'save_ns')
                    totals = [sum(row[key] for row in data) / 1e6 for key in fields]
                    phases.append(f'| {k}S | {label} | ' + ' | '.join(f'{v:.3f}' for v in totals) + ' |')
    lines += [''] + detail
    if phases:
        lines += ['', '## Python 分段累计时间', '',
                  '各项仅统计相应代码段，单位为毫秒。输出和清理等开销另计。', '',
                  '| 限额 | 实现 | 分词 | 查找与线程设置 | 预填充 | 解码 | 命中恢复 | 保存与淘汰 |',
                  '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |'] + phases
    summary = '\n'.join(lines) + '\n'
    (out / 'summary.md').write_text(summary, encoding='utf-8')
    print(summary)
    print('结果已保存到', out)


if __name__ == '__main__':
    main()
