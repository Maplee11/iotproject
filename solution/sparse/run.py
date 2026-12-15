"""S01–S05 的补充自检。普通公开集仍用 python3 framework 运行。"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRAMEWORK = ROOT / 'framework'
sys.path.insert(0, str(FRAMEWORK))
from check import benchmark


def long_logs(records, lengths=(320, 512), seed=6):
    """保留每张长日志工单的首尾读数，同一段历史在各轮使用相同的扩展。"""
    rng = random.Random(seed)
    tasks = {}
    for row in records:
        if row['scenario'] == '长日志':
            tasks.setdefault(row['task'], []).append(row)
    if len(tasks) != len(lengths):
        raise ValueError('请用含两张长日志工单的完整输入')
    for rows, count in zip(tasks.values(), lengths):
        if [r['turn'] for r in rows] != list(range(1, 7)):
            raise ValueError('请检查工单顺序')
        history = re.search(r'通道\d+记录\[([0-9:,]+)\]', rows[-1]['prefix'])[1]
        values = [int(pair.split(':')[1]) for pair in history.split(',')]
        if not len(values) < count <= 512:
            raise ValueError('请检查采样窗口长度')
        values[3:3] = [values[0] + rng.randint(-3, 3) for _ in range(count - len(values))]
        updated = ','.join(f'{i}:{v}' for i, v in enumerate(values))
        for row in rows:
            if (row['prefix'] + row['suffix']).count(history) != int(row['turn'] >= 3):
                raise ValueError('各轮记录不一致')
            yield dict(row, prefix=row['prefix'].replace(history, updated),
                       suffix=row['suffix'].replace(history, updated))


def operators(threads):
    import backend
    from verify import check_tree
    check_tree(ROOT)
    if os.getenv('LLAMA_SRC') or os.getenv('LLAMA_LIB'):
        if not os.getenv('LLAMA_SRC') or not os.getenv('LLAMA_LIB'):
            raise SystemExit('请同时指定 LLAMA_SRC、LLAMA_LIB，或都取消')
        src, lib = (Path(os.environ[k]).resolve() for k in ('LLAMA_SRC', 'LLAMA_LIB'))
    else:
        root = backend.bundled()
        src, lib = root / 'source', root / 'compiled/bin'
    patch = ROOT / 'solution/backend.patch'
    other = backend.build(src, patch) / 'patched/bin' if patch.exists() else lib
    label = '补丁版' if patch.exists() else '原版多线程（未提供补丁）'
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        for mode, path, n in [('off', lib, 1), ('on', other, threads)]:
            target, exe = base / mode, base / (mode + '-ops')
            target.mkdir()
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++17', '-O2', HERE/'ops.cpp',
                            '-I'+str(src/'ggml/include'), '-L'+str(path), '-Wl,-rpath,'+str(path),
                            '-lggml-cpu', '-lggml-base', '-o', exe], check=True)
            subprocess.run([exe, str(n), target], check=True)
        for case in (253, 745, 768, 733):
            for stage in ('top', 'rows', 'mask', 'attention'):
                name = f'{case}-{stage}'
                expected = (base/'off'/name).read_bytes()
                if not expected or expected != (base/'on'/name).read_bytes():
                    raise SystemExit(f'{case} 个有效块，{stage} 与原版不同，请检查该阶段')
            print(f'{case} 个有效块，行号、掩码、Top-k 和注意力输出核对通过')
        print(f'原版 1 线程与{label} {threads} 线程比较完成。这里只核对算子，不计时。')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--ops', action='store_true', help='用固定张量核对 CPU 算子')
    mode.add_argument('--generate-only', action='store_true', help='只生成两张长日志工单')
    p.add_argument('--model', default=os.getenv('MODEL'), help='正式模型第一片')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--size', type=int, help='普通公开集标定的 S，单位为字节')
    args = p.parse_args()
    if args.threads < 1:
        p.error('线程数须为正数')
    if args.ops:
        return operators(args.threads)
    if not args.generate_only:
        if not args.model or not Path(args.model).is_file() or not args.size or args.size < 1:
            p.error('请指定 MODEL 和 --size，或先用 --generate-only 查看工单')
        if not (ROOT/'solution/native.hpp').is_file():
            p.error('请先按实验说明复制 C++ 模板')
    out = ROOT/'results'/datetime.now().strftime('sparse-%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True)
    trace = out/'long.jsonl'
    rows = map(json.loads, (FRAMEWORK/'dev.jsonl').read_bytes().splitlines())
    trace.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in long_logs(rows)), encoding='utf-8')
    print('长日志输入', trace, flush=True)
    if args.generate_only:
        return
    subprocess.run(['sh', 'framework/build.sh', '--experiment'], check=True)

    def run(runner, mode, budget, name, ref=None):
        cmd = [str(runner), str(Path(args.model).resolve()), str(args.threads), str(budget), mode]
        data = benchmark(cmd, trace, budget, ref)
        (out/(name+'.json')).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        summary = data['summary']
        print(f"{name} 共 {summary['n']} 轮，耗时 {summary['total_ms']:.2f} ms，峰值 {summary['peak']} B",
              '输出通过' if ref else '已生成无缓存参考', flush=True)
        return data

    ref = run(FRAMEWORK/'starter/runner', 'off', 0, 'reference')
    if not (ROOT/'solution/backend.patch').exists():
        print('尚未提交补丁，本次仅测试原版流程。')
    for k in (2, 4):
        for mode in ('off', 'on'):
            run(FRAMEWORK/'runner', mode, k*args.size, f'{mode}-{k}S', ref)


if __name__ == '__main__':
    os.chdir(ROOT)
    main()
