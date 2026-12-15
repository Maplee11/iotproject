"""K04、M01–M03、S01–S05 在仓库根目录执行 python3 solution/llama.py。"""
import argparse
import hashlib
import os
from pathlib import Path
from runpy import run_path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'llama'
STAMP = WORK / '.course-patch'
PATCH = ROOT / 'solution/backend.patch'
NATIVE = ROOT / 'solution/native.hpp'
sys.path.insert(0, str(ROOT / 'framework'))
from backend import ARCHIVE
from verify import check_tree


def replace_file(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def signature(data):
    return hashlib.sha256(data).hexdigest().encode()


def prepare(clean, previous):
    # Git 只在临时目录里建立索引，不动本组仓库的暂存区。
    def git(*args):
        return subprocess.check_output(['git', '-C', clean, '-c', 'core.autocrlf=false',
                                        '-c', 'core.filemode=false', *args])

    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        for item in archive:
            if item.isdir():
                continue
            if not item.isfile() or Path(item.name).is_absolute() or '..' in Path(item.name).parts:
                raise ValueError('源码包中有异常路径')
            archive.extract(item, clean)
    git('init', '-q')
    git('add', '-f', '.')
    if not WORK.exists():
        if previous:
            git('apply', '--check', PATCH)
            git('apply', PATCH)
        shutil.rmtree(clean / '.git')
        (clean / STAMP.name).write_bytes(signature(previous))
        clean.rename(WORK)
        print('已从提交的补丁恢复源码。' if previous else '已准备好课程版 llama.cpp 源码。')
        return previous

    if not STAMP.is_file() or STAMP.read_bytes() != signature(previous):
        raise ValueError('llama/ 来源不明或补丁已在别处更新。请先将 llama/ 移到仓库外备份，'
                         '重新运行后再合并自己的修改。原文件已保留。')
    if not all((WORK / name).is_dir() for name in ('src', 'ggml/src')):
        raise ValueError('llama/ 缺少源码目录，请先恢复目录。原补丁已保留。')
    tree = '--work-tree=' + str(WORK)
    changes = git(tree, 'ls-files', '-mo', '-z', '--exclude=.DS_Store', '--exclude=' + STAMP.name)
    names = sorted(set(os.fsdecode(p) for p in changes.split(b'\0') if p))
    for name in names:
        path = WORK / name
        if (not name.startswith(('src/', 'ggml/src/')) or path.is_symlink()
                or path.suffix not in ('.c', '.cc', '.cpp', '.h', '.hpp', '.inc', '.S')):
            raise ValueError(f'无法收录 llama/{name}。请只改 src/ 和 ggml/src/ 内的实现源码。')
    additions = [n for n in names if (WORK / n).exists()]
    if additions:
        git(tree, '--literal-pathspecs', 'add', '-N', '-f', '--', *additions)
    diff = (tree, 'diff', '--no-ext-diff', '--no-color', '--no-renames',
            '--src-prefix=a/', '--dst-prefix=b/')
    try:
        git(*diff, '--check')
    except subprocess.CalledProcessError as exc:
        raise ValueError(exc.output.decode(errors='replace') + '请修正上面列出的空白字符后重试。')
    data = git(*diff)
    if not data and previous:
        raise ValueError('工作区与原版相同，已保留上次补丁。请核对修改是否保存到 llama/。')
    if data:
        print(git(*diff, '--stat').decode().rstrip())
    return data


def make_moe():
    # 仅改校验过的随机模型生成器副本，保留课程框架和正式权重。
    source = (ROOT / 'framework/smoke_model.py').read_text(encoding='utf-8')
    layers = '"llama.block_count": 1,'
    tensors = '    rng = random.Random(1222)'
    if source.count(layers) != 1 or source.count(tensors) != 1:
        raise ValueError('随机模型生成器与本版脚本不匹配，请检查课程仓库版本。')
    source = source.replace(layers, '"llama.block_count": 2, "llama.expert_count": 8, "llama.expert_used_count": 2,')
    source = source.replace(tensors, '''    shapes["blk.0.ffn_gate_inp"] = (32, 8)
    for key in ("gate", "up", "down"):
        shape = shapes.pop("blk.0.ffn_" + key)
        shapes["blk.0.ffn_" + key + "_exps"] = (*shape, 8)
    shapes.update({k.replace("blk.0.", "blk.1."): v
                   for k, v in shapes.items() if k.startswith("blk.0.")})
''' + tensors)
    model = ROOT / 'build/moe-smoke.gguf'
    with tempfile.TemporaryDirectory(dir=model.parent) as temp:
        script = Path(temp) / 'moe.py'
        script.write_text(source, encoding='utf-8')
        run_path(str(script))['make_model'](model)
    return str(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ops', action='store_true', help='同时运行 S 方向的算子自检')
    parser.add_argument('--moe', action='store_true', help='同时运行 M 方向的两层 MoE 自检')
    parser.add_argument('--threads', type=int, default=2, help='自检线程数，默认 2')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('线程数须为正整数')
    os.chdir(ROOT)
    if WORK.is_symlink() or PATCH.is_symlink() or NATIVE.is_symlink():
        raise ValueError('请使用普通的 llama/ 目录和提交文件，不能使用符号链接。')
    if not NATIVE.exists():
        shutil.copyfile(ROOT / 'framework/starter/native.hpp', NATIVE)
    check_tree(ROOT)
    previous = PATCH.read_bytes() if PATCH.exists() else b''
    if PATCH.exists() and not previous:
        PATCH.unlink()
    (ROOT / 'build').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / 'build') as temp:
        data = prepare(Path(temp), previous)
    print('请在 llama/src/ 或 llama/ggml/src/ 里改代码，保存后再运行同一条命令。')
    if data != previous:
        replace_file(PATCH, data)
    print('将测试 solution/backend.patch。' if data else '还没有源码改动，本次只自检原版。', flush=True)
    env = os.environ.copy()
    env.pop('MODEL', None)

    def test(*args_):
        subprocess.run([sys.executable, '-B', *args_, '--threads', str(args.threads)], env=env, check=True)

    try:
        test('framework', '--quick')
        if args.ops:
            test('solution/sparse/run.py', '--ops')
        if args.moe:
            test('framework', '--model', make_moe())
    except (Exception, KeyboardInterrupt):
        if previous != data and PATCH.is_file() and PATCH.read_bytes() == data:
            if previous:
                replace_file(PATCH, previous)
            else:
                PATCH.unlink()
        print('自检未完成，本次修改仍在 llama/ 里，补丁未更新。请修正后重试。', file=sys.stderr)
        raise
    replace_file(STAMP, signature(data))
    if data:
        print('自检通过。请把 solution/native.hpp 和 solution/backend.patch 一起提交到本组 Fork。')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc))
