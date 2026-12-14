"""请在提交前核对固定文件和接口。复测时我会用独立保存的清单再检查一次。"""
import argparse
import hashlib
import inspect
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIST = 'framework.sha256'


def check_tree(folder, *, trusted=ROOT, exported=False):
    """只读文件，不导入被检查目录的模块。exported=True 用于教师导出的原始 Git 文件。"""
    folder, trusted = Path(folder), Path(trusted)
    manifest = (trusted / LIST).read_bytes()
    if folder != trusted and (not (folder / LIST).is_file() or (folder / LIST).read_bytes() != manifest):
        raise ValueError('框架校验清单与教师版本不同')
    readme = folder / 'README.md'
    if not readme.is_file() or not readme.read_bytes().strip():
        raise ValueError('请在仓库根目录保留 README.md，写明运行方法')
    files, changed = set(), []
    for line in manifest.decode().splitlines():
        sha, name = line.split('  ', 1)
        files.add(name)
        path = folder / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            changed.append(name)
    if changed:
        raise ValueError('请从课程仓库恢复固定文件 ' + '、'.join(changed))
    if exported:
        paths = [p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()]
    elif (folder / '.git').exists():
        paths = subprocess.check_output(['git','-C',folder,'ls-files','-z','--cached','--others',
                                         '--exclude-standard']).decode().strip('\0').split('\0')
    else:
        paths = []
    for name in paths:
        path = Path(name)
        if (name in files or name in (LIST,'README.md','PPT提纲.md','实验说明.md')
                or (len(path.parts)==1 and path.suffix.lower() in ('.ppt','.pptx'))):
            continue
        if not name.startswith('solution/'):
            raise ValueError('新增实现和测试请放在 solution/ 下，发现 ' + name)
    native = (folder / 'solution/native.hpp').is_file()
    if (folder / 'solution/backend.patch').exists() and not native:
        raise ValueError('使用 backend.patch 时请同时提供 solution/native.hpp')
    if not native and not (folder / 'solution/impl.py').is_file():
        raise ValueError('缺少 solution/impl.py')
    return 'C++' if native else 'Python'


def check_python():
    # 请只在本地自测或评测容器中执行。我们在宿主机上只核对文件。
    from policy import Baseline
    from runtime import Session
    from solution.impl import Implementation, Policy
    def layout(fn):
        return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]

    for cls, base, methods in [
            (Policy, Baseline, ('__init__','admit','hit','victim','after','thread_counts')),
            (Implementation, Session, ('__init__','infer'))]:
        if not issubclass(cls, base):
            raise ValueError(f'{cls.__name__} 须继承 {base.__name__}')
        for method in methods:
            if layout(getattr(cls, method)) != layout(getattr(base, method)):
                raise ValueError(f'请保留 {cls.__name__}.{method}{inspect.signature(getattr(base,method))} 的参数')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    try:
        route = check_tree(ROOT)
        if route == 'Python':
            check_python()
        if not args.build:
            print('固定文件核对通过。', 'C++ 签名由 sh build.sh 编译检查。' if route == 'C++'
                  else 'Python 接口检查通过。', '请继续运行 experiment.py --quick 检查真实推理。')
    except ValueError as exc:
        raise SystemExit(str(exc))
