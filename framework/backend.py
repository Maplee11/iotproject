"""在独立源码副本上构建后端。仅供固定的 build.sh 调用。"""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

FRAMEWORK = Path(__file__).resolve().parent
REVISION = "b74d39007538b9785dba36efee303149a0acb4f6"
ARCHIVE = FRAMEWORK / "vendor" / f"llama.cpp-{REVISION[:7]}-cpu.tar.gz"


def compile_library(src, out):
    if not shutil.which("cmake"):
        raise SystemExit("缺少 CMake。请按 docs/实验说明.md 安装系统构建工具。")
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or "4"
    if not jobs.isdecimal() or int(jobs) < 1:
        raise SystemExit("CMAKE_BUILD_PARALLEL_LEVEL 请填正整数")
    opts = ["GGML_METAL", "GGML_CUDA", "GGML_VULKAN", "GGML_HIP", "GGML_SYCL",
            "GGML_CPU_KLEIDIAI",
            "LLAMA_BUILD_COMMON", "LLAMA_BUILD_APP", "LLAMA_BUILD_TESTS",
            "LLAMA_BUILD_EXAMPLES", "LLAMA_BUILD_TOOLS", "LLAMA_BUILD_SERVER"]
    configure = ["cmake", "-S", src, "-B", out, "-DCMAKE_BUILD_TYPE=Release",
                 "-DBUILD_SHARED_LIBS=ON", "-DLLAMA_BUILD_COMMIT=" + REVISION,
                 *[f"-D{opt}=OFF" for opt in opts]]
    log = out.parent / "configure.log"
    with log.open("wb") as stream:
        result = subprocess.run(configure, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf-8", errors="replace")[-3000:], file=sys.stderr)
        raise SystemExit(f"CMake 配置失败，请检查 C、C++ 编译器和构建工具。完整记录见 {log}")
    subprocess.run(["cmake", "--build", out, "--target", "llama", "-j", jobs],
                   stdout=sys.stderr, check=True)


def bundled():
    """仅从课程仓库的固定源码包构建，不访问网络。"""
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    manifest = (FRAMEWORK / "manifest.sha256").read_text(encoding="utf-8").splitlines()
    if f"{digest}  framework/vendor/{ARCHIVE.name}" not in manifest:
        raise ValueError("请从课程仓库恢复依赖源码包")
    root = FRAMEWORK.parent / "build" / ("llama-" + digest[:12])
    src = root / "source"
    if not src.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as work, tarfile.open(ARCHIVE, "r:gz") as archive:
            for item in archive:
                if item.isdir():
                    continue
                path = Path(item.name)
                if not item.isfile() or path.is_absolute() or ".." in path.parts:
                    raise ValueError("依赖包中有异常路径")
                target = Path(work) / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as source, target.open("xb") as dst:
                    shutil.copyfileobj(source, dst)
            Path(work).rename(src)
    compile_library(src, root / "compiled")
    return root


def build(original, patch):
    # 按补丁内容区分构建目录。同一份补丁再次编译时可复用已有产物。
    data = patch.read_bytes()
    digest = hashlib.sha256(REVISION.encode() + os.fsencode(original) + b'\0' + data).hexdigest()
    root = Path("build").resolve() / ("backend-" + digest)
    src, out = root / "source", root / "patched"
    if not (root / "applied").exists():
        root.mkdir(parents=True, exist_ok=True)
        if src.exists():
            raise ValueError(f"上次准备源码时中断，请先移走 {root}")
        if any(line.startswith((b"rename ", b"copy ", b"old mode ", b"new mode ", b"new file mode 120", b"GIT binary patch")) for line in data.splitlines()):
            raise ValueError("后端补丁请只保留源码文本改动")
        # 在独立的源码副本里应用补丁，避免路径指向课程仓库。
        shutil.copytree(original, src, ignore=shutil.ignore_patterns(".git", "build"))
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=src)
        git("init", "-q")
        changes = git("apply", "--numstat", "-z", patch).split(b"\0")
        names = [item.decode().split("\t", 2)[2] for item in changes if item]
        if not names or any(not name.startswith(("src/", "ggml/src/")) or
                            ".." in Path(name).parts or
                            Path(name).suffix not in (".c", ".cc", ".cpp", ".h", ".hpp", ".inc", ".S")
                            for name in names):
            raise ValueError("后端补丁仅可修改 src/ 和 ggml/src/ 中的实现源码")
        git("apply", "--check", patch)
        git("apply", patch)
        (root / "applied").touch()
    compile_library(src, out)
    return root


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(bundled())
    else:
        print(build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()))
