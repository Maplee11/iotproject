"""在独立源码副本上构建后端。仅供固定的 build.sh 调用。"""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys


def build(original, patch):
    # A separate tree per patch keeps incremental builds useful locally.
    digest = hashlib.sha256(os.fsencode(original) + b'\0' + patch.read_bytes()).hexdigest()
    root = Path("build").resolve() / ("backend-" + digest)
    src, out = root / "source", root / "patched"
    if not (root / "applied").exists():
        root.mkdir(parents=True, exist_ok=True)
        if src.exists():
            raise ValueError(f"上次准备源码时中断，请先移走 {root}")
        shutil.copytree(original, src, ignore=shutil.ignore_patterns(".git", "build"))
        if any(line.startswith((b"rename ", b"copy ", b"old mode ", b"new mode ", b"new file mode 120", b"GIT binary patch")) for line in patch.read_bytes().splitlines()):
            raise ValueError("后端补丁请只保留源码文本改动")
        # Avoid interpreting paths relative to the enclosing course repository.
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
    opts = ["GGML_METAL", "GGML_CUDA", "GGML_VULKAN", "GGML_HIP", "GGML_SYCL",
            "LLAMA_BUILD_TESTS", "LLAMA_BUILD_EXAMPLES", "LLAMA_BUILD_TOOLS", "LLAMA_BUILD_SERVER"]
    subprocess.run(["cmake", "-S", src, "-B", out, "-DCMAKE_BUILD_TYPE=Release",
                    *[f"-D{opt}=OFF" for opt in opts]], stdout=sys.stderr, check=True)
    subprocess.run(["cmake", "--build", out, "--target", "llama", "-j", "4"],
                   stdout=sys.stderr, check=True)
    return root


if __name__ == "__main__":
    print(build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()))
