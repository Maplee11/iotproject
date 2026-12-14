#!/bin/sh
# 请在仓库根目录执行。--experiment 同时构建用于标定和对照的原程序。
set -eu
cd "$(dirname "$0")/.."
python3 -B framework --verify >/dev/null
if [ -z "${LLAMA_SRC:-}" ] && [ -z "${LLAMA_LIB:-}" ]; then
    echo "使用仓库内的 llama.cpp CPU 源码。首次构建需要几分钟。" >&2
    bundled=$(python3 -B framework/backend.py)
    LLAMA_SRC="$bundled/source"
    LLAMA_LIB="$bundled/compiled/bin"
elif [ ! -f "${LLAMA_SRC:-}/include/llama.h" ] || [ ! -d "${LLAMA_LIB:-}" ]; then
    echo "请同时指定正确的 LLAMA_SRC 和 LLAMA_LIB，或执行 unset LLAMA_SRC LLAMA_LIB 使用随附源码。" >&2
    exit 1
fi
export LLAMA_SRC LLAMA_LIB
if [ "${1:-}" = --experiment ] || [ -f solution/native.hpp ]; then
    sh framework/starter/build.sh
fi
if [ -f solution/native.hpp ]; then
    if [ -f solution/backend.patch ]; then
        patched=$(python3 -B framework/backend.py "$LLAMA_SRC" solution/backend.patch)
        LLAMA_SRC="$patched/source"
        LLAMA_LIB="$patched/patched/bin"
    fi
    sh framework/starter/build.sh native
else
    sh framework/starter/build.sh python
fi
cat > framework/runner <<'EOF'
#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ -f solution/native.hpp ]; then
    if [ "$4" = on ]; then exec ./framework/build_native "$@"; fi
    exec ./framework/starter/runner "$@"
fi
export PYTHONPATH="$PWD/framework"
exec python3 -B -c 'import sys, runtime; runtime.main(*sys.argv[1:])' "$@"
EOF
chmod +x framework/runner
