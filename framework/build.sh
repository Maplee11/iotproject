#!/bin/sh
# 请在仓库根目录执行。--experiment 同时构建用于标定和对照的原程序。
set -eu
cd "$(dirname "$0")/.."
: "${LLAMA_SRC:=/opt/llama}"
: "${LLAMA_LIB:=/opt/build/bin}"
export LLAMA_SRC LLAMA_LIB
python3 -B framework --verify >/dev/null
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
