#!/bin/sh
# 请在仓库根目录执行。--experiment 同时构建用于标定和对照的原程序。
set -eu
: "${LLAMA_SRC:=/opt/llama}"
: "${LLAMA_LIB:=/opt/build/bin}"
export LLAMA_SRC LLAMA_LIB
python3 -B verify.py --build
if [ "${1:-}" = --experiment ] || [ -f solution/native.hpp ]; then
    sh starter/build.sh
fi
if [ -f solution/native.hpp ]; then
    if [ -f solution/backend.patch ]; then
        patched=$(python3 -B backend.py "$LLAMA_SRC" solution/backend.patch)
        LLAMA_SRC="$patched/source"
        LLAMA_LIB="$patched/patched/bin"
    fi
    sh starter/build.sh native
else
    sh starter/build.sh python
fi
cat > runner <<'EOF'
#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -f solution/native.hpp ]; then
    if [ "$4" = on ]; then exec ./build_native "$@"; fi
    exec ./starter/runner "$@"
fi
exec python3 -B -c 'import sys, runtime; runtime.main(*sys.argv[1:])' "$@"
EOF
chmod +x runner
