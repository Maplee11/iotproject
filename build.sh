#!/bin/sh
# 由教师维护。off 始终使用未改动的实现和后端。
set -eu
: "${LLAMA_SRC:=/opt/llama}"
: "${LLAMA_LIB:=/opt/build/bin}"
export LLAMA_SRC LLAMA_LIB
python3 -B verify.py --build
if [ -f solution/native.hpp ]; then
    (cd starter && sh build.sh)
    if [ -f solution/backend.patch ]; then
        patched=$(python3 -B backend.py "$LLAMA_SRC" solution/backend.patch)
        LLAMA_SRC="$patched/source"
        LLAMA_LIB="$patched/patched/bin"
    fi
    "${CXX:-c++}" -std=c++17 -O3 -DCOURSE_NATIVE -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
        starter/main.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -o build_native
    cat > runner <<'EOF'
#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$4" = on ]; then exec ./build_native "$@"; fi
exec ./starter/runner "$@"
EOF
else
    "${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
        starter/api.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -o cpu_backend.so
    cat > runner <<'EOF'
#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec python3 -B -c 'import sys, runtime; runtime.main(*sys.argv[1:])' "$@"
EOF
fi
chmod +x runner
