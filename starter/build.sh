#!/bin/sh
# 三个目标共用编译选项。单独运行时，我们只编译原程序。
set -eu
cd "$(dirname "$0")"
: "${LLAMA_SRC:=/opt/llama}"
: "${LLAMA_LIB:=/opt/build/bin}"
case "${1:-baseline}" in
    baseline) set -- main.cpp -o runner ;;
    native)   set -- -DCOURSE_NATIVE main.cpp -o ../build_native ;;
    python)   set -- -fPIC -shared api.cpp -o ../cpu_backend.so ;;
    *) echo "未知的编译目标 $1" >&2; exit 1 ;;
esac
"${CXX:-c++}" -std=c++17 -O3 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
    "$@" -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama
