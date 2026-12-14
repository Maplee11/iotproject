#!/bin/sh
set -eu
: "${LLAMA_SRC:=/opt/llama}"
: "${LLAMA_LIB:=/opt/build/bin}"
"${CXX:-c++}" -std=c++17 -O3 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" main.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -o runner
