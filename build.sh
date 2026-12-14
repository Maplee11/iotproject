#!/bin/sh
# Default submission: Python scheduling, CPU model execution through the bundled adapter.
set -eu
: "${LLAMA_SRC:=/opt/llama}"
: "${LLAMA_LIB:=/opt/build/bin}"
"${CXX:-c++}" -std=c++17 -O3 -fPIC -shared -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  starter/api.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -o cpu_backend.so
cat > runner <<'EOF'
#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec python3 -B runtime.py "$@"
EOF
chmod +x runner
