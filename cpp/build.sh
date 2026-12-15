#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
UNAME_S="$(uname -s)"
if [ "$UNAME_S" = "Darwin" ]; then
    OUT="$DIR/libemu_cpp.dylib"
else
    OUT="$DIR/libemu_cpp.so"
fi
CXX="${CXX:-$(command -v clang++ || command -v c++)}"
"$CXX" -O3 -std=c++17 -shared -fPIC -Wall -Wextra -Wno-unused-parameter "$DIR/emu_core.cpp" -o "$OUT"
"$CXX" -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers "$DIR/emu_core.cpp" "$DIR/bench_cpp.cpp" -o "$DIR/bench_cpp"
echo "Built $OUT and $DIR/bench_cpp"
