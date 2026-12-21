#!/usr/bin/env bash
# Build the official LazyFox C++ implementation (Garrels et al., 2023) as the baseline.
# Clones https://github.com/TimGarrels/LazyFox into third_party/ (not committed) and
# compiles it with OpenMP. macOS: needs `brew install libomp`; Linux: g++ with -fopenmp.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party bin
[[ -d third_party/LazyFox ]] || git clone --depth 1 https://github.com/TimGarrels/LazyFox third_party/LazyFox
SRC=third_party/LazyFox/main.cpp
if [[ "$(uname)" == "Darwin" ]]; then
  OMP=$(brew --prefix libomp)
  clang++ -std=c++20 -O3 -Xpreprocessor -fopenmp -I"$OMP/include" -L"$OMP/lib" -lomp \
    -Ithird_party/LazyFox "$SRC" -o bin/LazyFox
else
  g++ -std=c++20 -O3 -fopenmp -Ithird_party/LazyFox "$SRC" -o bin/LazyFox
fi
echo "built bin/LazyFox"
