#!/bin/sh
# Run a Week 15 v3 script with the PyTorch venv. XGBoost needs an OpenMP runtime; we use the
# libomp that ships with PyTorch so nothing has to be installed system-wide.
HERE="$(cd "$(dirname "$0")" && pwd)"
OMP_DIR="$(dirname "$(find "$HERE/../.venv/lib" -name libomp.dylib -path '*torch/lib*' | head -1)")"
cd "$HERE" && DYLD_LIBRARY_PATH="$OMP_DIR" exec "$HERE/../.venv/bin/python" "$@"
