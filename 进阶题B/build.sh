#!/usr/bin/env bash
# 构建 scatter_add C++ 扩展 (复用必选题 build_pytorch.sh 模式)
set -euo pipefail

EXT_SUFFIX=$(python3-config --extension-suffix)

python3 - <<'PY' > /tmp/scatter_torch_flags.sh
from torch.utils.cpp_extension import include_paths, library_paths
print('TORCH_INCS="' + ' '.join('-I'+p for p in include_paths()) + ' -I/usr/include/python3.10"')
print('TORCH_LIBDIRS="' + ' '.join('-L'+p for p in library_paths()) + '"')
PY
source /tmp/scatter_torch_flags.sh

g++ -O2 -std=c++17 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 -DTORCH_EXTENSION_NAME=scatter_ext \
  ${TORCH_INCS} \
  -c scatter_ext.cpp -o scatter_ext_cpp.o

g++ -shared -fPIC \
  scatter_ext_cpp.o \
  ${TORCH_LIBDIRS} \
  -lc10 -ltorch -ltorch_cpu -ltorch_python \
  -o scatter_ext${EXT_SUFFIX}

echo "✅ scatter_ext${EXT_SUFFIX} built"
ls -lh scatter_ext*.so