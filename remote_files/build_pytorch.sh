#!/usr/bin/env bash
set -euo pipefail

EXT_SUFFIX=$(python3-config --extension-suffix)

python3 - <<'PY' > /tmp/spectral_conv_torch_flags.sh
from torch.utils.cpp_extension import include_paths, library_paths
print('TORCH_INCS="' + ' '.join('-I'+p for p in include_paths()) + ' -I/usr/include/python3.10"')
print('TORCH_LIBDIRS="' + ' '.join('-L'+p for p in library_paths()) + '"')
PY
source /tmp/spectral_conv_torch_flags.sh

g++ -O2 -std=c++17 -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 ${TORCH_INCS} \
  -c spectral_conv_ext.cpp -o spectral_conv_ext_cpp.o

g++ -shared -fPIC \
  spectral_conv_ext_cpp.o \
  ${TORCH_LIBDIRS} \
  -lc10 -ltorch -ltorch_cpu -ltorch_python \
  -o spectral_conv_ext${EXT_SUFFIX}
