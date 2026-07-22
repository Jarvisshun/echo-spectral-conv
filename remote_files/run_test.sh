#!/bin/bash
# Run test with proper environment

cd /workspace/ai4s/spectral_conv/torch_extension

# Set up library path - include all necessary SUPA libraries
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/torch_br/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/supa/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/supti/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/sulib/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/brumd/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/sudnn-eager/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/sublas/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/surand/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/sutlass/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/sufft/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/succl/lib/x86_64-linux-gnu:/usr/local/birensupa/sdk/1.11.0.0.rc2/tensor-engine/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/brperfworks/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/surtc/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/libsufile/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/sudbg/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/brjpegdec/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/deepep/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/bevc/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/suairan/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/brcc/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/brffmpeg/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/brbpp/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/brSimulator/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/suprofiler/bin/lib:/usr/local/birensupa/sdk/1.11.0.0.rc2/suprofiler/sudx/lib:$LD_LIBRARY_PATH

echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
echo ""
echo "=== Running Test ==="
python3 test_spectral_conv.py
