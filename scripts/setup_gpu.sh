#!/usr/bin/env bash
# Set up a rented GPU pod (Runpod, Linux + NVIDIA GPU) for the replication runs.
#
# Run ON THE POD, from the repo folder:
#     cd /workspace/DLiP-Project1 && bash scripts/setup_gpu.sh
#
# What it does:
#   1. installs tmux and rsync (needed for the long runs and for copying data / results)
#   2. makes a Python 3.11 environment in /workspace/venv with exactly the versions we use on
#      the Mac Studio: TensorFlow 2.18.1 (with CUDA libraries), Keras 3.8.0, NumPy 1.26.4
#   3. prints the versions and checks that TensorFlow sees the GPU
#
# /workspace is the pod's volume: it survives a pod restart, the rest of the disk does not.
set -euo pipefail

WS=/workspace
VENV="$WS/venv"

echo "== GPU =="
# On a shared ("Dynamic") GPU there are no /dev/nvidia* devices and nvidia-smi may fail: not fatal.
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "(nvidia-smi not available: fine on a shared GPU)"

echo "== System packages (tmux, rsync) =="
if ! command -v tmux >/dev/null || ! command -v rsync >/dev/null; then
    apt-get update -qq && apt-get install -y -qq tmux rsync >/dev/null
fi

echo "== Python 3.11 environment in $VENV =="
pip install -q uv
uv venv --python 3.11 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
uv pip install -q \
    "tensorflow[and-cuda]==2.18.1" \
    "keras==3.8.0" \
    "numpy==1.26.4" \
    "pandas>=2.2" \
    "pyarrow"

# Shared GPU: TensorFlow must not reserve the whole card, only what it needs.
grep -q TF_FORCE_GPU_ALLOW_GROWTH "$VENV/bin/activate" || echo 'export TF_FORCE_GPU_ALLOW_GROWTH=true' >> "$VENV/bin/activate"
export TF_FORCE_GPU_ALLOW_GROWTH=true

echo "== Check =="
python - <<'EOF'
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import sys, numpy, tensorflow as tf, keras
print("python", sys.version.split()[0], "| numpy", numpy.__version__,
      "| tensorflow", tf.__version__, "| keras", keras.__version__)
assert tf.__version__ == "2.18.1" and keras.__version__ == "3.8.0" and numpy.__version__ == "1.26.4"
gpus = tf.config.list_physical_devices("GPU")
print("GPUs:", gpus)
assert gpus, "TensorFlow does not see a GPU"
EOF

echo
echo "Setup done. In every new shell on the pod:  source $VENV/bin/activate"
