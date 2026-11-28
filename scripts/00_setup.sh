#!/usr/bin/env bash
# Create output folders and check the environment.
set -euo pipefail
export PY=/root/miniconda3/bin/python          # change if needed
$PY - <<'EOF'
import torch, torchvision
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
EOF
mkdir -p ckpt out logs matrix
echo "[ok] environment ready"
