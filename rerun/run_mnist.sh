#!/bin/zsh
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
cd "${0:A:h}"
.venv/bin/python -I -u real_mnist.py > out/real_mnist.log 2>&1
