#!/bin/zsh
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
cd "${0:A:h}"
.venv/bin/python -u sd_onset.py > out/sd_onset.log 2>&1
