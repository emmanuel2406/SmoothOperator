#!/bin/zsh
# Low-memory SD reruns, one after another. MPS allocations capped (~6 GB).
export HF_HUB_OFFLINE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4
cd "${0:A:h}"
.venv/bin/python -u sd_kappa_gate.py > out/sd_kappa_gate.log 2>&1
.venv/bin/python -u sd_prompt_switch.py > out/sd_prompt_switch.log 2>&1
echo ALL_DONE >> out/sd_prompt_switch.log
