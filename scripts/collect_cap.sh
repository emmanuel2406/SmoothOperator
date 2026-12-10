#!/bin/bash
# Collect a gain-cap Modal run spawned with scripts/modal_detached.py (cap_sweep.py shards + cap_record.py trajectories) from the smoothop-outputs
# Volume once you are back online. Nothing here depends on the session that launched the run: the containers write
# straight to the Volume, so this works from any machine with the modal client.
#   RUN=s2c2 NSHARDS=4 ./scripts/collect_cap.sh          # status only, until every file is there
#   RUN=s2c2 NSHARDS=4 FORCE=1 ./scripts/collect_cap.sh  # aggregate whatever is there now
set -e
cd "$(dirname "$0")/.."
export MODAL_PROFILE=${MODAL_PROFILE:-sitan-chen-cs} MODAL_ENVIRONMENT=${MODAL_ENVIRONMENT:-Diffusion-Creativity}
RUN=${RUN:-s2c2}; NSHARDS=${NSHARDS:-4}; NTRAJ=${NTRAJ:-15}
DIR=experiments/sd_out/fmnist/$RUN
ls_vol() { modal volume ls -e "$MODAL_ENVIRONMENT" smoothop-outputs "$1" 2>/dev/null | grep -c "$2" || true; }
shards=$(ls_vol "sd_out/fmnist/$RUN/gaincap" "shard_")
trajs=$(ls_vol "sd_out/fmnist/$RUN/gaincap/traj" "traj_")
echo "[collect] $RUN: $shards/$NSHARDS sweep shards, $trajs/$NTRAJ trajectories on the Volume"
CALLS=${CALLS:-runs/modal/cap_$RUN.txt}
[ -f "$CALLS.calls.json" ] && python scripts/modal_detached.py status "$CALLS" 2>/dev/null | tail -1   # jobs spawned with modal_detached.py
if [ "$shards" -lt "$NSHARDS" ] && [ "${FORCE:-0}" != 1 ]; then echo "[collect] not finished yet"; exit 0; fi
python experiments/fmnist/cap_analyze.py --run "$DIR" --fig_seeds 8
if [ "$trajs" -ge 1 ]; then .venv/bin/python experiments/fmnist/cap_umap.py --run "$DIR"; fi
python3 experiments/fmnist/store.py pull "$RUN" >/dev/null 2>&1 || true   # other light files (json/png/csv)
echo "[collect] figures in $DIR/gaincap/ and $DIR/gaincap/umap/"
