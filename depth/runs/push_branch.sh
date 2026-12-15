#!/bin/zsh
# Copies the rerun into the team repo's depth/ on branch davin-rerun, commits and pushes. Same selection as the
# commits of 7 and 10 December: scripts, notes, logs, JSON and figures. Leaves out model weights, sample arrays,
# image dumps, data, backups, empty files, files over 50 MB and the virtualenv. Usage: runs/push_branch.sh "commit message"
set -e
cd "$(dirname "$0")/.."            # run from depth/
REPO=../SmoothOperator
[ -n "$1" ] || { echo "usage: $0 \"commit message\""; exit 1; }
[ "$(git -C $REPO rev-parse --abbrev-ref HEAD)" = davin-rerun ] || { echo "repo is not on davin-rerun"; exit 1; }
rsync -a --min-size=1 --max-size=50000000 \
  --exclude=.venv/ --exclude=node_modules/ --exclude=/data/ --exclude=__pycache__/ --exclude=/out/switch_imgs/ --exclude=/out/onset_imgs/ \
  --exclude='/out/sd/*/' --exclude='*.pt' --exclude='*.npz' --exclude='*.npy' --exclude='*.pkl' --exclude='*.gz' \
  --exclude='*.bak' --exclude='*.pyc' --exclude=.DS_Store \
  ./ $REPO/depth/
cd $REPO
git add rerun
git diff --cached --quiet && { echo "nothing new to push"; exit 0; }
big=$(git diff --cached --name-only | while read f; do if [ -f "$f" ] && [ $(stat -f %z "$f") -gt 50000000 ]; then echo "$f"; fi; done)
if [ -n "$big" ]; then echo "too large: $big"; git reset -q; exit 1; fi
git diff --cached --stat | tail -1
git commit -q -m "$1"
git push origin davin-rerun
