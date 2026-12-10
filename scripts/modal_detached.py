"""Fire-and-forget Modal jobs that survive the launching machine (laptop sleep, SSH drop, session end).

scripts/modal_run.py dispatches jobs with `run.map` from a local entrypoint; if that client process dies, Modal cancels
the inputs, even under `modal run --detach`. Here the function lives in a *deployed* app and each command is
*spawned*: a spawned call on a deployed app runs to completion on its own, and its outputs go straight to the
`smoothop-outputs` Volume (experiments/sd_out in the container is a symlink to it), so nothing has to be copied back.

    export MODAL_PROFILE=sitan-chen-cs MODAL_ENVIRONMENT=Diffusion-Creativity
    modal deploy scripts/modal_detached.py                                  # once, and after editing code
    python scripts/modal_detached.py spawn runs/modal/cap_s2c2.txt          # one container per line; returns at once
    python scripts/modal_detached.py status runs/modal/cap_s2c2.txt         # done / running / failed per job

Call ids are kept in <cmds file>.calls.json (Modal keeps call results for 7 days). The deployed image holds a copy of
the repo code from deploy time, so redeploy after editing scripts. Env at deploy: MODAL_GPU (comma list = fallbacks,
default A100-40GB,A100-80GB,L40S), MODAL_TIMEOUT_MIN (default 120).
"""

import json
import os
import subprocess
import sys

import modal

APP = "smoothop-detached"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPUS = [g.strip() for g in os.environ.get("MODAL_GPU", "A100-40GB,A100-80GB,L40S").split(",") if g.strip()]
TIMEOUT_MIN = int(os.environ.get("MODAL_TIMEOUT_MIN", "120"))
PERSIST = {"experiments/sd_out": "/outputs/sd_out"}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "scikit-learn", "matplotlib", "pillow", "modal")
    .add_local_dir(REPO, "/root/repo", ignore=[".git", ".venv", "**/.venv", ".cache", "runs", "experiments/sd_out",
                                               ".claude/worktrees", "**/__pycache__", "**/*.pdf", "**/.DS_Store"])
)
outputs = modal.Volume.from_name("smoothop-outputs", create_if_missing=True)
cache = modal.Volume.from_name("smoothop-cache", create_if_missing=True)
app = modal.App(APP, image=image)


@app.function(gpu=GPUS if len(GPUS) > 1 else GPUS[0], timeout=TIMEOUT_MIN * 60,
              volumes={"/outputs": outputs, "/cache": cache})
def run(cmd: str):
    os.chdir("/root/repo")
    for rel, vol in PERSIST.items():
        os.makedirs(vol, exist_ok=True)
        if os.path.isdir(rel) and not os.path.islink(rel):
            subprocess.run(["cp", "-rn", f"{rel}/.", vol])
            subprocess.run(["rm", "-rf", rel])
        if not os.path.lexists(rel):
            os.makedirs(os.path.dirname(rel) or ".", exist_ok=True)
            os.symlink(vol, rel)
    env = dict(os.environ, SMOOTHOP_CACHE="/cache", TORCH_HOME="/cache/torch", HF_HOME="/cache/huggingface",
               FMNIST_VOLUME="smoothop-outputs", PYTHONUNBUFFERED="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print(f"[modal_detached] $ {cmd}", flush=True)
    try:
        code = subprocess.run(["bash", "-c", cmd], env=env).returncode
    finally:
        outputs.commit()
        cache.commit()
    if code:
        raise RuntimeError(f"exit {code}: {cmd}")
    return cmd


def _cmds(path):
    return [l.strip() for l in open(path) if l.strip() and not l.lstrip().startswith("#")]


def spawn(path):
    env = os.environ.get("MODAL_ENVIRONMENT")
    f = modal.Function.from_name(APP, "run", environment_name=env)
    calls = []
    for cmd in _cmds(path):
        fc = f.spawn(cmd)
        calls.append({"cmd": cmd, "call_id": fc.object_id})
        print(f"[spawn] {fc.object_id}  {cmd}")
    json.dump(calls, open(path + ".calls.json", "w"), indent=1)
    print(f"[spawn] {len(calls)} jobs; ids in {path}.calls.json. They keep running if this machine disconnects.")


def status(path):
    calls = json.load(open(path + ".calls.json"))
    counts = {}
    for c in calls:
        try:
            modal.FunctionCall.from_id(c["call_id"]).get(timeout=0)
            s = "done"
        except Exception as e:
            name = type(e).__name__
            if name == "TimeoutError" or (isinstance(e, TimeoutError) and "Function" not in name):
                s = "running/queued"
            else:  # the job raised (non-zero exit), hit the function timeout or was cancelled
                s = f"failed ({name}: {str(e)[:80]})"
        counts[s.split(" ")[0]] = counts.get(s.split(" ")[0], 0) + 1
        print(f"[status] {s:16s} {c['cmd']}")
    print(f"[status] {counts}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("spawn", "status"):
        sys.exit(__doc__)
    {"spawn": spawn, "status": status}[sys.argv[1]](sys.argv[2])
