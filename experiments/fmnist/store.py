"""Read / write run artifacts (weights, config, metrics) so that they live on a Modal Volume, not on the cluster.

Layout: run dir experiments/sd_out/fmnist/<run>/ locally  <->  <VOLUME>:sd_out/fmnist/<run>/ on Modal.

Inside a Modal container (launched with .claude/skills/modal-gpu/modal_run.py), experiments/sd_out is a symlink into
the mounted Volume, so writes go straight to it; save_*() then calls commit(), so checkpoints survive a timeout or a
killed container (and --resume picks them up on the next launch).

On the cluster (no mount), load_*() fall back to reading the file from the Volume into memory (nothing written to
disk), and pull() fetches only the light files (json / png / csv) unless asked for weights.

    import store
    store.save_torch(state, run_dir, "ema.pt");  store.save_json(cfg, run_dir, "config.json")
    sd  = store.load_torch(run_dir, "ema.pt")            # local file if present, else streamed from the Volume
    cfg = store.load_json(run_dir, "config.json")

CLI (from the repo root; uses the `modal` command, so the system python with modal installed, not .venv):
    python3 experiments/fmnist/store.py ls [run]
    python3 experiments/fmnist/store.py pull <run> [--weights]      # -> experiments/sd_out/fmnist/<run>/
    python3 experiments/fmnist/store.py push <run>                  # upload a locally trained run

Config: FMNIST_VOLUME (default smoothop-outputs, the launcher's output Volume), MODAL_ENVIRONMENT
(default Diffusion-Creativity: the account has no volume access in the workspace's `main` environment).
"""

import io
import json
import os
import subprocess
import sys

VOLUME = os.environ.get("FMNIST_VOLUME", "smoothop-outputs")
ENV = os.environ.get("MODAL_ENVIRONMENT", "Diffusion-Creativity")
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL_ROOT = os.path.join(_REPO, "experiments", "sd_out", "fmnist")
LIGHT = (".json", ".png", ".csv", ".txt")


def in_modal():
    return bool(os.environ.get("MODAL_TASK_ID"))


def remote_path(run_dir, name=""):
    """experiments/sd_out/fmnist/<run>[/name] -> sd_out/fmnist/<run>[/name] (path inside the Volume)."""
    rel = os.path.relpath(os.path.realpath(os.path.join(run_dir, name)) if in_modal() else os.path.abspath(os.path.join(run_dir, name)),
                          "/outputs" if in_modal() else os.path.join(_REPO, "experiments"))
    if rel.startswith(".."):
        raise ValueError(f"{run_dir} is not under experiments/sd_out/ (cannot map it to the Volume)")
    return rel


def _modal(*a, capture=True):
    cmd = ["modal", *a]
    r = subprocess.run(cmd, capture_output=capture)
    if r.returncode:
        err = r.stderr.decode(errors="replace") if capture else ""
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{err.strip()}")
    return r.stdout if capture else None


# ------------------------------------------------------------------ write
def commit():
    """Persist Volume writes now (in a container; a no-op elsewhere)."""
    if not in_modal():
        return
    try:
        import modal
        modal.Volume.from_name(VOLUME).commit()
    except Exception as e:  # the launcher commits at exit anyway
        print(f"[store] commit failed ({e}); will be committed when the job exits", flush=True)


def _atomic(path, write):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    write(tmp)
    os.replace(tmp, path)


def save_torch(obj, run_dir, name, sync=True):
    import torch
    _atomic(os.path.join(run_dir, name), lambda p: torch.save(obj, p))
    if sync:
        commit()


def save_json(obj, run_dir, name, sync=False):
    _atomic(os.path.join(run_dir, name), lambda p: json.dump(obj, open(p, "w"), indent=2, default=float))
    if sync:
        commit()


# ------------------------------------------------------------------ read
def exists(run_dir, name):
    if os.path.exists(os.path.join(run_dir, name)):
        return True
    if in_modal():
        return False
    try:
        return any(e["filename"].endswith("/" + name) for e in ls(remote_path(run_dir)))
    except Exception:
        return False


def read_bytes(run_dir, name):
    path = os.path.join(run_dir, name)
    if os.path.exists(path):
        return open(path, "rb").read()
    if in_modal():
        raise FileNotFoundError(path)
    print(f"[store] {name}: reading {VOLUME}:{remote_path(run_dir, name)} (env {ENV})", flush=True)
    return _modal("volume", "get", "-e", ENV, VOLUME, remote_path(run_dir, name), "-")


def load_torch(run_dir, name, map_location="cpu"):
    import torch
    return torch.load(io.BytesIO(read_bytes(run_dir, name)), map_location=map_location)


def load_json(run_dir, name, default=None):
    try:
        return json.loads(read_bytes(run_dir, name))
    except (FileNotFoundError, RuntimeError):
        if default is not None:
            return default
        raise


# ------------------------------------------------------------------ sync
def ls(path="sd_out/fmnist"):
    return json.loads(_modal("volume", "ls", "-e", ENV, "--json", VOLUME, path))


def pull(run, weights=False):
    """Copy a run's light files (and the weights if asked) from the Volume to experiments/sd_out/fmnist/<run>/."""
    dest = os.path.join(LOCAL_ROOT, run)
    os.makedirs(dest, exist_ok=True)
    stack, n = [f"sd_out/fmnist/{run}"], 0
    while stack:
        for e in ls(stack.pop()):
            f = e["filename"]
            if e["type"] == "dir":
                stack.append(f)
            elif weights or f.endswith(LIGHT):
                local = os.path.join(_REPO, "experiments", f)
                os.makedirs(os.path.dirname(local), exist_ok=True)
                _modal("volume", "get", "-e", ENV, "--force", VOLUME, f, local)
                n += 1
    print(f"[store] pulled {n} files -> {dest}" + ("" if weights else "  (weights left on the Volume; --weights to fetch)"))


def push(run):
    src = os.path.join(LOCAL_ROOT, run)
    _modal("volume", "put", "-e", ENV, "--force", VOLUME, src, f"sd_out/fmnist/{run}", capture=False)
    print(f"[store] pushed {src} -> {VOLUME}:sd_out/fmnist/{run}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="FMNIST runs on the Modal Volume")
    p.add_argument("cmd", choices=["ls", "pull", "push"])
    p.add_argument("run", nargs="?", default="")
    p.add_argument("--weights", action="store_true", help="pull: also fetch *.pt")
    a = p.parse_args()
    if a.cmd == "ls":
        try:
            entries = ls(f"sd_out/fmnist/{a.run}".rstrip("/"))
        except RuntimeError as e:
            sys.exit(f"[store] nothing at {VOLUME}:sd_out/fmnist/{a.run} (env {ENV})\n{e}")
        for e in entries:
            print(f"{e['type']:4s} {e.get('size', ''):>10}  {e['filename']}")
    elif not a.run:
        sys.exit(f"{a.cmd} needs a run name")
    elif a.cmd == "pull":
        pull(a.run, a.weights)
    else:
        push(a.run)
