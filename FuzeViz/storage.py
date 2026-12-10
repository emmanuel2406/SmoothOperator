"""Trajectory files on a Modal Volume, so large tensors never accumulate on the local cluster.

A local directory LOCAL_ROOT is mirrored by the Volume's root:

    <LOCAL_ROOT>/sd_out/fmnist/s2c2/fuzeviz/traj_x.pt   <->   <VOLUME>:sd_out/fmnist/s2c2/fuzeviz/traj_x.pt

- Inside a Modal container that mounts VOLUME at MOUNT, with <LOCAL_ROOT>/<top> symlinked into MOUNT (modal_app.py
  sets this up), `save` writes through the symlink and commits the Volume.
- Anywhere else, `save` writes to a private temp dir, runs `modal volume put`, and deletes the temp copy. `load`
  and `read_bytes` read a local file if one exists, else download to a temp dir, read into memory, and delete it.
  Nothing is left on disk. `local=True` keeps a plain local file instead.

Configuration: defaults.py values, each overridable by an environment variable:
    FUZEVIZ_VOLUME, FUZEVIZ_LOCAL_ROOT (absolute, or relative to the cwd), FUZEVIZ_MOUNT,
    MODAL_PROFILE / FUZEVIZ_MODAL_PROFILE, MODAL_ENVIRONMENT / FUZEVIZ_MODAL_ENVIRONMENT.
The profile and environment are passed to every `modal` subprocess, so the globally active profile is never changed.
"""

import io
import os
import shutil
import subprocess
import tempfile

import torch

from . import defaults as DF

_PKG = os.path.dirname(os.path.abspath(__file__))


def _cfg(name, default):
    return os.environ.get(f"FUZEVIZ_{name}", os.environ.get(name, default) if name.startswith("MODAL_") else default)


VOLUME = _cfg("VOLUME", DF.VOLUME)
PROFILE = _cfg("MODAL_PROFILE", DF.MODAL_PROFILE)
ENV = _cfg("MODAL_ENVIRONMENT", DF.MODAL_ENVIRONMENT)
MOUNT = _cfg("MOUNT", DF.MOUNT)
LOCAL_ROOT = os.path.abspath(os.environ.get("FUZEVIZ_LOCAL_ROOT") or os.path.join(os.path.dirname(_PKG), DF.LOCAL_ROOT))


def in_modal():
    return bool(os.environ.get("MODAL_TASK_ID"))


def volume_path(path):
    """Local path under LOCAL_ROOT -> path inside the Volume. Lexical on purpose: in a container, realpath() of the
    mount resolves to Modal's internal mount dir."""
    rel = os.path.relpath(os.path.abspath(path), LOCAL_ROOT)
    if rel == "." or rel.startswith(".."):
        raise ValueError(f"{path} is not under FUZEVIZ_LOCAL_ROOT={LOCAL_ROOT} (cannot map it to the Volume)")
    return rel


def modal_cli(*args):
    """Run `modal <args>` under PROFILE / ENV; returns stdout bytes, raises with stderr on failure."""
    env = dict(os.environ, MODAL_PROFILE=PROFILE, MODAL_ENVIRONMENT=ENV)
    r = subprocess.run(["modal", *args], capture_output=True, env=env)
    if r.returncode:
        raise RuntimeError(f"modal {' '.join(args)} failed:\n{r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def commit():
    """Persist Volume writes now (inside a container; a no-op elsewhere)."""
    if not in_modal():
        return
    try:
        import modal
        modal.Volume.from_name(VOLUME).commit()
    except Exception as e:  # modal_app.py commits again when the function returns
        print(f"[fuzeviz] commit failed ({e}); will be committed when the job exits", flush=True)


def save(obj, path, local=False):
    """torch.save `obj` to the Volume at the twin of `path` (see module doc). Returns a description of where."""
    if local or in_modal():
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)
        if local:
            where = path
        else:
            commit()
            where = f"{VOLUME}:{volume_path(path)}"
    else:
        remote = volume_path(path)
        d = tempfile.mkdtemp(prefix="fuzeviz_")
        try:
            tmp = os.path.join(d, os.path.basename(path))
            torch.save(obj, tmp)
            modal_cli("volume", "put", "--force", VOLUME, tmp, remote)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        where = f"{VOLUME}:{remote} (profile {PROFILE}, env {ENV}; no local copy kept)"
    print(f"[fuzeviz] saved {where}", flush=True)
    return where


def read_bytes(path):
    """Bytes of a local file if it exists, else of its Volume twin (via a temp dir that is deleted afterwards;
    `modal volume get ... -` would append a status line to stdout and corrupt the bytes)."""
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    if in_modal():
        raise FileNotFoundError(path)
    remote = volume_path(path)
    print(f"[fuzeviz] reading {VOLUME}:{remote} (profile {PROFILE}, env {ENV})", flush=True)
    d = tempfile.mkdtemp(prefix="fuzeviz_")
    try:
        tmp = os.path.join(d, os.path.basename(path))
        modal_cli("volume", "get", "--force", VOLUME, remote, tmp)
        with open(tmp, "rb") as f:
            return f.read()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def load(path):
    """torch.load from a local file, else from the Volume (nothing written to disk)."""
    return torch.load(io.BytesIO(read_bytes(path)), map_location="cpu", weights_only=False)


def ls(path):
    """Entries under a local path's Volume twin (list of dicts from `modal volume ls --json`)."""
    import json
    return json.loads(modal_cli("volume", "ls", "--json", VOLUME, volume_path(path)))
