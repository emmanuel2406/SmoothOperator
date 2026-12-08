"""Run any repo command on Modal as if it ran locally: small result files come back into this checkout.

    MODAL_ENVIRONMENT=Diffusion-Creativity modal run scripts/modal_run.py --cmd "./scripts/run_fmnist.sh"
    MODAL_ENVIRONMENT=Diffusion-Creativity modal run scripts/modal_run.py --cmd "cd rerun && python real_mnist.py"
    MODAL_ENVIRONMENT=Diffusion-Creativity modal run scripts/modal_run.py --cmds-file runs/modal/jobs.txt   # one container per line, in parallel

Env (read locally at launch): MODAL_ENVIRONMENT (the team has no access to the workspace's `main` env),
MODAL_GPU (default A100-40GB; e.g. L4 or T4 for small jobs, `cpu` for numpy-only scripts), MODAL_TIMEOUT_MIN (default 60).

Inside the container the repo is at /root/repo. Output dirs that later runs read back are kept on the
`smoothop-outputs` Volume (PERSIST below; a dir's committed files seed it on first use). Model weights, datasets and HF
downloads are cached on the `smoothop-cache` Volume. Both Volumes are created on first use.

After each command, files it wrote are copied back to the same paths in this checkout, except weights/arrays
(SKIP_EXT) and files over 10 MB, which stay on the Volume (fetch with `modal volume get` or experiments/fmnist/store.py).
"""

import os
import shutil
import subprocess
import sys
import time

import modal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.environ.get("MODAL_GPU", "A100-40GB")
TIMEOUT_MIN = int(os.environ.get("MODAL_TIMEOUT_MIN", "60"))
PERSIST = {"experiments/sd_out": "/outputs/sd_out", "rerun/out": "/outputs/rerun/out"}
SKIP_EXT = (".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz", ".tmp")
MAX_FILE, MAX_TOTAL = 10 << 20, 200 << 20

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "scikit-learn", "matplotlib", "pillow",
                 "diffusers", "transformers", "accelerate", "safetensors", "modal")
    .add_local_dir(REPO, "/root/repo", ignore=[".git", ".venv", "**/.venv", ".cache", "runs", "experiments/sd_out",
                                               "**/__pycache__", "**/*.pdf", "**/.DS_Store"])
)
outputs = modal.Volume.from_name("smoothop-outputs", create_if_missing=True)
cache = modal.Volume.from_name("smoothop-cache", create_if_missing=True)
app = modal.App("smoothop", image=image)


def _persist(rel, vol):
    """Put repo dir `rel` on the Volume at `vol`; its committed files seed the Volume without overwriting results."""
    os.makedirs(vol, exist_ok=True)
    if os.path.isdir(rel) and not os.path.islink(rel):
        for root, _, files in os.walk(rel):
            dst = os.path.join(vol, os.path.relpath(root, rel))
            os.makedirs(dst, exist_ok=True)
            for f in files:
                if not os.path.exists(os.path.join(dst, f)):
                    shutil.copy2(os.path.join(root, f), dst)
        shutil.rmtree(rel)
    if not os.path.lexists(rel):
        os.makedirs(os.path.dirname(rel) or ".", exist_ok=True)
        os.symlink(vol, rel)


def _changed(since):
    """Small files written by this run, keyed by repo-relative path (weights and big files stay on the Volume)."""
    roots = [(".", ".")] + [(vol, rel) for rel, vol in PERSIST.items() if os.path.isdir(vol)]
    found, total, kept_on_volume = {}, 0, 0
    for top, prefix in roots:
        for root, _, files in os.walk(top):  # does not follow the PERSIST symlinks; they are walked as their own roots
            for f in files:
                p = os.path.join(root, f)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if st.st_mtime < since or "__pycache__" in p:
                    continue
                if f.endswith(SKIP_EXT) or st.st_size > MAX_FILE or total + st.st_size > MAX_TOTAL:
                    kept_on_volume += 1
                    continue
                found[os.path.normpath(os.path.join(prefix, os.path.relpath(p, top)))] = open(p, "rb").read()
                total += st.st_size
    return found, kept_on_volume


@app.function(gpu=None if GPU.lower() == "cpu" else GPU, timeout=TIMEOUT_MIN * 60,
              volumes={"/outputs": outputs, "/cache": cache})
def run(cmd: str):
    os.chdir("/root/repo")
    for rel, vol in PERSIST.items():
        _persist(rel, vol)
    env = dict(os.environ, SMOOTHOP_CACHE="/cache", HF_HOME="/cache/huggingface", TORCH_HOME="/cache/torch",
               FMNIST_VOLUME="smoothop-outputs", PYTHONUNBUFFERED="1")
    start = time.time() - 1
    print(f"[modal_run] $ {cmd}", flush=True)
    try:
        code = subprocess.run(["bash", "-c", cmd], env=env).returncode
    finally:
        outputs.commit()
        cache.commit()
    files, kept = _changed(start)
    return code, files, kept


@app.local_entrypoint()
def main(cmd: str = "", cmds_file: str = ""):
    cmds = [cmd] if cmd else []
    if cmds_file:
        cmds += [l.strip() for l in open(cmds_file) if l.strip() and not l.lstrip().startswith("#")]
    if not cmds:
        sys.exit("give --cmd or --cmds-file")
    print(f"[modal_run] {len(cmds)} job(s) on {GPU}, timeout {TIMEOUT_MIN} min")
    failed, n_files, n_kept = [], 0, 0
    results = list(run.map(cmds, return_exceptions=True))  # drain fully; a half-read stream warns on close
    for c, r in zip(cmds, results):
        if isinstance(r, BaseException):
            failed.append((c, repr(r)))
            continue
        code, files, kept = r
        for rel, data in files.items():
            dst = os.path.join(REPO, rel)
            if not os.path.realpath(dst).startswith(REPO + os.sep):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as fh:
                fh.write(data)
        n_files, n_kept = n_files + len(files), n_kept + kept
        if code:
            failed.append((c, code))
    for c, r in failed:
        print(f"[modal_run] FAILED ({r}): {c}")
    print(f"[modal_run] {len(cmds) - len(failed)}/{len(cmds)} ok; {n_files} result files copied into this checkout"
          + (f", {n_kept} weights/large files left on the smoothop-outputs Volume" if n_kept else ""))
    if failed:
        sys.exit(1)
