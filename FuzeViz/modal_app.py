"""FuzeViz on Modal: record trajectories on a GPU, plot them on a CPU container; everything stays on the Volume.

From the repo root (system python with `modal`, not .venv), with the lab workspace (profile sitan-chen-cs, which owns
the smoothop Volumes) and its environment exported; the app refuses to start under any other profile:

    export MODAL_PROFILE=sitan-chen-cs MODAL_ENVIRONMENT=Diffusion-Creativity

    # record 256 trajectories (GPU), then plot them (CPU), then pull only the plots (png/gif/json/npz, a few MB)
    modal run FuzeViz/modal_app.py --run experiments/sd_out/imagenet/ej_imagenet \
        --record-args "--n 256" --viz-args "--methods pca,means" --pull

    modal run FuzeViz/modal_app.py --run ... --record-args "--n 512 --seed 1"            # record only
    modal run FuzeViz/modal_app.py --run ... --tag heun18_s1_n512 --viz-args "--n_show 32"  # plot only

The trajectory file (~100-300 MB) is written to smoothop-outputs:sd_out/<family>/<run>/fuzeviz/ and never copied to
the cluster. Training images come from the same places train.py used: FashionMNIST is downloaded into the
smoothop-cache Volume, ImageNet reads the per-class caches already uploaded there (datasets/imagenet_subset/).

Same image and package pins as .claude/skills/modal-gpu/modal_run.py, so samples match the other Modal runs.
Knobs (env vars, read when the app is defined): MODAL_GPU (default A100-40GB), MODAL_TIMEOUT_MIN (default 30).
"""

import os
import shlex
import subprocess
from pathlib import Path

import modal

LAB_PROFILE = "sitan-chen-cs"
if modal.is_local() and os.environ.get("MODAL_PROFILE") != LAB_PROFILE:
    # `modal run` picks the workspace before this file is imported, so it cannot be switched from here.
    raise SystemExit(f"[fuzeviz] run with MODAL_PROFILE={LAB_PROFILE} (the workspace that owns the smoothop Volumes):\n"
                     f"  export MODAL_PROFILE={LAB_PROFILE} MODAL_ENVIRONMENT=Diffusion-Creativity")

REPO_REMOTE = "/root/repo"
REPO_LOCAL = Path(__file__).resolve().parents[1] if modal.is_local() else Path(REPO_REMOTE)
GPU = os.environ.get("MODAL_GPU", "A100-40GB")
TIMEOUT_MIN = int(os.environ.get("MODAL_TIMEOUT_MIN", "30"))
OUT_VOLUME = os.environ.get("FUZEVIZ_VOLUME", "smoothop-outputs")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.7.1",
        "diffusers==0.41.0",
        "pillow==12.3.0",
        "numpy==2.2.6",
        "scipy==1.15.3",
        "matplotlib==3.10.9",
        # --methods umap (same versions as the repo .venv)
        "umap-learn==0.6.0",
        "numba==0.68.1",
        "scikit-learn==1.7.2",
    )
    .env({
        "HF_HOME": "/cache/huggingface",
        "TORCH_HOME": "/cache/torch",
        "PYTHONUNBUFFERED": "1",
        "FUZEVIZ_VOLUME": OUT_VOLUME,
        "FMNIST_VOLUME": OUT_VOLUME,  # experiments/fmnist/store.py (weights / config reads)
    })
    .add_local_dir(
        REPO_LOCAL,
        REPO_REMOTE,
        ignore=[".venv", ".git", "**/__pycache__", "**/.DS_Store", ".cache", ".claude",
                "experiments/sd_out", "runs", "google-score-smoothing", "*.pdf", "*.png", "FuzeViz/assets"],
    )
)

cache_vol = modal.Volume.from_name("smoothop-cache", create_if_missing=True)
out_vol = modal.Volume.from_name(OUT_VOLUME, create_if_missing=True)
app = modal.App("fuzeviz", image=image)
VOLS = {"/cache": cache_vol, "/outputs": out_vol}


def _shell(module, args):
    os.chdir(REPO_REMOTE)
    os.makedirs("/outputs/sd_out", exist_ok=True)
    if not os.path.lexists("experiments/sd_out"):
        os.symlink("/outputs/sd_out", "experiments/sd_out")
    out_vol.reload()
    cmd = ["python", "-m", f"FuzeViz.{module}", *shlex.split(args)]
    print(f"[modal] $ {shlex.join(cmd)}", flush=True)
    rc = subprocess.run(cmd).returncode
    out_vol.commit()
    cache_vol.commit()
    return rc


@app.function(gpu=GPU, timeout=TIMEOUT_MIN * 60, cpu=4, memory=32 * 1024, volumes=VOLS)
def record(args: str) -> int:
    return _shell("record", args)


@app.function(timeout=TIMEOUT_MIN * 60, cpu=8, memory=32 * 1024, volumes=VOLS)
def viz(args: str) -> int:
    return _shell("viz", args)


def _tag_from(record_args):
    """Mirror record.default_tag so viz can follow a record in one call."""
    import argparse
    p = argparse.ArgumentParser(add_help=False)
    for k, v in [("--n", 256), ("--steps", 18), ("--seed", 0), ("--cfg", 1.0)]:
        p.add_argument(k, type=type(v), default=v)
    p.add_argument("--solver", default="heun")
    p.add_argument("--tag", default=None)
    p.add_argument("--conditional", action="store_true")
    a, _ = p.parse_known_args(shlex.split(record_args))
    if a.tag:
        return a.tag
    tag = f"{a.solver}{a.steps}_s{a.seed}_n{a.n}"
    return tag + (f"_cfg{a.cfg:g}" if (a.conditional or a.cfg != 1.0) else "")


@app.local_entrypoint()
def main(run: str, record_args: str = "", viz_args: str = "", tag: str = "", no_viz: bool = False, pull: bool = False):
    run = run.rstrip("/")
    if record_args or not tag:
        rc = record.remote(f"--run {shlex.quote(run)} {record_args}")
        if rc:
            raise SystemExit(f"[modal] record failed rc={rc}")
        tag = tag or _tag_from(record_args)
    if no_viz:
        return
    rc = viz.remote(f"--run {shlex.quote(run)} --tag {shlex.quote(tag)} {viz_args}")
    if rc:
        raise SystemExit(f"[modal] viz failed rc={rc}")
    remote = str(Path(run).relative_to("experiments") / "fuzeviz" / tag)
    print(f"[modal] plots on {OUT_VOLUME}:{remote}")
    if pull:
        dest = REPO_LOCAL / "experiments" / Path(remote).parent
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["modal", "volume", "get", "--force", OUT_VOLUME, remote, str(dest)], check=True)
        print(f"[modal] pulled -> {dest / tag}")
