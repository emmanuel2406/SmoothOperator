"""SmoothOperator adapter: load a trained k-class EDM run (experiments/fmnist or experiments/imagenet) and its exact
training set. This is the only FuzeViz module that knows about SmoothOperator; the rest works on plain tensors.

A run is a directory experiments/sd_out/<fmnist|imagenet>/<run>/ with config.json and ema.pt (local, or only on the
Modal Volume: files are then read into memory through storage.read_bytes, never written to disk).

To support another codebase, write the same three functions for it:
    load_model(run_dir, device) -> (denoise_fn(x, t, label=None, cfg=1.0), cfg dict, image shape (C, H, W))
    load_training_set(cfg)      -> (x [N, C, H, W] float in the model's space, y [N] long in 0..k-1)
    cfg["classes"], cfg["k"], cfg["cond"]  (class names, number of classes, "label" if class-conditional)
and pass them to record.record() / viz.visualize() (see README "Using FuzeViz from another repo").

The SmoothOperator repo root defaults to the parent of this package; override it with FUZEVIZ_SMOOTHOP_ROOT.
"""

import os
import sys

from . import storage

_ROOT = os.path.abspath(os.environ.get("FUZEVIZ_SMOOTHOP_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FMNIST = os.path.join(_ROOT, "experiments", "fmnist")
_IMAGENET = os.path.join(_ROOT, "experiments", "imagenet")

_store = None


def _fmnist():
    """experiments/fmnist on sys.path, with its store reading Volume files through FuzeViz's temp-file reader."""
    global _store
    if _store is None:
        if not os.path.isdir(_FMNIST):
            raise SystemExit(f"{_FMNIST} not found: set FUZEVIZ_SMOOTHOP_ROOT to the SmoothOperator checkout")
        if _FMNIST not in sys.path:
            sys.path.append(_FMNIST)
        import store
        store.read_bytes = lambda run_dir, name: storage.read_bytes(os.path.join(run_dir, name))
        _store = store
    return _store


def _imagenet():
    store = _fmnist()
    if not os.path.isdir(_IMAGENET):
        raise SystemExit(f"{_IMAGENET} is not in this checkout; ImageNet runs need experiments/imagenet/ "
                         f"(imnet_common.py, imnet_data.py) next to experiments/fmnist/.")
    if _IMAGENET not in sys.path:
        sys.path.insert(0, _IMAGENET)
    import imnet_common
    import imnet_data
    store.read_bytes = lambda run_dir, name: storage.read_bytes(os.path.join(run_dir, name))  # imnet_common re-patches
    return imnet_common, imnet_data


def family_of(cfg):
    return "imagenet" if ("wnids" in cfg or "arch" in cfg) else "fmnist"


def read_config(run_dir):
    import json
    return json.loads(storage.read_bytes(os.path.join(run_dir, "config.json")))


def load_model(run_dir, device="cpu", ckpt="ema.pt"):
    """(denoise_fn(x, t, label=None, cfg=1.0), cfg, image shape). Weights are streamed from the Volume if not local."""
    cfg = read_config(run_dir)
    if family_of(cfg) == "imagenet":
        common, _ = _imagenet()
        model, cfg = common.load_run(run_dir, device, ckpt)
    else:
        _fmnist()
        from sample import load_run  # experiments/fmnist/sample.py
        model, cfg = load_run(run_dir, device, ckpt)
    cfg = dict(cfg, family=family_of(cfg))
    return model.denoiser, cfg, tuple(cfg["image"])


def load_training_set(cfg):
    """The run's training images [N, C, H, W] in [-1, 1] and labels 0..k-1, rebuilt exactly as train.py built them
    (same n_per_class subset and seed)."""
    a = cfg.get("args", {})
    if family_of(cfg) == "imagenet":
        _, data = _imagenet()
        return data.load_subset(cfg["wnids"], cfg["res"], "train", a.get("n_per_class"), a.get("seed", 0))
    _fmnist()
    from esf import load_reference  # experiments/fmnist/esf.py: the subset train.py used
    return load_reference(cfg["class_idx"], a.get("n_per_class"), a.get("seed", 0))


def traj_path(run_dir, tag):
    return os.path.join(run_dir, "fuzeviz", f"traj_{tag}.pt")
