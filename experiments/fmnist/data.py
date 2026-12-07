"""FashionMNIST class-subset loader (numpy only, no torchvision).

Downloads the four raw IDX .gz files once into a cache dir, filters them to the requested
classes, and remaps labels to 0..k-1 in the order the classes were given.

Template credit: the overall pipeline (FashionMNIST in [-1, 1], UNet with time + class embeddings,
train / generate scripts) follows https://github.com/Xilillusion/Diffusion-Model_Fashion-MNIST
(Yingwen Liu, 2025). That repository has no license file, so no code is copied from it; this
directory is a fresh implementation.

Cache dir: $FMNIST_ROOT if set, else <dirname($TORCH_HOME)>/datasets/fashion_mnist (scripts/env.sh puts
TORCH_HOME on netscratch, Modal puts it on the cache Volume), else <repo>/.cache/datasets/fashion_mnist.
"""

import gzip
import os
import urllib.request

import numpy as np
import torch

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]  # official label order 0..9
MIRRORS = ["http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
           "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]
FILES = {"train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
         "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")}
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def default_root():
    if os.environ.get("FMNIST_ROOT"):
        return os.environ["FMNIST_ROOT"]
    if os.environ.get("TORCH_HOME"):
        return os.path.join(os.path.dirname(os.environ["TORCH_HOME"].rstrip("/")), "datasets", "fashion_mnist")
    return os.path.join(_REPO, ".cache", "datasets", "fashion_mnist")


def parse_classes(spec):
    """'Sandal,sneaker, ankle boot' -> (names in canonical spelling, original FashionMNIST indices)."""
    lookup = {c.lower(): i for i, c in enumerate(CLASSES)}
    names = [s.strip() for s in spec.split(",") if s.strip()]
    idx = []
    for n in names:
        if n.lower() not in lookup:
            raise SystemExit(f"unknown FashionMNIST class {n!r}; choose from {CLASSES}")
        idx.append(lookup[n.lower()])
    if len(set(idx)) != len(idx):
        raise SystemExit(f"duplicate class in {names}")
    if len(idx) < 2:
        raise SystemExit(f"need k >= 2 classes, got {names}")
    return [CLASSES[i] for i in idx], idx


def _fetch(fname, root):
    path = os.path.join(root, fname)
    if os.path.exists(path):
        return path
    os.makedirs(root, exist_ok=True)
    for m in MIRRORS:
        try:
            print(f"[data] downloading {m}{fname}", flush=True)
            urllib.request.urlretrieve(m + fname, path + ".part")
            os.replace(path + ".part", path)
            return path
        except Exception as e:  # try the next mirror
            print(f"[data]   failed: {e}", flush=True)
    raise RuntimeError(f"could not download {fname}")


def _read_idx(path):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_subset(class_idx, split="train", root=None, pad=2):
    """Images as float32 [N, 1, 28 + 2 pad, 28 + 2 pad] in [-1, 1] (padding = background -1), labels in 0..k-1."""
    root = root or default_root()
    img_f, lab_f = FILES[split]
    x = _read_idx(_fetch(img_f, root))
    y = _read_idx(_fetch(lab_f, root)).astype(np.int64)
    remap = {c: j for j, c in enumerate(class_idx)}
    keep = np.isin(y, class_idx)
    x = torch.from_numpy(x[keep].copy()).float().div_(127.5).sub_(1.0).unsqueeze(1)
    y = torch.tensor([remap[c] for c in y[keep]], dtype=torch.long)
    if pad:
        x = torch.nn.functional.pad(x, (pad,) * 4, value=-1.0)
    return x, y


def unpad(x, pad=2):
    return x[..., pad:-pad, pad:-pad] if pad else x
