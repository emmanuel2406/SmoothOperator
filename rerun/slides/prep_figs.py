"""Trimmed copies of the deck's figures: crop the white margin, keep 8 px. Writes assets/trim/<name>.png."""
import os, sys
import numpy as np
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "assets", "trim"), exist_ok=True)
for f in sys.argv[1:]:
    im = Image.open(f).convert("RGB")
    a = np.asarray(im).astype(int)
    bg = a[2, 2]
    ys, xs = np.nonzero(np.abs(a - bg).sum(2) > 24)
    pad = 8
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, im.width), min(ys.max() + pad + 1, im.height))
    out = os.path.join(HERE, "assets", "trim", os.path.basename(f))
    im.crop(box).save(out)
    print(os.path.basename(f), im.size, "->", im.crop(box).size)
