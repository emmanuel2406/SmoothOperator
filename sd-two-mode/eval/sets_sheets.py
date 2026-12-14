"""Contact sheets: rows = samples, columns = unsmoothed and smoothing cells (same z_T and noise)."""
from __future__ import annotations

import io

import torch
from PIL import Image, ImageDraw, ImageFont

from eval.sets_metrics import ROOT

FONT = ImageFont.load_default(13)


def label(c: str) -> str:
    if c == "trunk":
        return "no smoothing"
    t, tau, off = c.split("|")
    return f"tau={tau}, t<={t}" + (f", off at {off}" if off != "0" else "")


def sheet(name: str, cells: list[str], idx: list[int], path: str, w: int = 190, caption=None, transpose=False):
    data = {}
    for s in sorted({i // 32 for i in idx}):
        data[s] = torch.load(f"{ROOT}/judge/{name}/seed_{s:04d}.pt", map_location="cpu", weights_only=False)["cells"]
    pic = lambda i, c: Image.open(io.BytesIO(data[i // 32][c]["jpg"][i % 32])).resize((w, w), Image.LANCZOS)  # noqa: E731
    R, C = (cells, idx) if transpose else (idx, cells)
    left = 150 if transpose else 0
    im = Image.new("RGB", (left + len(C) * (w + 3), 20 + len(R) * (w + 3)), "white")
    d = ImageDraw.Draw(im)
    for x, c in enumerate(C):
        d.text((left + x * (w + 3) + 2, 2), f"sample {c}" if transpose else label(c), fill="black", font=FONT)
    for y, r in enumerate(R):
        if transpose:
            d.multiline_text((4, 20 + y * (w + 3) + w // 2 - 10), label(r).replace(", ", "\n"), fill="black", font=FONT)
        for x, c in enumerate(C):
            i, cell = (c, r) if transpose else (r, c)
            im.paste(pic(i, cell), (left + x * (w + 3), 20 + y * (w + 3)))
    im.save(path, quality=90)
