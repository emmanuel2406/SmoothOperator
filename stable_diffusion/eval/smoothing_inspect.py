"""Look at what the smoothing metrics count (local CPU VAE decode, $0).

For chosen (t_on, level) cells, decodes samples flagged creative / off-mode next to their paired
unsmoothed trunk sample (same z_T and noise), so each pair shows exactly what smoothing changed.
Needs `eval/smoothing_analyze.py` to have written results/smoothing/per_sample_flags.pt.

    PYTHONPATH=. python eval/smoothing_inspect.py
"""
from __future__ import annotations

import glob
import os

import torch
from PIL import Image, ImageDraw

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
BASE = "results/smoothing/sd/smooth_caption"
OUT = "results/smoothing/inspect"
CELLS = ["999|inf", "800|inf", "600|inf", "900|32", "700|32", "900|8", "999|snr14", "999|2"]
W = 192


def load_z(cell: str | None, seeds):
    if cell is None:
        return torch.cat([torch.load(f"{BASE}/trunk/seed_{s:04d}.pt", map_location="cpu", weights_only=False)["z0"]
                          for s in seeds])
    t_on, lv = cell.split("|")
    out = []
    for s in seeds:
        for f in glob.glob(f"{BASE}/branch/seed_{s:04d}_tau_{lv}_g*.pt"):
            d = torch.load(f, map_location="cpu", weights_only=False)
            if int(t_on) in d["conds"] or t_on in d["conds"]:
                out.append(d["conds"].get(int(t_on), d["conds"].get(t_on))["z0"])
                break
    return torch.cat(out)


def main(n_show: int = 8):
    from diffusers import AutoencoderKL
    torch.set_num_threads(os.cpu_count() or 4)
    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae").eval()

    @torch.no_grad()
    def decode(z):
        x = vae.decode(z[None].float() / vae.config.scaling_factor).sample[0]
        a = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        return Image.fromarray(a).resize((W, W))

    flags = torch.load("results/smoothing/per_sample_flags.pt", weights_only=False)
    seeds = flags["seeds"]
    zb = load_z(None, seeds)
    os.makedirs(OUT, exist_ok=True)
    for cell in CELLS:
        f = flags[cell]
        z = load_z(cell, seeds)
        rows = []
        for kind in ("creative", "off"):
            # newly flagged by smoothing (not already so in the unsmoothed pair), deterministic order
            idx = torch.where(f[kind] & ~flags["baseline"][kind if kind != "off" else "off"])[0][:n_show].tolist()
            rows.append((kind, idx))
        H = sum(2 for _, idx in rows if idx) or 1
        sheet = Image.new("RGB", (n_show * W, H * (W + 16)), "white")
        dr = ImageDraw.Draw(sheet)
        r = 0
        for kind, idx in rows:
            if not idx:
                continue
            for j, i in enumerate(idx):
                sheet.paste(decode(zb[i]), (j * W, r * (W + 16) + 16))
                sheet.paste(decode(z[i]), (j * W, (r + 1) * (W + 16) + 16))
                dr.text((j * W + 3, (r + 1) * (W + 16) + 2),
                        f"#{i} ax={f['axis'][i]:.2f} c={f['p_cat'][i]:.2f} d={f['p_dog'][i]:.2f}", fill="black")
            dr.text((3, r * (W + 16) + 2), f"unsmoothed pair  (row below: {cell}, newly {kind})", fill="black")
            r += 2
        path = f"{OUT}/cell_{cell.replace('|', '_tau')}.jpg"
        sheet.save(path, quality=88)
        print(path, {k: len(i) for k, i in rows}, flush=True)


if __name__ == "__main__":
    main()
