"""Modal app, part 3: do samples land on training points, with and without score smoothing?

    scripts/m run modal_memo.py --run fetch                  # Oxford-IIIT Pet -> 512 px crops (CPU)
    scripts/m run modal_memo.py --run embed                  # SSCD embeddings of all photos, splits, latents
    scripts/m run modal_memo.py --run train --n 16           # fine-tune SD on n cats + n dogs, with the landing check
    scripts/m run --detach modal_memo.py --run sample --n 16 # paired smoothing cells, 8 seeds x 32
    scripts/m run modal_memo.py --run score                  # SSCD + DINOv2 embeddings of every output
    scripts/m run modal_sets.py --run judge-memo             # realism / content judge

The training set is known here, unlike in the earlier experiments. Captions, guidance scale 1 and the sampler are the
same: modes "a photo of a cat" / "a photo of a dog", lambda = 1/2, Bayes-tracked weights.
"""
from __future__ import annotations

import io
import os
import time

import modal

from modal_sets import CACHE, MODAL_ENV, MODEL_ID, OUT, app, hf_cache, image, outputs

NAMES = ["cat", "dog"]
PETS = "https://thor.robots.ox.ac.uk/pets"
SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
STEPS, EVAL_EVERY, MAX_STEPS, BATCH, LR = 250, 1000, 6000, 16, 1e-5
GATE = 0.5             # min fraction of plain samples that must land before the memorizing model is used
LAND = 0.5             # SSCD cutoff for "on a training point": the 1% false-match level is 0.29 (n=16) and 0.50 (n=512)
SEED_SPLIT = 2243
image_memo = image.add_local_python_source("modal_sets")

with image.imports():
    import torch
    from kmode.sampler import ddim_sample, sd_alphas_cumprod, trailing_timesteps
    from kmode.sd_eps import make_mixture_eps_fn, make_per_sample_eps_fn
    from kmode.smoothing import run_cells, seed_stream


def _save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)
    outputs.commit()


@app.function(image=image_memo, volumes={OUT: outputs}, timeout=40 * 60, cpu=8)
def fetch() -> dict:
    """Download the pet photos; keep species, resize short side to 512 and center-crop."""
    import tarfile
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    os.makedirs("/tmp/pets", exist_ok=True)
    for f in ("images.tar.gz", "annotations.tar.gz"):
        urllib.request.urlretrieve(f"{PETS}/{f}", f"/tmp/pets/{f}")
        with tarfile.open(f"/tmp/pets/{f}") as t:
            t.extractall("/tmp/pets", filter="data")
    rows = [ln.split() for ln in open("/tmp/pets/annotations/list.txt") if not ln.startswith("#")]
    rows = sorted((r[0], int(r[2]) - 1) for r in rows)           # species: 1 cat, 2 dog -> 0, 1

    def crop(r):
        try:
            im = Image.open(f"/tmp/pets/images/{r[0]}.jpg").convert("RGB")
        except Exception:  # noqa: BLE001  (a few files in the set are unreadable)
            return None
        s = 512 / min(im.size)
        im = im.resize((max(512, round(im.width * s)), max(512, round(im.height * s))), Image.LANCZOS)
        x, y = (im.width - 512) // 2, (im.height - 512) // 2
        b = io.BytesIO()
        im.crop((x, y, x + 512, y + 512)).save(b, "JPEG", quality=95)
        return r[0], r[1], b.getvalue()
    with ThreadPoolExecutor(8) as ex:
        out = [r for r in ex.map(crop, rows) if r]
    _save({"name": [r[0] for r in out], "label": torch.tensor([r[1] for r in out]), "jpg": [r[2] for r in out]},
          f"{OUT}/memo/pets.pt")
    return {"photos": len(out), "cats": sum(r[1] == 0 for r in out), "dogs": sum(r[1] == 1 for r in out)}


@app.cls(image=image_memo, gpu="H100", volumes={CACHE: hf_cache, OUT: outputs}, timeout=60 * 60, max_containers=4,
         scaledown_window=30)
class Memo:
    @modal.enter()
    def load(self):
        self.err = None
        try:
            import urllib.request
            from diffusers import StableDiffusionPipeline
            from transformers import AutoModel
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16, safety_checker=None,
                                                           requires_safety_checker=False).to("cuda")
            self.unet, self.vae = pipe.unet.requires_grad_(False), pipe.vae.requires_grad_(False)
            self.abar = sd_alphas_cumprod(dtype=torch.float32).cuda()
            tok = pipe.tokenizer
            ids = tok([f"a photo of a {c}" for c in NAMES], padding="max_length", max_length=tok.model_max_length,
                      truncation=True, return_tensors="pt").input_ids.cuda()
            with torch.no_grad():
                self.emb = pipe.text_encoder(ids).last_hidden_state
            p = f"{CACHE}/sscd_disc_mixup.pt"
            if not os.path.exists(p):
                urllib.request.urlretrieve(SSCD_URL, p)
                hf_cache.commit()
            self.sscd = torch.jit.load(p, map_location="cuda").eval()
            self.dino = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.float16).cuda().eval()
        except Exception as e:  # noqa: BLE001
            import traceback
            self.err = f"{e}\n{traceback.format_exc()}"
            print("STARTUP FAILED:\n" + self.err, flush=True)

    def _ok(self):
        if self.err:
            raise RuntimeError(self.err)

    @torch.no_grad()
    def _feat(self, x):
        """x in [0, 1], [B, 3, 512, 512] -> unit SSCD [B, 512] and DINOv2 [B, 768] embeddings."""
        m = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
        s = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
        r = lambda k: (torch.nn.functional.interpolate(x, size=(k, k), mode="bicubic", antialias=True).clamp(0, 1) - m) / s  # noqa: E731
        a = self.sscd(r(288)).float()
        b = self.dino(pixel_values=r(224).half()).last_hidden_state[:, 0].float()
        return (a / a.norm(dim=1, keepdim=True)).cpu(), (b / b.norm(dim=1, keepdim=True)).cpu()

    @torch.no_grad()
    def _decode(self, z):
        x = torch.cat([self.vae.decode(z[i:i + 16].cuda().half() / self.vae.config.scaling_factor).sample for i in range(0, len(z), 16)])
        return (x.float().clamp(-1, 1) + 1) / 2

    @torch.no_grad()
    def _latent_feats(self, z0):
        fs = [self._feat(self._decode(z0[i:i + 64])) for i in range(0, len(z0), 64)]
        return torch.cat([f[0] for f in fs]), torch.cat([f[1] for f in fs])

    @staticmethod
    def _pixels(jpgs):
        import numpy as np
        from PIL import Image
        a = torch.stack([torch.from_numpy(np.array(Image.open(io.BytesIO(b)))) for b in jpgs])
        return a.permute(0, 3, 1, 2).cuda().float() / 255

    @modal.method()
    def embed(self, sizes: list[int]) -> dict:
        """Embeddings of all photos; nested random training sets, equal unseen sets, VAE latents of training photos.
        Landing threshold per size: 99th percentile of unseen photos' best SSCD similarity to the training set."""
        self._ok()
        outputs.reload()
        d = torch.load(f"{OUT}/memo/pets.pt", weights_only=False)
        S, D = [], []
        for i in range(0, len(d["jpg"]), 64):
            a, b = self._feat(self._pixels(d["jpg"][i:i + 64]))
            S.append(a)
            D.append(b)
        S, D, y = torch.cat(S), torch.cat(D), d["label"]
        g = torch.Generator().manual_seed(SEED_SPLIT)
        perm = [torch.nonzero(y == c).flatten()[torch.randperm(int((y == c).sum()), generator=g)] for c in (0, 1)]
        big = max(sizes)
        splits, rep = {}, {}
        for n in sizes:
            tr = torch.cat([p[:n] for p in perm])
            un = torch.cat([p[big:big + n] for p in perm])                         # never used for any training
            pool = torch.cat([p[big:] for p in perm])
            sim = (S[pool] @ S[tr].T).max(1).values
            splits[n] = {"train": tr, "unseen": un, "pool": pool, "thr": sim.quantile(0.99).item()}
            rep[n] = {"thr": round(sim.quantile(0.99).item(), 3), "median": round(sim.median().item(), 3), "max": round(sim.max().item(), 3)}
            with torch.no_grad():
                z = []
                for i in range(0, len(tr), 16):
                    x = self._pixels([d["jpg"][k] for k in tr[i:i + 16]])
                    z.append((self.vae.encode((x * 2 - 1).half()).latent_dist.mean * self.vae.config.scaling_factor).cpu())
            splits[n]["z"] = torch.cat(z)
            _save({"name": f"train{n}", "z0": splits[n]["z"], "idx": tr}, f"{OUT}/memo/train{n}_photos.pt")
            rt, _ = self._latent_feats(splits[n]["z"][:64])
            rep[n]["vae_roundtrip_sim_min"] = round((rt * S[tr[:64]]).sum(1).min().item(), 3)
        _save({"sscd": S, "dino": D, "label": y, "name": d["name"], "splits": splits}, f"{OUT}/memo/emb.pt")
        return rep

    @modal.method()
    def train(self, n: int, max_steps: int = MAX_STEPS) -> dict:
        """Full UNet fine-tune (no augmentation). Stops at the first check where >= GATE of 64 plain samples land."""
        self._ok()
        import copy
        import json
        outputs.reload()
        E = torch.load(f"{OUT}/memo/emb.pt", weights_only=False)
        sp = E["splits"][n]
        z, y, T = sp["z"].float().cuda(), E["label"][sp["train"]].cuda(), E["sscd"][sp["train"]]
        unet = copy.deepcopy(self.unet).float().requires_grad_(True).to(memory_format=torch.channels_last).train()
        opt = torch.optim.AdamW(unet.parameters(), lr=LR, weight_decay=1e-2, fused=True)
        g = torch.Generator(device="cuda").manual_seed(7)
        log, t0, run_loss = [], time.time(), 0.0

        def check(step):
            f = make_per_sample_eps_fn(unet, self.emb.repeat_interleave(32, 0), unet_dtype=torch.float32)
            gz = torch.Generator(device="cuda").manual_seed(999_000)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                z0 = ddim_sample(lambda a, t: f(a, t)[:, 0], self.abar, trailing_timesteps(50), torch.randn((64, 4, 64, 64), generator=gz, device="cuda"))
            s, _ = self._latent_feats(z0)
            m, i = (s @ T.T).max(1)
            r = {"step": step, "loss": round(run_loss / EVAL_EVERY, 4), "land": (m >= LAND).float().mean().item(),
                 "land_1pct_cutoff": (m >= sp["thr"]).float().mean().item(), "median_sim": round(m.median().item(), 3),
                 "distinct": len(i.unique()), "sec": round(time.time() - t0)}
            print(n, r, flush=True)
            return r
        for step in range(1, max_steps + 1):
            b = torch.randint(0, len(z), (BATCH,), generator=g, device="cuda")
            t = torch.randint(0, 1000, (BATCH,), generator=g, device="cuda")
            e = torch.randn((BATCH, 4, 64, 64), generator=g, device="cuda")
            a = self.abar[t][:, None, None, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = unet(a.sqrt() * z[b] + (1 - a).sqrt() * e, t, encoder_hidden_states=self.emb[y[b]].float()).sample
            loss = torch.nn.functional.mse_loss(p.float(), e)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            run_loss += loss.detach().item() if step % 10 == 0 else 0.0
            if step % EVAL_EVERY == 0:
                run_loss *= 10
                log.append(check(step))
                run_loss = 0.0
                if max_steps == MAX_STEPS and log[-1]["land"] >= GATE:
                    break
        _save({"state_dict": {k: v.detach().half().cpu() for k, v in unet.state_dict().items()}, "n": n, "steps": step, "log": log},
              f"{OUT}/memo/unet{n}.pt")
        json.dump(log, open(f"{OUT}/memo/train_log{n}.json", "w"))
        outputs.commit()
        return {"n": n, "steps": step, "log": log}

    @modal.method()
    def sample(self, job: dict) -> dict:
        self._ok()
        outputs.reload()
        n, seed, B = job["n"], job["seed"], 32
        if getattr(self, "loaded", None) != n:
            self.unet.load_state_dict(torch.load(f"{OUT}/memo/unet{n}.pt", weights_only=False)["state_dict"])
            self.unet.to(memory_format=torch.channels_last).eval()
            self.fast = getattr(self, "fast", None) or torch.compile(self.unet)
            self.loaded = n
        f = make_mixture_eps_fn(self.fast, self.emb)
        with torch.no_grad():
            for _ in range(3):
                f(torch.zeros((B, 4, 64, 64), device="cuda"), 999)
        torch.cuda.synchronize()
        t0, ts = time.time(), trailing_timesteps(STEPS)
        lam = torch.full((2,), 0.5, device="cuda").log()
        zT, noises = seed_stream(seed, (B, 4, 64, 64), len(ts), device="cuda")
        _, other = seed_stream(seed + 50_000, (B, 4, 64, 64), len(ts), device="cuda")
        tr, cells = run_cells(f, self.abar, ts, zT, noises, lam, ["8", "inf"], {"inf": [600]}, {}, device="cuda",
                              control=seed == 0, fresh=(600, other))
        pack = lambda r: {"z0": r.z0.half().cpu(), "used_w": r.traces.half(), "post": r.post_log_traces.half()}  # noqa: E731
        rep = {"n": n, "seed": seed, "sample_s": round(time.time() - t0), "finite": bool(torch.isfinite(tr.z0).all())}
        if seed == 0:
            rep["control_maxdiff"] = (cells["999|1|0"].z0 - tr.z0).abs().max().item()
        _save({"job": job, "names": NAMES, "timesteps": ts, "report": rep, "trunk": pack(tr),
               "cells": {k: pack(r) for k, r in cells.items()}}, f"{OUT}/memo/n{n}/seed_{seed:04d}.pt")
        return rep

    @modal.method()
    def score(self, src: str, dst: str) -> dict:
        """SSCD and DINOv2 embeddings of every output image in one sample file."""
        self._ok()
        outputs.reload()
        d = torch.load(f"{OUT}/{src}", map_location="cpu", weights_only=False)
        parts = {"trunk": d["trunk"]["z0"], **{k: c["z0"] for k, c in d["cells"].items()}}
        s, v = self._latent_feats(torch.cat(list(parts.values())))
        out, i = {}, 0
        for k, z in parts.items():
            out[k] = {"sscd": s[i:i + len(z)], "dino": v[i:i + len(z)]}
            i += len(z)
        _save(out, f"{OUT}/{dst}")
        return {"dst": dst, "n": i}


@app.local_entrypoint()
def memo(run: str, n: int = 16, steps: int = MAX_STEPS, spawn: bool = False):
    if os.environ.get("MODAL_ENVIRONMENT") != MODAL_ENV:
        raise SystemExit(f"refusing to run: set MODAL_ENVIRONMENT={MODAL_ENV} (use scripts/m)")
    from modal_sets import _existing
    if run == "fetch":
        print(fetch.remote())
    elif run == "embed":
        print(Memo().embed.remote([16, 512]))
    elif run == "train":
        print(Memo().train.remote(n, steps))
    elif run == "sample":
        done = _existing("memo")
        jobs = [dict(n=n, seed=s) for s in range(8) if f"memo/n{n}/seed_{s:04d}.pt" not in done]
        print(f"sample n={n}: {len(jobs)} jobs", flush=True)
        if spawn:
            Memo().sample.spawn_map(jobs)
            return
        for r in Memo().sample.map(jobs, order_outputs=False) if jobs else []:
            print(r, flush=True)
    elif run == "score":
        done = _existing("memo")
        todo = [(p, p.replace("memo/", "memo/feat/")) for p in sorted(done) if "/seed_" in p and "/feat/" not in p]
        todo += [(f"sets/cat-dog/seed_{s:04d}.pt", f"memo/feat/n0/seed_{s:04d}.pt") for s in range(8)]   # original SD
        todo = [x for x in todo if x[1] not in done]
        print(f"score: {len(todo)} jobs", flush=True)
        for r in Memo().score.starmap(todo, order_outputs=False) if todo else []:
            print(r, flush=True)
