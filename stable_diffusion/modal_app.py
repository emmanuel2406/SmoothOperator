"""Modal app: the Stable Diffusion runs of the empirical test (H100).

    modal run modal_app.py --run smoke     # R0: 8 samples, N=50, timing + sanity
    modal run modal_app.py --run r1        # component latents, CFG=1, DDIM-50, 2 x 2000
    modal run modal_app.py --run r2        # mixture + Bayes (lambda init), N=1000, 1000 samples
    modal run modal_app.py --run r3        # label-first, N=1000, 1000 samples
    modal run modal_app.py --run r4        # mixture + Bayes, N=250, 500 samples (same seeds as r2)
    modal run modal_app.py --run r5        # fp16 vs fp32 UNet, N=1000, 16 samples
    modal run modal_app.py --run clf       # train noisy classifier on r1 (+ r3) latents
    modal run modal_app.py --run r6        # mixture + Bayes, classifier init, 512 samples (seeds paired with r2)

Results go to the `kmode-outputs` Volume, one .pt per job; fetch with
    scripts/m volume get kmode-outputs <run> results/sd/
Each job also computes CLIP ViT-B/32 image embeddings and zero-shot logits on the GPU,
so only small tensors (not images) need to be downloaded. A few JPEGs per job are kept
for visual inspection.
"""
from __future__ import annotations

import os
import time

import modal

MODAL_ENV = "Diffusion-Creativity"     # all apps/volumes of this project live here
app = modal.App("kmode-two-mode", tags={"project": "kmode-two-mode"})
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLIP_ID = "openai/clip-vit-base-patch32"
CACHE, OUT = "/cache", "/outputs"

CAPTIONS = ["a photo of a cat", "a photo of a dog"]
PI = [0.5, 0.5]
ZS_PROMPTS = CAPTIONS + ["a photo of a person", "a photo of an object", "a photo of a landscape",
                         "a photo of text", "an abstract pattern", "a photo of food", "a photo of a room"]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.15.0", "torchvision", "diffusers==0.43.0", "transformers==5.26.0", "accelerate", "pillow", "numpy")
    .env({"HF_HUB_CACHE": CACHE})
    .add_local_python_source("kmode")
)
hf_cache = modal.Volume.from_name("kmode-hf-cache", environment_name=MODAL_ENV, create_if_missing=True)
outputs = modal.Volume.from_name("kmode-outputs", environment_name=MODAL_ENV, create_if_missing=True)

with image.imports():
    import torch
    from kmode.sampler import ddim_sample, mixture_sample, sd_alphas_cumprod, single_sample, trailing_timesteps
    from kmode.sd_eps import make_mixture_eps_fn, make_per_sample_eps_fn, make_unet_classifier_eval
    from kmode.content_modes import make_content_eps_fn
    from kmode.labels import ALL_PROMPTS, labels_from_logits
    from kmode.sampler import tempered
    from kmode.smoothing import run_branch, run_trunk, seed_stream, t_on_indices, tau_from_spec


@app.cls(image=image, gpu="H100", volumes={CACHE: hf_cache, OUT: outputs}, timeout=30 * 60,
         max_containers=8, scaledown_window=60)
class SD:
    @modal.enter()
    def load(self):
        # A failure here would make Modal restart the container in a loop (each restart
        # reloads SD on an H100). Record the error instead; run_job then fails fast.
        self.load_error = None
        try:
            self._load()
        except Exception as e:  # noqa: BLE001
            import traceback
            self.load_error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            print("STARTUP FAILED:\n" + self.load_error, flush=True)

    def _clip_text(self, prompts):
        t = self.clip_proc.tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        pooled = self.clip.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output
        f = self.clip.text_projection(pooled).float()
        return f / f.norm(dim=-1, keepdim=True)

    def _clip_image(self, pixel_values):
        pooled = self.clip.vision_model(pixel_values=pixel_values).pooler_output
        f = self.clip.visual_projection(pooled).float()
        return f / f.norm(dim=-1, keepdim=True)

    def _load(self):
        from diffusers import StableDiffusionPipeline
        from transformers import CLIPModel, CLIPProcessor

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16,
                                                       safety_checker=None, requires_safety_checker=False)
        pipe = pipe.to("cuda")
        self.unet, self.vae = pipe.unet, pipe.vae
        self.unet32 = None
        self.abar = sd_alphas_cumprod(dtype=torch.float32).cuda()
        sd_abar = pipe.scheduler.alphas_cumprod.float().cuda()
        assert torch.allclose(self.abar, sd_abar, atol=1e-6), "schedule mismatch"
        assert pipe.scheduler.config.prediction_type == "epsilon"
        tok = pipe.tokenizer
        ids = tok(CAPTIONS, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            self.comp_emb = pipe.text_encoder(ids).last_hidden_state         # [J, 77, 768]
            nid = tok([""], padding="max_length", max_length=tok.model_max_length, return_tensors="pt").input_ids.cuda()
            self.null_emb = pipe.text_encoder(nid).last_hidden_state         # [1, 77, 768]
        self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)
        self._mid = {}
        self.unet.mid_block.register_forward_hook(lambda m, i, o: self._mid.__setitem__("out", o))
        self.clip = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).cuda().eval()
        self.clip_proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.clip.requires_grad_(False)
        with torch.no_grad():
            self.zs_text = self._clip_text(ZS_PROMPTS)
            self.all_text = self._clip_text(ALL_PROMPTS)
        self._content = None
        hf_cache.commit()
        import diffusers, transformers
        self.versions = {"torch": torch.__version__, "diffusers": diffusers.__version__,
                         "transformers": transformers.__version__}

    # ------------------------------------------------------------------ helpers
    def _decode_and_score(self, z0: "torch.Tensor", run: str, job: int, n_keep: int = 8):
        imgs = []
        with torch.no_grad():
            for i in range(0, z0.shape[0], 16):
                x = self.vae.decode((z0[i:i + 16] / self.vae.config.scaling_factor).half()).sample
                imgs.append(((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8))
        imgs = torch.cat(imgs)                                               # [B, 3, 512, 512]
        from PIL import Image
        import os
        os.makedirs(f"{OUT}/{run}/img", exist_ok=True)
        pil = [Image.fromarray(im.permute(1, 2, 0).cpu().numpy()) for im in imgs]
        for k in range(min(n_keep, len(pil))):
            pil[k].save(f"{OUT}/{run}/img/job{job:04d}_{k:02d}.jpg", quality=90)
        with torch.no_grad():
            px = self.clip_proc(images=pil, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            fe = self._clip_image(px)
            zs = 100.0 * fe @ self.zs_text.T
        return fe.half().cpu(), zs.cpu()

    def _unet(self, fp32: bool):
        if not fp32:
            return self.unet, torch.float16
        if self.unet32 is None:
            import copy
            self.unet32 = copy.deepcopy(self.unet).float()
        return self.unet32, torch.float32

    @torch.no_grad()
    def _features(self, z: "torch.Tensor", t: "torch.Tensor", chunk: int = 128) -> "torch.Tensor":
        """Pooled UNet mid-block activations at (z_t, t) with the empty prompt: [B, 1280]."""
        if not torch.is_tensor(t) or t.dim() == 0:
            t = torch.full((z.shape[0],), int(t), device=z.device, dtype=torch.long)
        out = []
        for i in range(0, z.shape[0], chunk):
            zz = z[i:i + chunk].half()
            self.unet(zz, t[i:i + chunk], encoder_hidden_states=self.null_emb.expand(zz.shape[0], -1, -1))
            out.append(self._mid["out"].float().mean(dim=(2, 3)))
        return torch.cat(out)

    def _classifier(self):
        """Callable log q_phi(j | z_t, t) = head(SD features)."""
        from kmode.classifier import FeatureHead
        outputs.reload()
        ck = torch.load(f"{OUT}/clf/head.pt", map_location="cuda")
        head = FeatureHead(num_classes=len(CAPTIONS)).cuda()
        head.load_state_dict(ck["state_dict"])
        head.eval()
        return lambda z, t: head.log_posterior(self._features(z, t), t)

    # ------------------------------------------------------------------ smoothing helpers
    def _decode(self, z0: "torch.Tensor") -> "torch.Tensor":
        imgs = []
        with torch.no_grad():
            for i in range(0, z0.shape[0], 16):
                x = self.vae.decode((z0[i:i + 16] / self.vae.config.scaling_factor).half()).sample
                imgs.append(((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8))
        return torch.cat(imgs)

    def _clip_all(self, imgs: "torch.Tensor", save_prefix: str | None = None, n_keep: int = 0):
        """CLIP image embeddings + logits against ALL_PROMPTS (labels, quality). Saves JPEGs."""
        from PIL import Image
        pil = [Image.fromarray(im.permute(1, 2, 0).cpu().numpy()) for im in imgs]
        if save_prefix and n_keep:
            os.makedirs(os.path.dirname(save_prefix), exist_ok=True)
            for k in range(min(n_keep, len(pil))):
                pil[k].save(f"{save_prefix}_{k:02d}.jpg", quality=90)
        fe = []
        with torch.no_grad():
            for i in range(0, len(pil), 64):
                px = self.clip_proc(images=pil[i:i + 64], return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
                fe.append(self._clip_image(px))
        fe = torch.cat(fe)
        return fe.half().cpu(), (100.0 * fe @ self.all_text.T).cpu()

    @torch.no_grad()
    def _realism(self, z0: "torch.Tensor", seed: int) -> "torch.Tensor":
        """Null-prompt denoising loss of x0 (ELBO-type plausibility under SD's unconditional model).
        Fixed per-seed noise, so it is paired across smoothing conditions. [B] (lower = more plausible)."""
        g = torch.Generator(device="cuda").manual_seed(7919 * seed + 13)
        B = z0.shape[0]
        emb = self.null_emb.expand(B, -1, -1)
        tot = torch.zeros(B, device="cuda")
        n = 0
        for t in (50, 150, 300, 500):
            a = self.abar[t]
            for _ in range(2):
                e = torch.randn(z0.shape, generator=g, device="cuda")
                zt = a.sqrt() * z0.float() + (1 - a).sqrt() * e
                tt = torch.full((B,), t, device="cuda", dtype=torch.long)
                pred = self.unet(zt.half(), tt, encoder_hidden_states=emb).sample.float()
                tot += ((pred - e) ** 2).mean(dim=(1, 2, 3))
                n += 1
        return (tot / n).cpu()

    def _load_head3(self):
        from kmode.classifier import FeatureHead
        outputs.reload()
        ck = torch.load(f"{OUT}/clf3/head.pt", map_location="cuda", weights_only=False)
        head = FeatureHead(feat_dim=ck.get("feat_dim", 1280), num_classes=3).cuda()
        head.load_state_dict(ck["state_dict"])
        head.eval().requires_grad_(False)
        return head, ck

    def _content_model(self):
        """Prompt-free two-mode model: (eps_fn, log_weight_fn, head, log_pi)."""
        if self._content is None:
            head, ck = self._load_head3()
            log_pi = torch.tensor(ck["pi_true"], dtype=torch.float32, device="cuda").log()
            lam = torch.tensor(PI, dtype=torch.float32, device="cuda").log()
            ev = make_unet_classifier_eval(self.unet, self.null_emb, lambda: self._mid["out"], head, classes=(0, 1))
            eps_fn, lwf, _ = make_content_eps_fn(ev, self.abar, log_pi, lam, (0, 1))
            self._content = (eps_fn, lwf, head, log_pi)
        return self._content

    def _smooth_model(self, mode: str, batch: int):
        lam = torch.tensor(PI, dtype=torch.float32, device="cuda").log()
        if mode == "content":
            eps_fn, lwf, _, _ = self._content_model()
            out = (eps_fn, lwf, "fn", lam)
        elif mode == "caption":
            out = (make_mixture_eps_fn(self.unet, self.comp_emb), None, "bayes", lam)
        else:
            raise ValueError(mode)
        # warm-up at this batch shape: the first UNet call in a cold container can pick different
        # kernels, which broke bitwise trunk/branch pairing in the smoke test
        for _ in range(2):
            out[0](torch.zeros((batch, 4, 64, 64), device="cuda"), 999)
        torch.cuda.synchronize()
        return out

    def _score_smooth(self, z0, seed: int, save_prefix: str, n_keep: int, mode: str) -> dict:
        imgs = self._decode(z0)
        clip_emb, logits = self._clip_all(imgs, save_prefix, n_keep)
        out = {"z0": z0.half().cpu(), "clip_emb": clip_emb, "clip_logits": logits,
               "realism": self._realism(z0, seed)}
        if mode == "content":
            _, _, head, _ = self._content_model()
            with torch.no_grad():
                tt = torch.zeros(z0.shape[0], device="cuda", dtype=torch.long)
                out["q_t0"] = head.log_posterior(self._features(z0.float(), tt), tt).exp().cpu()
        return out

    # ------------------------------------------------------------------ smoothing jobs
    @modal.method()
    def uncond_job(self, job: dict) -> dict:
        """C1: unconditional (null-prompt) samples, DDIM, labelled by CLIP content."""
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        B, seed, k = job["batch"], job["seed"], job["job"]
        gen = torch.Generator(device="cuda").manual_seed(seed)
        zT = torch.randn((B, 4, 64, 64), generator=gen, device="cuda")
        ts = trailing_timesteps(job["steps"])
        eps1 = make_per_sample_eps_fn(self.unet, self.null_emb.expand(B, -1, -1))
        t0 = time.time()
        with torch.no_grad():
            z0 = ddim_sample(lambda z, t: eps1(z, t)[:, 0], self.abar, ts, zT)
        imgs = self._decode(z0)
        clip_emb, logits = self._clip_all(imgs, f"{OUT}/uncond/img/job{k:04d}", 4)
        y = labels_from_logits(logits)
        os.makedirs(f"{OUT}/uncond", exist_ok=True)
        torch.save({"job": job, "z0": z0.half().cpu(), "clip_emb": clip_emb, "clip_logits": logits,
                    "labels": y, "prompts": ALL_PROMPTS, "timesteps": ts}, f"{OUT}/uncond/job_{k:04d}.pt")
        outputs.commit()
        return {"job": k, "seconds": round(time.time() - t0, 1), "counts": torch.bincount(y, minlength=3).tolist()}

    @modal.method()
    def clf3_features(self, shard: int, n_shards: int, draws: int = 24, other_ratio: int = 3) -> dict:
        """C2: SD mid-block features of forward-noised C1 latents (all cats, dogs, other_ratio x others)."""
        import glob
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        outputs.reload()
        Z, Y = [], []
        for f in sorted(glob.glob(f"{OUT}/uncond/job_*.pt")):
            d = torch.load(f, map_location="cpu", weights_only=False)
            Z.append(d["z0"])
            Y.append(d["labels"])
        Z, Y = torch.cat(Z), torch.cat(Y)
        counts = torch.bincount(Y, minlength=3)
        g0 = torch.Generator().manual_seed(4242)
        pos = torch.nonzero(Y < 2).flatten()
        oth = torch.nonzero(Y == 2).flatten()
        n_oth = min(len(oth), other_ratio * len(pos))
        oth = oth[torch.randperm(len(oth), generator=g0)[:n_oth]]
        sel = torch.cat([pos, oth]).sort().values
        idx = sel[shard::n_shards]
        g = torch.Generator(device="cuda").manual_seed(5150 + shard)
        lid = idx.repeat_interleave(draws)
        t = torch.randint(0, 1000, (len(lid),), generator=g, device="cuda")
        z0 = Z[lid].float().cuda()
        a = self.abar[t][:, None, None, None]
        zt = a.sqrt() * z0 + (1 - a).sqrt() * torch.randn(z0.shape, generator=g, device="cuda")
        t0 = time.time()
        feats = self._features(zt, t)
        os.makedirs(f"{OUT}/clf3_feats", exist_ok=True)
        torch.save({"F": feats.half().cpu(), "T": t.cpu(), "Y": Y[lid], "latent_id": lid,
                    "counts_all": counts, "counts_selected": torch.bincount(Y[sel], minlength=3)},
                   f"{OUT}/clf3_feats/shard_{shard}.pt")
        outputs.commit()
        return {"shard": shard, "n": len(lid), "seconds": round(time.time() - t0, 1), "counts_all": counts.tolist()}

    @modal.method()
    def smooth_trunk(self, job: dict) -> dict:
        """Unsmoothed two-mode run (N steps), saving state at each t_on; scored as the baseline."""
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        mode, seed, B, steps, root = job["mode"], job["seed"], job["batch"], job["steps"], job["root"]
        eps_fn, lwf, weights, lam = self._smooth_model(mode, B)
        ts = trailing_timesteps(steps)
        idx = t_on_indices(ts, job["t_on"])
        zT, noises = seed_stream(seed, (B, 4, 64, 64), len(ts), device="cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        tr = run_trunk(eps_fn, self.abar, ts, zT, noises, lam, idx, weights=weights, log_weight_fn=lwf)
        torch.cuda.synchronize()
        dt = time.time() - t0
        res = {"job": job, "timesteps": ts, "t_on_idx": idx, "checkpoints": tr.checkpoints,
               "checkpoint_log_g": tr.checkpoint_log_g, "log_traces": tr.log_traces.half(),
               "post_log_traces": tr.post_log_traces.half(), "sample_seconds": dt, "versions": self.versions}
        res.update(self._score_smooth(tr.z0, seed, f"{OUT}/{root}/img/trunk/s{seed:04d}", 8, mode))
        os.makedirs(f"{OUT}/{root}/trunk", exist_ok=True)
        torch.save(res, f"{OUT}/{root}/trunk/seed_{seed:04d}.pt")
        outputs.commit()
        y = labels_from_logits(res["clip_logits"])
        return {"seed": seed, "seconds": round(dt, 1), "steps_per_s": round(len(ts) / dt, 2),
                "clip_counts": torch.bincount(y, minlength=3).tolist()}

    @modal.method()
    def smooth_branch(self, job: dict) -> dict:
        """Resume the trunk at each t_on in job['t_on'] with smoothing temperature tau to t = 0."""
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        from kmode.sampler import SampleResult
        mode, seed, B, steps, root = job["mode"], job["seed"], job["batch"], job["steps"], job["root"]
        tau_s = job["tau"]
        tau = tau_from_spec(tau_s, self.abar)
        outputs.reload()
        d = torch.load(f"{OUT}/{root}/trunk/seed_{seed:04d}.pt", map_location="cpu", weights_only=False)
        eps_fn, lwf, weights, lam = self._smooth_model(mode, B)
        ts = trailing_timesteps(steps)
        assert ts == d["timesteps"]
        zT, noises = seed_stream(seed, (B, 4, 64, 64), len(ts), device="cuda")
        tr = SampleResult(z0=None, traces=None, timesteps=ts, checkpoints=d["checkpoints"],
                          checkpoint_log_g=d["checkpoint_log_g"])
        out = {"job": job, "versions": self.versions, "conds": {}}
        t0 = time.time()
        for t_on in job["t_on"]:
            i = t_on_indices(ts, [t_on])[0]
            torch.cuda.synchronize()
            t1 = time.time()
            br = run_branch(eps_fn, self.abar, ts, tr, noises, lam, i, tau, weights=weights, log_weight_fn=lwf,
                            device="cuda")
            torch.cuda.synchronize()
            c = {"i_on": i, "sample_seconds": time.time() - t1, "used_w": br.traces.half(),
                 "log_traces": br.log_traces.half(), "post_log_traces": br.post_log_traces.half()}
            c.update(self._score_smooth(br.z0, seed, f"{OUT}/{root}/img/t{t_on}_tau{tau_s}/s{seed:04d}", 2, mode))
            out["conds"][t_on] = c
        os.makedirs(f"{OUT}/{root}/branch", exist_ok=True)
        torch.save(out, f"{OUT}/{root}/branch/seed_{seed:04d}_tau_{tau_s}_g{job['group']}.pt")
        outputs.commit()
        return {"seed": seed, "tau": tau_s, "group": job["group"], "seconds": round(time.time() - t0, 1),
                "steps": sum(len(ts) - c["i_on"] for c in out["conds"].values())}

    @modal.method()
    def smooth_trace(self, job: dict) -> dict:
        """Re-run one seed's trunk and chosen branches (bitwise, same batch shape) and record the whole
        trajectory of selected samples: decoded z_t and x0-hat every `every` timesteps, plus weights.
        Checks the reproduction against the saved final latents."""
        import glob
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        from kmode.sampler import SampleResult
        mode, seed, B, steps, root = job["mode"], job["seed"], job["batch"], job["steps"], job["root"]
        keep, show_t = job["keep"], job["show_t"]
        outputs.reload()
        saved_tr = torch.load(f"{OUT}/{root}/trunk/seed_{seed:04d}.pt", map_location="cpu", weights_only=False)
        eps_fn, lwf, weights, lam = self._smooth_model(mode, B)
        ts = trailing_timesteps(steps)
        t_on_idx = saved_tr["t_on_idx"]
        show_idx = t_on_indices(ts, show_t)
        zT, noises = seed_stream(seed, (B, 4, 64, 64), len(ts), device="cuda")
        tr = run_trunk(eps_fn, self.abar, ts, zT, noises, lam, sorted(set(t_on_idx) | set(show_idx)),
                       weights=weights, log_weight_fn=lwf)
        check = {"trunk_z0_maxdiff": (tr.z0.half().cpu().float() - saved_tr["z0"].float()).abs().max().item()}

        def pics(zs):                       # [n, 4, 64, 64] latents -> uint8 [n, 3, 256, 256]
            x = self._decode(zs.cuda())
            return torch.nn.functional.interpolate(x.float(), size=256, mode="area").round().to(torch.uint8).cpu()

        def record(res, idx_map, final):
            zt = torch.stack([res.checkpoints[k][keep] for k in idx_map])            # [S, n, 4, 64, 64]
            x0 = torch.stack([res.checkpoint_x0[k][keep] for k in idx_map])
            S, n = zt.shape[:2]
            return {"z_t": pics(zt.flatten(0, 1).float()).view(S, n, 3, 256, 256),
                    "x0_hat": pics(x0.flatten(0, 1).float()).view(S, n, 3, 256, 256),
                    "final": pics(final[keep].float())}

        out = {"job": job, "timesteps": ts, "show_idx": show_idx, "keep": keep,
               "trunk": record(tr, show_idx, tr.z0),
               "trunk_post": tr.post_log_traces[:, keep].float(), "trunk_used": tr.traces[:, keep].float()}
        out["trunk"]["show_t"] = [ts[k] for k in show_idx]
        for t_on, tau_s in job["cells"]:
            i_on = t_on_indices(ts, [t_on])[0]
            rel = [k - i_on for k in show_idx if k >= i_on]
            br = run_branch(eps_fn, self.abar, ts, tr, noises, lam, i_on, tau_from_spec(tau_s, self.abar),
                            weights=weights, log_weight_fn=lwf, device="cuda", checkpoint_steps=set(rel))
            saved = None
            for f in glob.glob(f"{OUT}/{root}/branch/seed_{seed:04d}_tau_{tau_s}_g*.pt"):
                d = torch.load(f, map_location="cpu", weights_only=False)
                if t_on in d["conds"]:
                    saved = d["conds"][t_on]["z0"]
            check[f"{t_on}|{tau_s}_z0_maxdiff"] = (br.z0.half().cpu().float() - saved.float()).abs().max().item()
            r = record(br, rel, br.z0)
            r.update({"i_on": i_on, "show_t": [ts[i_on + k] for k in rel], "used": br.traces[:, keep].float(),
                      "post": br.post_log_traces[:, keep].float()})
            out[f"{t_on}|{tau_s}"] = r
        out["check"] = check
        os.makedirs(f"{OUT}/{root}/trace", exist_ok=True)
        torch.save(out, f"{OUT}/{root}/trace/seed_{seed:04d}.pt")
        outputs.commit()
        return {"seed": seed, **check}

    @modal.method()
    def score_reference(self) -> dict:
        """Realism score of the R1 component latents (the caption-mode 'training data' proxy)."""
        import glob
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        outputs.reload()
        rows = []
        for f in sorted(glob.glob(f"{OUT}/r1/job_*.pt")):
            d = torch.load(f, map_location="cpu", weights_only=False)
            z0 = d["z0"].float().cuda()
            rows.append({"job": d["job"]["job"], "labels": d["labels"], "realism": self._realism(z0, 50_000 + d["job"]["job"]),
                         "clip_logits_all": (100.0 * d["clip_emb"].float().cuda() @ self.all_text.float().T).cpu()})
        os.makedirs(f"{OUT}/smooth_ref", exist_ok=True)
        torch.save(rows, f"{OUT}/smooth_ref/r1_scores.pt")
        outputs.commit()
        return {"jobs": len(rows)}

    @modal.method()
    def smooth_smoke(self, mode: str = "content") -> dict:
        """N=50, B=4: trunk, then tau=1 branch (must reproduce the trunk), tau in {8, inf}; timing."""
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        eps_fn, lwf, weights, lam = self._smooth_model(mode, 4)
        ts = trailing_timesteps(50)
        idx = t_on_indices(ts, [999, 500])
        zT, noises = seed_stream(1, (4, 4, 64, 64), len(ts), device="cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        tr = run_trunk(eps_fn, self.abar, ts, zT, noises, lam, idx, weights=weights, log_weight_fn=lwf)
        torch.cuda.synchronize()
        sec_per_step = (time.time() - t0) / len(ts)
        rep = {"sec_per_step_B4": round(sec_per_step, 3), "z0_finite": bool(torch.isfinite(tr.z0).all()),
               "trunk_w_cat_last": tr.log_traces[-1].exp()[:, 0].tolist(), "branches": {}}
        res = {"trunk": self._score_smooth(tr.z0, 1, f"{OUT}/smooth_smoke_{mode}/img/trunk", 4, mode)}
        for i in idx:
            for tau_s in ("1", "8", "inf", "snr14"):
                br = run_branch(eps_fn, self.abar, ts, tr, noises, lam, i, tau_from_spec(tau_s, self.abar),
                                weights=weights, log_weight_fn=lwf, device="cuda")
                key = f"t{ts[i]}_tau{tau_s}"
                rep["branches"][key] = {"max_abs_dz0_vs_trunk": (br.z0 - tr.z0).abs().max().item(),
                                        "finite": bool(torch.isfinite(br.z0).all())}
                res[key] = self._score_smooth(br.z0, 1, f"{OUT}/smooth_smoke_{mode}/img/{key}", 4, mode)
        # batch-32 timing for cost estimates
        z32, n32 = seed_stream(2, (32, 4, 64, 64), 6, device="cuda")
        torch.cuda.synchronize()
        t1 = time.time()
        from kmode.sampler import mixture_sample
        mixture_sample(eps_fn, self.abar, trailing_timesteps(250)[:6], z32, lam, weights=weights,
                       log_weight_fn=lwf, noises=n32, track_bayes=True)
        torch.cuda.synchronize()
        rep["sec_per_step_B32"] = round((time.time() - t1) / 6, 3)
        rep["clip_counts_trunk"] = torch.bincount(labels_from_logits(res["trunk"]["clip_logits"]), minlength=3).tolist()
        os.makedirs(f"{OUT}/smooth_smoke_{mode}", exist_ok=True)
        torch.save({"report": rep, "res": res, "all_text": self.all_text.float().cpu(), "prompts": ALL_PROMPTS},
                   f"{OUT}/smooth_smoke_{mode}/smoke.pt")
        outputs.commit()
        return rep

    # ------------------------------------------------------------------ jobs
    @modal.method()
    def check(self) -> dict:
        """Startup check: models load, one UNet call, CLIP zero-shot on a decoded latent."""
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        z = torch.randn((2, 4, 64, 64), device="cuda")
        e = make_mixture_eps_fn(self.unet, self.comp_emb)(z, 500)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            make_mixture_eps_fn(self.unet, self.comp_emb)(torch.randn((32, 4, 64, 64), device="cuda"), 500)
        torch.cuda.synchronize()
        evals_per_s = 5 * 64 / (time.time() - t0)
        fe, zs = self._decode_and_score(z, "check", 0, n_keep=0)
        return {"eps_shape": list(e.shape), "eps_std": e.std().item(), "clip_shape": list(fe.shape),
                "zs_shape": list(zs.shape), "evals_per_s_batch64": round(evals_per_s), "versions": self.versions}

    @modal.method()
    def clf_features(self, shard: int, n_shards: int, draws: int = 24) -> dict:
        """Cached SD features of forward-noised R1/R3 latents for the classifier head (Prop. 4)."""
        import glob
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        outputs.reload()
        Z, Y = [], []
        for run in ("r1", "r3"):
            for f in sorted(glob.glob(f"{OUT}/{run}/job_*.pt")):
                d = torch.load(f, map_location="cpu", weights_only=False)
                Z.append(d["z0"].float())
                Y.append(d["labels"].long())
        Z, Y = torch.cat(Z), torch.cat(Y)
        idx = torch.arange(len(Z))[shard::n_shards]
        g = torch.Generator(device="cuda").manual_seed(1234 + shard)
        lid = idx.repeat_interleave(draws)
        t = torch.randint(0, 1000, (len(lid),), generator=g, device="cuda")
        z0 = Z[lid].cuda()
        a = self.abar[t][:, None, None, None]
        zt = a.sqrt() * z0 + (1 - a).sqrt() * torch.randn(z0.shape, generator=g, device="cuda")
        t0 = time.time()
        feats = self._features(zt, t)
        import os
        os.makedirs(f"{OUT}/clf_feats", exist_ok=True)
        torch.save({"F": feats.half().cpu(), "T": t.cpu(), "Y": Y[lid], "latent_id": lid},
                   f"{OUT}/clf_feats/shard_{shard}.pt")
        outputs.commit()
        return {"shard": shard, "n": len(lid), "seconds": round(time.time() - t0, 1)}

    @modal.method()
    def v5(self) -> dict:
        """Classifier posterior on R2's saved trajectories (checkpoints), for V5, plus prior at z_T."""
        import glob
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        clf = self._classifier()
        rows = []
        for f in sorted(glob.glob(f"{OUT}/r2/job_*.pt")):
            d = torch.load(f, map_location="cpu", weights_only=False)
            if not d["checkpoints"]:
                continue
            ts = d["timesteps"]
            for i, z in d["checkpoints"].items():
                with torch.no_grad():
                    q = clf(z.float().cuda(), ts[i]).exp()[:, 0].cpu()
                rows.append({"step": i, "t": ts[i], "q_cat": q, "bayes_w_cat": d["traces"][i].float()[:, 0],
                             "job": d["job"]["job"]})
        import os
        os.makedirs(f"{OUT}/v5", exist_ok=True)
        torch.save(rows, f"{OUT}/v5/v5.pt")
        outputs.commit()
        return {"rows": len(rows)}

    @modal.method()
    def run_job(self, job: dict) -> dict:
        if self.load_error:
            raise RuntimeError("startup failed:\n" + self.load_error)
        kind, run, k = job["kind"], job["run"], job["job"]
        B, seed = job["batch"], job["seed"]
        gen = torch.Generator(device="cuda").manual_seed(seed)
        zT = torch.randn((B, 4, 64, 64), generator=gen, device="cuda")
        log_lam = torch.tensor(PI).log()
        res = {"job": job, "versions": self.versions, "captions": CAPTIONS, "pi": PI}
        torch.cuda.synchronize()
        t0 = time.time()

        if kind == "mixture":
            ts = trailing_timesteps(job["steps"])
            unet, dt = self._unet(job.get("fp32", False))
            eps_fn = make_mixture_eps_fn(unet, self.comp_emb, unet_dtype=dt)
            init = None
            if job.get("init") == "classifier":
                with torch.no_grad():
                    init = self._classifier()(zT, ts[0]).float()
                res["init_log_weights"] = init.cpu()
            ck = set(job.get("checkpoints", []))
            r = mixture_sample(eps_fn, self.abar, ts, zT, log_lam, generator=gen,
                               init_log_weights=init, checkpoint_steps=ck or None)
            z0 = r.z0
            res.update(traces=r.traces.half(), log_traces=r.log_traces,
                       checkpoints={i: v.half() for i, v in r.checkpoints.items()}, timesteps=ts)
            n_evals = B * len(CAPTIONS) * len(ts)
            if job.get("compare_fp32"):
                # same seed, fp32 UNet: rerun from the same z_T and noise stream
                gen2 = torch.Generator(device="cuda").manual_seed(seed)
                zT2 = torch.randn((B, 4, 64, 64), generator=gen2, device="cuda")
                u32, d32 = self._unet(True)
                r32 = mixture_sample(make_mixture_eps_fn(u32, self.comp_emb, unet_dtype=d32), self.abar, ts,
                                     zT2, log_lam, generator=gen2)
                res.update(z0_fp32=r32.z0.half().cpu(), traces_fp32=r32.traces.half(),
                           log_traces_fp32=r32.log_traces)
                n_evals *= 2

        elif kind == "label_first":
            ts = trailing_timesteps(job["steps"])
            g2 = torch.Generator().manual_seed(seed + 10_000)
            labels = torch.multinomial(torch.tensor(PI), B, replacement=True, generator=g2)
            eps1 = make_per_sample_eps_fn(self.unet, self.comp_emb[labels.cuda()])
            z0 = single_sample(lambda z, t: eps1(z, t)[:, 0], self.abar, ts, zT, generator=gen)
            res.update(labels=labels, timesteps=ts)
            n_evals = B * len(ts)

        elif kind == "component":
            # R1: one caption for the whole job, deterministic DDIM, guidance scale 1
            ts = trailing_timesteps(job["steps"])
            c = job["component"]
            eps1 = make_per_sample_eps_fn(self.unet, self.comp_emb[[c] * B])
            z0 = ddim_sample(lambda z, t: eps1(z, t)[:, 0], self.abar, ts, zT)
            res.update(labels=torch.full((B,), c), timesteps=ts)
            n_evals = B * len(ts)
        else:
            raise ValueError(kind)

        torch.cuda.synchronize()
        dt_s = time.time() - t0
        clip_emb, zs_logits = self._decode_and_score(z0, run, k)
        res.update(z0=z0.half().cpu(), clip_emb=clip_emb, zs_logits=zs_logits, zs_prompts=ZS_PROMPTS,
                   sample_seconds=dt_s, unet_evals=n_evals, evals_per_s=n_evals / dt_s)
        import os
        os.makedirs(f"{OUT}/{run}", exist_ok=True)
        torch.save(res, f"{OUT}/{run}/job_{k:04d}.pt")
        outputs.commit()
        cat_dog = zs_logits[:, :2].softmax(1)[:, 0]
        return {"run": run, "job": k, "seconds": round(dt_s, 1), "evals_per_s": round(n_evals / dt_s),
                "frac_cat_clip": round((cat_dog > 0.5).float().mean().item(), 3),
                "off_mode_clip": round((zs_logits.argmax(1) >= 2).float().mean().item(), 3)}


@app.function(image=image, gpu="H100", volumes={OUT: outputs}, timeout=20 * 60)
def train_clf(steps: int = 6000) -> dict:
    import glob
    import json
    from kmode.classifier import train_classifier

    outputs.reload()
    Z, Y = [], []
    for run in ("r1", "r3"):
        for f in sorted(glob.glob(f"{OUT}/{run}/job_*.pt")):
            d = torch.load(f, map_location="cpu", weights_only=False)   # our own job files
            Z.append(d["z0"].float())
            Y.append(d["labels"].long())
    Z, Y = torch.cat(Z), torch.cat(Y)
    print(f"training on {len(Z)} latents, class counts {torch.bincount(Y).tolist()}")
    t0 = time.time()
    arch = {"ch": [32, 64, 128, 128]}
    model, report = train_classifier(Z, Y, sd_alphas_cumprod(dtype=torch.float32), steps=steps,
                                     ch=tuple(arch["ch"]), dropout=0.3, weight_decay=0.05, flip=True)
    report["seconds"] = time.time() - t0
    report["n_latents"] = len(Z)
    import os
    os.makedirs(f"{OUT}/clf", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": arch}, f"{OUT}/clf/classifier.pt")
    with open(f"{OUT}/clf/report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    outputs.commit()
    return {"seconds": report["seconds"], "train_acc_t_lt_50": round(report["train_acc_t_lt_50"], 3), "acc_by_bin": [round(b["acc"], 3) for b in report["bins"]],
            "ece_by_bin": [round(b["ece"], 3) for b in report["bins"]]}


@app.function(image=image, gpu="H100", volumes={OUT: outputs}, timeout=20 * 60)
def train_head() -> dict:
    import glob
    import json
    from kmode.classifier import train_feature_head

    outputs.reload()
    parts = [torch.load(f, map_location="cpu") for f in sorted(glob.glob(f"{OUT}/clf_feats/shard_*.pt"))]
    cat_ = lambda k: torch.cat([p[k] for p in parts])
    model, report = train_feature_head(cat_("F"), cat_("T"), cat_("Y"), cat_("latent_id"))
    torch.save({"state_dict": model.state_dict()}, f"{OUT}/clf/head.pt")
    with open(f"{OUT}/clf/head_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    outputs.commit()
    return {"train_acc_t_lt_50": round(report["train_acc_t_lt_50"], 3),
            "val_acc_by_bin": [round(b["acc"], 3) for b in report["bins"]],
            "ece_by_bin": [round(b["ece"], 3) for b in report["bins"]]}


@app.function(image=image, gpu="H100", volumes={OUT: outputs}, timeout=20 * 60)
def train_head3() -> dict:
    """C2: 3-class (cat/dog/other) noisy classifier head on SD features, prior-corrected to the
    class frequencies of SD's unconditional samples. Reports the 'good enough' gates."""
    import glob
    import json
    from kmode.classifier import train_feature_head

    outputs.reload()
    parts = [torch.load(f, map_location="cpu") for f in sorted(glob.glob(f"{OUT}/clf3_feats/shard_*.pt"))]
    cat_ = lambda k: torch.cat([p[k] for p in parts])
    F_, T_, Y_, L_ = cat_("F"), cat_("T"), cat_("Y"), cat_("latent_id")
    counts_all = parts[0]["counts_all"].double()
    pi_true = counts_all / counts_all.sum()
    pi_train = torch.bincount(Y_, minlength=3).double() / len(Y_)
    model, report = train_feature_head(F_, T_, Y_, L_, steps=6000)
    model.log_prior_shift.copy_((pi_true.log() - pi_train.log()).float().to(model.log_prior_shift.device))
    report.update(pi_true=pi_true.tolist(), pi_train=pi_train.tolist(), counts_all=counts_all.tolist())
    report["gates"] = {"val_acc_t_lt_100>=0.85": report["val_acc_t_lt_100"] >= 0.85,
                       "val_pair_acc_t_lt_100>=0.85": report["val_pair_acc_t_lt_100"] >= 0.85,
                       "max_ece<=0.05": report["max_ece"] <= 0.05}
    os.makedirs(f"{OUT}/clf3", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "pi_true": pi_true.tolist(), "pi_train": pi_train.tolist(),
                "feat_dim": F_.shape[1]}, f"{OUT}/clf3/head.pt")
    with open(f"{OUT}/clf3/head_report.json", "w") as fh:
        json.dump(report, fh, indent=2)
    outputs.commit()
    return {"gates": report["gates"], "val_acc_t_lt_100": round(report["val_acc_t_lt_100"], 3),
            "val_pair_acc_t_lt_100": round(report["val_pair_acc_t_lt_100"], 3), "max_ece": round(report["max_ece"], 3),
            "pi_true": [round(x, 4) for x in pi_true.tolist()],
            "acc_by_bin": [round(b["acc"], 3) for b in report["bins"]],
            "ece_by_bin": [round(b["ece"], 3) for b in report["bins"]]}


T_ON = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100]
T_ON_GROUPS = [[999, 100, 800, 300, 600], [900, 200, 700, 400, 500]]   # ~700 / 675 steps at N=250


def smoothing_jobs(run: str, mode: str, taus: list[str], n_seeds: int = 8, batch: int = 32) -> list[dict]:
    root = f"smooth_{mode}"
    if run == "s_trunk":
        J = [dict(mode=mode, seed=s, batch=batch, steps=250, t_on=T_ON, root=root) for s in range(n_seeds)]
    elif run == "s_branch":
        J = [dict(mode=mode, seed=s, batch=batch, steps=250, t_on=grp, group=gi, tau=tau, root=root)
             for tau in taus for s in range(n_seeds) for gi, grp in enumerate(T_ON_GROUPS)]
    else:
        raise ValueError(run)
    for k, j in enumerate(J):
        j["job"] = k
    return J


CKPT_1000 = list(range(0, 1000, 50)) + [999]
CKPT_250 = list(range(0, 250, 25)) + [249]


def jobs_for(run: str) -> list[dict]:
    J = []
    if run == "smoke":
        J = [dict(kind="mixture", steps=50, batch=8, seed=0, checkpoints=[0, 25, 49])]
    elif run == "r1":
        for c in range(len(CAPTIONS)):
            J += [dict(kind="component", component=c, steps=50, batch=64, seed=100_000 * (c + 1) + i)
                  for i in range(2000 // 64 + 1)]                       # 32 x 64 = 2048 per caption
    elif run == "r2":
        J = [dict(kind="mixture", steps=1000, batch=32, seed=i, checkpoints=CKPT_1000 if i < 2 else [])
             for i in range(32)]                                          # 1024 samples
    elif run == "r3":
        J = [dict(kind="label_first", steps=1000, batch=64, seed=50_000 + i) for i in range(16)]
    elif run == "r4":
        J = [dict(kind="mixture", steps=250, batch=32, seed=i, checkpoints=CKPT_250 if i < 2 else [])
             for i in range(16)]
    elif run == "r5":
        J = [dict(kind="mixture", steps=1000, batch=16, seed=900, compare_fp32=True)]
    elif run == "r6":
        J = [dict(kind="mixture", steps=1000, batch=32, seed=i, init="classifier",
                  checkpoints=CKPT_1000 if i < 2 else []) for i in range(16)]
    else:
        raise ValueError(run)
    for k, j in enumerate(J):
        j.update(run=run, job=k)
    return J


@app.local_entrypoint()
def main(run: str = "smoke", mode: str = "content", taus: str = "2,8,32,inf,snr7,snr14", start: int = 0, n: int = 32768,
         spawn: bool = False):
    if os.environ.get("MODAL_ENVIRONMENT") != MODAL_ENV:
        raise SystemExit(f"refusing to run: set MODAL_ENVIRONMENT={MODAL_ENV} (use scripts/m)")
    # ---- score-smoothing experiment
    if run == "uncond":            # C1: unconditional samples [start, start + n), 128 per job
        jobs = [dict(batch=128, steps=25, seed=300_000 + k, job=k) for k in range(start // 128, (start + n) // 128)]
        print(f"uncond: {len(jobs)} jobs")
        tot = [0, 0, 0]
        for r in SD().uncond_job.map(jobs, order_outputs=False):
            tot = [a + b for a, b in zip(tot, r["counts"])]
            if r["job"] % 16 == 0:
                print(r, "running totals cat/dog/other:", tot, flush=True)
        print("totals cat/dog/other:", tot)
        return
    if run == "clf3":              # C2: features + 3-class head + gates
        n_sh = 4
        for r in SD().clf3_features.map(range(n_sh), kwargs={"n_shards": n_sh}):
            print(r, flush=True)
        print(train_head3.remote())
        return
    if run == "s_smoke":
        print(SD().smooth_smoke.remote(mode))
        return
    if run == "s_ref":
        print(SD().score_reference.remote())
        return
    if run == "s_trace":           # full trajectories of the clean mode-switch examples
        import json
        sel = json.load(open("results/smoothing/inspect/clean_mode_switches_idx.json"))
        per_seed: dict = {}
        for cell, idx in sel.items():
            t_on, tau_s = cell.split("|")
            for i in idx:
                d = per_seed.setdefault(i // 32, {"keep": set(), "cells": set()})
                d["keep"].add(i % 32)
                d["cells"].add((int(t_on), tau_s))
        jobs = [dict(mode=mode, seed=s, batch=32, steps=250, root=f"smooth_{mode}", keep=sorted(v["keep"]),
                     cells=sorted(v["cells"]), show_t=list(range(999, 0, -50))) for s, v in sorted(per_seed.items())]
        print(f"s_trace: {len(jobs)} seeds")
        for r in SD().smooth_trace.map(jobs, order_outputs=False):
            print(r, flush=True)
        return
    if run in ("s_trunk", "s_branch"):
        tl = [x.strip() for x in taus.split(",")]
        jobs = smoothing_jobs(run, mode, tl)
        if run == "s_branch":      # resume: skip (seed, tau, group) files already on the Volume
            try:
                done = {e.path.split("/")[-1] for e in outputs.listdir(f"smooth_{mode}/branch")}
            except Exception:  # noqa: BLE001  (no branch directory yet)
                done = set()
            print(f"skipping {len(done)} finished branch files")
            jobs = [j for j in jobs if f"seed_{j['seed']:04d}_tau_{j['tau']}_g{j['group']}.pt" not in done]
        fn = SD().smooth_trunk if run == "s_trunk" else SD().smooth_branch
        print(f"{run} ({mode}): {len(jobs)} jobs")
        if spawn:   # fire-and-forget (use with `run --detach`): all inputs queued server-side now
            fn.spawn_map(jobs)
            print("spawned; outputs land on the Volume")
            return
        t0 = time.time()
        for r in fn.map(jobs, order_outputs=False):
            print(r, flush=True)
        print(f"{run} done in {time.time() - t0:.0f}s wall")
        return
    if run == "clf":
        print(train_clf.remote())
        return
    if run == "clf2":
        n = 4
        for r in SD().clf_features.map(range(n), kwargs={"n_shards": n}):
            print(r, flush=True)
        print(train_head.remote())
        return
    if run == "v5":
        print(SD().v5.remote())
        return
    if run == "check":
        print(SD().check.remote())
        return
    jobs = jobs_for(run)
    print(f"{run}: {len(jobs)} jobs")
    t0 = time.time()
    for r in SD().run_job.map(jobs, order_outputs=False):
        print(r, flush=True)
    print(f"{run} done in {time.time() - t0:.0f}s wall")
