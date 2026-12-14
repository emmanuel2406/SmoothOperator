"""Modal app, part 2: score smoothing on arbitrary caption-mode sets (distance and k > 2), plus a judge.

    scripts/m run modal_sets.py --run smoke            # tiny run + control + speed benchmark (~$0.5)
    scripts/m run modal_sets.py --run refs             # "training data" samples for the new captions
    scripts/m run --detach modal_sets.py --run exp1    # cat/dog: levels x switch-off times
    scripts/m run --detach modal_sets.py --run exp2    # close vs far pairs
    scripts/m run --detach modal_sets.py --run exp3    # k = 3, 4
    scripts/m run --detach modal_sets.py --run judge   # DINOv2 + CLIP + vision-language judge on everything

Same model as modal_app.py: eps_A = sum_j w_j eps(z, t, "a photo of a <concept_j>"), guidance scale 1,
lambda = 1/k, Bayes-tracked weights, no negative prompt, reward or extra guidance. Every (set, seed) job
runs its unsmoothed trunk and all smoothing cells in one container, so pairs share numerics; all sets
share z_T and noise for equal seeds. Outputs: Volume kmode-outputs, sets/<set>/, refs/, judge/.
"""
from __future__ import annotations

import os
import time

import modal

MODAL_ENV = "Diffusion-Creativity"
app = modal.App("kmode-two-mode", tags={"project": "kmode-two-mode"})
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CLIP_ID = "openai/clip-vit-base-patch32"
DINO_ID = "facebook/dinov2-base"
VLM_ID = "Qwen/Qwen3-VL-8B-Instruct"
CACHE, OUT = "/cache", "/outputs"

SETS = {
    "cat-dog": ["cat", "dog"], "cat-tiger": ["cat", "tiger"],                     # close pairs
    "cat-car": ["cat", "car"], "cat-lamp": ["cat", "lamp"],                       # far pairs
    "cat-dog-tiger": ["cat", "dog", "tiger"], "cat-dog-tiger-rabbit": ["cat", "dog", "tiger", "rabbit"],
    "cat-dog-lamp": ["cat", "dog", "lamp"], "cat-dog-lamp-car": ["cat", "dog", "lamp", "car"],
}
NEW_REFS = ["tiger", "rabbit", "lamp", "car"]          # cat and dog references are R1
CONCEPTS = ["cat", "dog", "tiger", "rabbit", "lamp", "car"]
EXP = {
    "exp1": dict(sets=["cat-dog"], seeds=8, taus=["2", "4", "8", "16", "32", "inf"],
                 windows={t: [800, 600, 400] for t in ("4", "8", "16", "32", "inf")}, late={}),
    "exp2": dict(sets=["cat-tiger", "cat-car", "cat-lamp"], seeds=4, taus=["2", "8", "32", "inf"],
                 windows={"8": [600], "inf": [600]}, late={"inf": [800, 600, 400]}),
    "exp3": dict(sets=["cat-dog-tiger", "cat-dog-lamp", "cat-dog-tiger-rabbit", "cat-dog-lamp-car"], seeds=4,
                 taus=["2", "8", "32", "inf"], windows={"8": [600], "inf": [600]}, late={}),
}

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
    from kmode.sampler import ddim_sample, mixture_sample, sd_alphas_cumprod, trailing_timesteps
    from kmode.sd_eps import make_mixture_eps_fn, make_per_sample_eps_fn
    from kmode.smoothing import run_cells, seed_stream


def caption(c: str) -> str:
    return f"a photo of a {c}"


def _save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)
    outputs.commit()


@app.cls(image=image, gpu="H100", volumes={CACHE: hf_cache, OUT: outputs}, timeout=45 * 60,
         max_containers=4, scaledown_window=30)
class Sampler:
    @modal.enter()
    def load(self):
        self.err = None
        try:
            from diffusers import StableDiffusionPipeline
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float16, safety_checker=None,
                                                           requires_safety_checker=False).to("cuda")
            self.unet = pipe.unet.requires_grad_(False)
            self.abar = sd_alphas_cumprod(dtype=torch.float32).cuda()
            assert torch.allclose(self.abar, pipe.scheduler.alphas_cumprod.float().cuda(), atol=1e-6)
            assert pipe.scheduler.config.prediction_type == "epsilon"
            tok = pipe.tokenizer
            ids = tok([caption(c) for c in CONCEPTS], padding="max_length", max_length=tok.model_max_length,
                      truncation=True, return_tensors="pt").input_ids.cuda()
            with torch.no_grad():
                self.emb = dict(zip(CONCEPTS, pipe.text_encoder(ids).last_hidden_state))
            self.fast = None
        except Exception as e:  # noqa: BLE001  (avoid a billed restart loop; jobs then fail fast)
            import traceback
            self.err = f"{e}\n{traceback.format_exc()}"
            print("STARTUP FAILED:\n" + self.err, flush=True)

    def _unet(self, compiled: bool):
        if not compiled:
            return self.unet
        if self.fast is None:
            self.unet.to(memory_format=torch.channels_last)
            self.fast = torch.compile(self.unet)
        return self.fast

    def _eps(self, names, batch, compiled):
        f = make_mixture_eps_fn(self._unet(compiled), torch.stack([self.emb[c] for c in names]))
        with torch.no_grad():
            for _ in range(3):                                   # fix kernels / compile before the paired runs
                f(torch.zeros((batch, 4, 64, 64), device="cuda"), 999)
        torch.cuda.synchronize()
        return f

    @modal.method()
    def cells(self, job: dict) -> dict:
        if self.err:
            raise RuntimeError(self.err)
        names, seed, B = SETS[job["set"]], job["seed"], job["batch"]
        t0 = time.time()
        eps_fn = self._eps(names, B, job["compiled"])
        t1 = time.time()
        lam = torch.full((len(names),), 1.0 / len(names), device="cuda").log()
        ts = trailing_timesteps(job["steps"])
        zT, noises = seed_stream(seed, (B, 4, 64, 64), len(ts), device="cuda")
        tr, cells = run_cells(eps_fn, self.abar, ts, zT, noises, lam, job["taus"], job["windows"], job["late"],
                              device="cuda", control=job["control"])
        pack = lambda r: {"z0": r.z0.half().cpu(), "used_w": r.traces.half(), "post": r.post_log_traces.half()}  # noqa: E731
        rep = {"set": job["set"], "seed": seed, "warmup_s": round(t1 - t0), "sample_s": round(time.time() - t1),
               "finite": all(bool(torch.isfinite(r.z0).all()) for r in cells.values())}
        if job["control"]:
            rep["control_maxdiff"] = (cells["999|1|0"].z0 - tr.z0).abs().max().item()
        _save({"job": job, "names": names, "timesteps": ts, "report": rep, "trunk": pack(tr),
               "cells": {k: pack(r) for k, r in cells.items()}}, f"{OUT}/{job['root']}/{job['set']}/seed_{seed:04d}.pt")
        return rep

    @modal.method()
    def ref(self, name: str, n: int = 1024, batch: int = 64) -> dict:
        """Samples of one caption mode alone (DDIM-50, as R1): the 'training data' of that mode."""
        if self.err:
            raise RuntimeError(self.err)
        ts, z0 = trailing_timesteps(50), []
        f = make_per_sample_eps_fn(self.unet, self.emb[name][None].expand(batch, -1, -1))
        for i in range(n // batch):
            g = torch.Generator(device="cuda").manual_seed(100_000 * (CONCEPTS.index(name) + 1) + i)
            with torch.no_grad():
                z0.append(ddim_sample(lambda z, t: f(z, t)[:, 0], self.abar, ts,
                                      torch.randn((batch, 4, 64, 64), generator=g, device="cuda")).half().cpu())
        _save({"name": name, "z0": torch.cat(z0)}, f"{OUT}/refs/{name}.pt")
        return {"ref": name, "n": n}

    @modal.method()
    def bench(self) -> dict:
        """Seconds per sampler step at B = 32, eager vs channels_last + torch.compile."""
        if self.err:
            raise RuntimeError(self.err)
        out = {}
        for compiled in (False, True):
            for names in (["cat", "dog"], ["cat", "dog", "lamp", "car"]):
                t0 = time.time()
                f = self._eps(names, 32, compiled)
                warm = time.time() - t0
                z, n = seed_stream(1, (32, 4, 64, 64), 21, device="cuda")
                lam = torch.full((len(names),), 1.0 / len(names), device="cuda").log()
                t0 = time.time()
                mixture_sample(f, self.abar, trailing_timesteps(21), z, lam, noises=n)
                torch.cuda.synchronize()
                out[f"compiled={compiled} k={len(names)}"] = {"warmup_s": round(warm, 1), "s_per_step": round((time.time() - t0) / 21, 4)}
        return out


# ------------------------------------------------------------------ judge
ID_OPTIONS = ["a cat", "a dog", "a tiger", "a rabbit", "a lamp", "a car", "some other animal",
              "some other object, a person, or a scene",
              "a single subject that blends two different kinds of things (for example part cat and part dog)",
              "nothing recognizable: the image is garbled or incoherent"]
Q_ID = ("What is the main subject of this image? Answer with a single letter.\n"
        + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(ID_OPTIONS)))
Q_REAL = ("Rate how realistic and coherent this image is as a photograph, from 1 to 5. 1 = incoherent, melted or "
          "unrecognizable. 2 = severe distortions. 3 = clear anatomical or structural errors. 4 = minor flaws. "
          "5 = looks like a real photograph. Answer with a single digit.")
Q_HYB = ("Look closely at the main subject. Does one single subject combine body parts or features of two different "
         "kinds of animals or objects (for example a cat's body with a dog's face)? Answer Yes or No.")

# "Well-formed" score = mean log-odds over these five (sign: +1 if Yes is good). The single realism rating above
# separated degraded from clear images poorly on the earlier blind audit (AUC 0.70); this mean gives 0.895.
Q_FORM = [
    (+1, "Is the main subject of this image a complete, correctly formed animal or object, with all its parts in the right places? Answer Yes or No."),
    (-1, "Is something visibly wrong with the main subject, such as a missing or melted face, extra limbs, or a shapeless mass of fur? Answer Yes or No."),
    (-1, "Is this image garbled or distorted, like a failed computer-generated image? Answer Yes or No."),
    (+1, "Would a person immediately recognize what the main subject of this image is? Answer Yes or No."),
    (+1, "Ignoring artistic style, does the main subject have a clear, well-formed face or shape? Answer Yes or No."),
]


def q_has(c: str) -> str:
    return f"Is there a {c} in this image? Answer Yes or No."


@app.cls(image=image, gpu="H100", volumes={CACHE: hf_cache, OUT: outputs}, timeout=45 * 60,
         max_containers=3, scaledown_window=30)
class Judge:
    @modal.enter()
    def load(self):
        self.err = None
        try:
            from diffusers import AutoencoderKL
            from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor, CLIPModel
            self.vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae", torch_dtype=torch.float16).cuda().eval()
            self.clip = CLIPModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).cuda().eval()
            self.dino = AutoModel.from_pretrained(DINO_ID, torch_dtype=torch.float16).cuda().eval()
            self.vlm = AutoModelForImageTextToText.from_pretrained(VLM_ID, dtype=torch.bfloat16).cuda().eval()
            self.proc = AutoProcessor.from_pretrained(VLM_ID)
            hf_cache.commit()
            tok = self.proc.tokenizer
            one = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
            for s in [chr(65 + i) for i in range(len(ID_OPTIONS))] + list("12345") + ["Yes", "No"]:
                assert len(one(s)) == 1, s
            self.ans = {"id": [one(chr(65 + i))[0] for i in range(len(ID_OPTIONS))],
                        "real": [one(d)[0] for d in "12345"], "yn": [one("Yes")[0], one("No")[0]]}
            self._text = {}
        except Exception as e:  # noqa: BLE001
            import traceback
            self.err = f"{e}\n{traceback.format_exc()}"
            print("STARTUP FAILED:\n" + self.err, flush=True)

    def _embed(self, x, model, size, mean, std):
        x = torch.nn.functional.interpolate(x, size=(size, size), mode="bicubic", antialias=True).clamp(0, 1)
        m, s = (torch.tensor(v, device="cuda")[:, None, None] for v in (mean, std))
        return ((x - m) / s).half()

    def _ask(self, vis: dict, question: str, ids: list[int], sample_img) -> "torch.Tensor":
        """Answer probabilities [B, len(ids)], renormalised over the allowed answers (one forward pass).
        All images have one size, so the tokenised prompt is identical across the batch."""
        if question not in self._text:
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
            text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            enc = self.proc(text=[text], images=[sample_img], return_tensors="pt")
            self._text[question] = {k: v.cuda() for k, v in enc.items() if k not in ("pixel_values", "image_grid_thw")}
        B = vis["image_grid_thw"].shape[0]
        enc = {k: v.expand(B, *v.shape[1:]) for k, v in self._text[question].items()}
        logits = self.vlm(**enc, **vis, logits_to_keep=1).logits[:, -1].float()
        return logits[:, ids].softmax(1).cpu()

    @torch.no_grad()
    def _rate(self, z0, concepts, batch: int = 64, n_vlm: int | None = None) -> dict:
        import io
        from PIL import Image
        out, jpg = {}, []
        for i in range(0, len(z0), batch):
            z = z0[i:i + batch].cuda().half()
            x = torch.cat([self.vae.decode(z[j:j + 16] / self.vae.config.scaling_factor).sample
                           for j in range(0, len(z), 16)]).float()
            x = (x.clamp(-1, 1) + 1) / 2
            r = {}
            c = self.clip.vision_model(pixel_values=self._embed(x, None, 224, [0.48145466, 0.4578275, 0.40821073],
                                                                [0.26862954, 0.26130258, 0.27577711])).pooler_output
            r["clip"] = self.clip.visual_projection(c).half().cpu()
            r["dino"] = self.dino(pixel_values=self._embed(x, None, 224, [0.485, 0.456, 0.406],
                                                           [0.229, 0.224, 0.225])).last_hidden_state[:, 0].half().cpu()
            u8 = lambda s: (torch.nn.functional.interpolate(x, size=(s, s), mode="bicubic", antialias=True)  # noqa: E731
                            .clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            if n_vlm is None or i < n_vlm:                       # references: embeddings for all, judge for some
                pil = [Image.fromarray(a) for a in u8(448)]
                v = self.proc.image_processor(images=pil, return_tensors="pt")
                vis = {"pixel_values": v["pixel_values"].cuda(), "image_grid_thw": v["image_grid_thw"].cuda()}
                r["id"] = self._ask(vis, Q_ID, self.ans["id"], pil[0])
                r["real"] = self._ask(vis, Q_REAL, self.ans["real"], pil[0])
                r["hyb"] = self._ask(vis, Q_HYB, self.ans["yn"], pil[0])[:, 0]
                r["form"] = torch.stack([self._ask(vis, q, self.ans["yn"], pil[0])[:, 0] for _, q in Q_FORM], 1)
                for name in concepts:
                    r[f"has_{name}"] = self._ask(vis, q_has(name), self.ans["yn"], pil[0])[:, 0]
            for k, t in r.items():
                out.setdefault(k, []).append(t)
            for a in u8(256):
                b = io.BytesIO()
                Image.fromarray(a).save(b, "JPEG", quality=88)
                jpg.append(b.getvalue())
        return {**{k: torch.cat(v) for k, v in out.items()}, "jpg": jpg}

    @modal.method()
    def try_questions(self, jpgs: list[bytes], questions: list[str]) -> list[list[float]]:
        """P(yes) of candidate yes/no questions on given JPEGs (judge calibration only)."""
        import io
        from PIL import Image
        if self.err:
            raise RuntimeError(self.err)
        pil = [Image.open(io.BytesIO(b)).convert("RGB").resize((448, 448), Image.BICUBIC) for b in jpgs]
        res = [[] for _ in questions]
        with torch.no_grad():
            for i in range(0, len(pil), 64):
                v = self.proc.image_processor(images=pil[i:i + 64], return_tensors="pt")
                vis = {"pixel_values": v["pixel_values"].cuda(), "image_grid_thw": v["image_grid_thw"].cuda()}
                for q, r in zip(questions, res):
                    r += self._ask(vis, q, self.ans["yn"], pil[0])[:, 0].tolist()
        return res

    @modal.method()
    def rate_file(self, job: dict) -> dict:
        """job: src (Volume path), kind ('set' | 'ref' | 'old'), concepts, dst."""
        if self.err:
            raise RuntimeError(self.err)
        outputs.reload()
        t0 = time.time()
        if job["kind"] == "r1":                                  # first 1024 R1 samples of each caption
            zs, n = [], 0
            for f in job["src"]:
                d = torch.load(f"{OUT}/{f}", map_location="cpu", weights_only=False)
                zs.append(d["z0"])
                assert (d["labels"] == job["label"]).all()
            parts = {"ref": torch.cat(zs)[:1024]}
        elif job["kind"] == "audit":                             # the blind-rated images: validates the judge
            cache, zs = {}, []
            for cell, i in job["items"]:
                f = (f"trunk/seed_{i // 32:04d}.pt" if cell == "trunk" else
                     "branch/seed_{:04d}_tau_{}_g{}.pt".format(i // 32, cell.split("|")[1], 0 if cell.startswith("999") else 1))
                if f not in cache:
                    cache[f] = torch.load(f"{OUT}/smooth_caption/{f}", map_location="cpu", weights_only=False)
                d = cache[f] if cell == "trunk" else cache[f]["conds"][int(cell.split("|")[0])]
                zs.append(d["z0"][i % 32])
            parts = {"audit": torch.stack(zs)}
        else:
            d = torch.load(f"{OUT}/{job['src']}", map_location="cpu", weights_only=False)
            if job["kind"] == "set":
                parts = {"trunk": d["trunk"]["z0"], **{k: c["z0"] for k, c in d["cells"].items()}}
            elif job["kind"] == "ref":
                parts = {"ref": d["z0"]}
            elif job["kind"] == "old_trunk":
                parts = {"trunk": d["z0"]}
            else:                                                # first grid: switch-on times, kept on to t = 0
                parts = {f"{t}|{d['job']['tau']}|0": c["z0"] for t, c in d["conds"].items() if t in job["t_on"]}
        n = sum(len(z) for z in parts.values())
        cat = self._rate(torch.cat(list(parts.values())), job["concepts"], n_vlm=256 if "ref" in parts else None)
        res, i = {}, 0
        for k, z in parts.items():
            res[k] = {m: v[i:i + len(z)] for m, v in cat.items()}
            i += len(z)
        _save({"job": job, "id_options": ID_OPTIONS, "cells": res}, f"{OUT}/judge/{job['dst']}")
        return {"dst": job["dst"], "n": n, "seconds": round(time.time() - t0)}


# ------------------------------------------------------------------ launch
def cell_jobs(run: str, compiled: bool) -> list[dict]:
    e = EXP[run]
    return [dict(set=s, seed=seed, batch=32, steps=250, taus=e["taus"], windows=e["windows"], late=e["late"],
                 control=seed == 0, compiled=compiled, root="sets") for s in e["sets"] for seed in range(e["seeds"])]


def judge_jobs() -> list[dict]:
    J = [dict(kind="set", src=f"sets/{s}/seed_{j['seed']:04d}.pt", concepts=SETS[s], dst=f"{s}/seed_{j['seed']:04d}.pt")
         for run in EXP for j in cell_jobs(run, True) for s in [j["set"]]]
    J += [dict(kind="ref", src=f"refs/{c}.pt", concepts=CONCEPTS, dst=f"refs/{c}.pt") for c in NEW_REFS]
    J += [dict(kind="r1", src=[f"r1/job_{32 * c + i:04d}.pt" for i in range(16)], label=c, concepts=CONCEPTS,
               dst=f"refs/{CONCEPTS[c]}.pt") for c in (0, 1)]
    J += [dict(kind="old_trunk", src=f"smooth_caption/trunk/seed_{s:04d}.pt", concepts=SETS["cat-dog"],
               dst=f"old/trunk_{s:04d}.pt") for s in range(8)]
    J += [dict(kind="old", src=f"smooth_caption/branch/seed_{s:04d}_tau_{t}_g{g}.pt", t_on=[800, 700, 600, 500],
               concepts=SETS["cat-dog"], dst=f"old/seed_{s:04d}_tau_{t}_g{g}.pt")
          for s in range(8) for t in ("8", "inf") for g in (0, 1)]
    return J


def audit_job() -> dict:
    import json
    items = json.load(open("results/smoothing/audit/key.json"))["items"]
    return dict(kind="audit", items=items, concepts=CONCEPTS, dst="audit.pt")


def _existing(folder: str) -> set[str]:
    try:
        return {e.path for e in outputs.listdir(folder, recursive=True)}
    except Exception:  # noqa: BLE001  (folder not created yet)
        return set()


@app.local_entrypoint()
def main(run: str = "smoke", eager: bool = False, only: str = "", spawn: bool = False):
    if os.environ.get("MODAL_ENVIRONMENT") != MODAL_ENV:
        raise SystemExit(f"refusing to run: set MODAL_ENVIRONMENT={MODAL_ENV} (use scripts/m)")
    if run == "smoke":
        S = Sampler()
        print(S.bench.remote(), flush=True)
        print(S.cells.remote(dict(set="cat-dog-lamp", seed=0, batch=8, steps=50, taus=["8", "inf"], windows={"inf": [600]},
                                  late={"inf": [600]}, control=True, compiled=True, root="sets_smoke")), flush=True)
        print(Judge().rate_file.remote(dict(kind="set", src="sets_smoke/cat-dog-lamp/seed_0000.pt",
                                            concepts=SETS["cat-dog-lamp"], dst="smoke.pt")), flush=True)
        return
    if run == "validate":          # judge vs the earlier blind audit ratings
        print(Judge().rate_file.remote(audit_job()), flush=True)
        return
    if run == "questions":         # candidate coherence questions on the audit images
        import json
        d = __import__("torch").load("results/sets/judge/audit.pt", weights_only=False)["cells"]["audit"]
        qs = json.load(open("results/sets/candidate_questions.json"))
        json.dump(Judge().try_questions.remote(d["jpg"], qs), open("results/sets/candidate_answers.json", "w"))
        return
    if run == "judge-memo":        # outputs and training photos of the memorization experiment (modal_memo.py)
        have, done = _existing("memo"), _existing("judge")
        jobs = [dict(kind="set" if "/seed_" in p else "ref", src=p, concepts=["cat", "dog"], dst=p)
                for p in sorted(have) if "/feat/" not in p and ("/seed_" in p or p.endswith("_photos.pt")) and f"judge/{p}" not in done]
        print(f"judge-memo: {len(jobs)} jobs", flush=True)
        if jobs:
            for r in Judge().rate_file.map(jobs, order_outputs=False):
                print(r, flush=True)
        return
    if run == "refs":
        for r in Sampler().ref.map(NEW_REFS, order_outputs=False):
            print(r, flush=True)
        return
    if run in EXP or run == "all":
        done = _existing("sets")
        jobs = [j for r in (EXP if run == "all" else [run]) for j in cell_jobs(r, not eager) if f"sets/{j['set']}/seed_{j['seed']:04d}.pt" not in done]
        fn = Sampler().cells
    elif run == "judge":
        done = _existing("judge")
        jobs = [j for j in judge_jobs() if f"judge/{j['dst']}" not in done and j["dst"].startswith(only)]
        fn = Judge().rate_file
    else:
        raise SystemExit(f"unknown run {run}")
    print(f"{run}: {len(jobs)} jobs", flush=True)
    if not jobs:
        return
    if spawn:
        fn.spawn_map(jobs)
        print("spawned")
        return
    for r in fn.map(jobs, order_outputs=False):
        print(r, flush=True)
