"""Scores the Stable Diffusion runs of sd_onset.py. CPU only, CLIP ViT-B/32 in fp32 (about 0.6 GB).

commit: for each pair, CLIP reads every prompt-switch image as prompt A or prompt B (2-way, whole image). Retention at
  switch level r is the share of seeds whose image still reads as the first prompt, averaged over both orders. r_commit
  is the Spearman-Karber mean of the commit level: retention made nonincreasing, each drop placed at the geometric
  midpoint of its two grid levels, normalised by the total drop. Bootstrap interval over seeds. r_commit_cross is the
  first 1/2 crossing, log-linear between levels, which sits at the top of a plateau at exactly 1/2. Writes
  out/sd/commit.json, which sd_onset.py --mode onset reads.
onset: for each pair and onset ratio q = r0 / r_commit, over seeds:
  change   |z - z_soft| / |z_A - z_B|, how far smoothing moves the final latent from the unsmoothed one;
  copy     min(|z - z_A|, |z - z_B|) / |z_A - z_B|, the copy ratio against the two prompt-alone samples;
  clip_amb share of images with 0.3 < p_A < 0.7 (whole image);
  hybrid   share of images whose 4 x 4 tiles of 128 px include one read as A (p_A > 0.7) and one as B (p_A < 0.3);
  both     share whose final gate map commits at least 10% of patches to each prompt.
  q_half is the ratio where the median change reaches half its value at q = 4. The exact gate's own window r_gate is the
  r where the soft trajectory has committed half its patches (|2 lambda - 1| > 0.9), median over seeds.
  Writes out/sd/onset_eval.json.

    python sd_eval.py commit
    python sd_eval.py onset
"""
import glob, json, math, os, sys
import numpy as np
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import CLIPModel, CLIPProcessor

torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "sd")
MODE = sys.argv[1]
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


def feat(o):
    """transformers 5 returns an output object whose pooler_output holds the projected features."""
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def p_first(images, pa, pb):
    """CLIP probability of prompt pa against pb for each PIL image."""
    t = proc(text=[pa, pb], return_tensors="pt", padding=True)
    tf = feat(clip.get_text_features(**t)); tf = tf / tf.norm(dim=-1, keepdim=True)
    out = []
    for k in range(0, len(images), 32):
        f = feat(clip.get_image_features(**proc(images=images[k:k + 32], return_tensors="pt")))
        f = f / f.norm(dim=-1, keepdim=True)
        out.append((clip.logit_scale.exp() * f @ tf.T).softmax(-1)[:, 0])
    return torch.cat(out).numpy()


def tiles(img, n=4):
    w = img.size[0] // n
    return [img.crop((i * w, j * w, (i + 1) * w, (j + 1) * w)) for j in range(n) for i in range(n)]


def crossing(xs, ys, level):
    """x where y first falls through level, log-linear in x (xs increasing)."""
    for (x1, y1), (x2, y2) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if y1 >= level > y2 or y1 <= level < y2:
            f = (y1 - level) / (y1 - y2)
            return math.exp(math.log(x1) + f * (math.log(x2) - math.log(x1)))
    return None


def nonincreasing(ys):
    """Pool adjacent violators: the closest nonincreasing sequence in least squares."""
    blocks = []
    for y in ys:
        blocks.append([float(y), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, n2 = blocks.pop(); v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return [v for v, n in blocks for _ in range(n)]


def spearman_karber(xs, ys):
    """Geometric mean level of the retention drop (xs increasing). None if retention falls by less than 1/2."""
    y = nonincreasing(ys); u = np.log(xs)
    drops = [y[i] - y[i + 1] for i in range(len(y) - 1)]
    if sum(drops) < 0.5:
        return None
    return float(math.exp(sum(d * (u[i] + u[i + 1]) / 2 for i, d in enumerate(drops)) / sum(drops)))


def seeds_of(nm, mode):
    return sorted(json.load(open(f))["seed"] for f in glob.glob(os.path.join(OUT, nm, mode, "s*", "done.json")))


def commit():
    res = {}
    for nm in sorted(os.listdir(OUT)):
        ss = seeds_of(nm, "switch")
        if not ss: continue
        info = [json.load(open(os.path.join(OUT, nm, "switch", f"s{s}", "done.json"))) for s in ss]
        pa, pb = info[0]["prompts"]; R = info[0]["r_grid"]
        ks = sorted({c["start"] for c in info[0]["cells"].values() if c["parent"]})
        names = ["A", "B"] + [f"{o}_k{k}" for k in ks for o in ("AtoB", "BtoA")]
        P = np.array([p_first([Image.open(os.path.join(OUT, nm, "switch", f"s{s}", c + ".png")).convert("RGB")
                               for c in names], pa, pb) for s in ss])  # seeds x cells
        col = {c: i for i, c in enumerate(names)}
        refs_ok = float(((P[:, col["A"]] > 0.5).mean() + (P[:, col["B"]] < 0.5).mean()) / 2)
        keep_ab = np.stack([P[:, col[f"AtoB_k{k}"]] > 0.5 for k in ks], 1)  # still reads as A
        keep_ba = np.stack([P[:, col[f"BtoA_k{k}"]] < 0.5 for k in ks], 1)  # still reads as B
        rs = [R[k] for k in ks][::-1]  # increasing r
        curve = lambda m: list(m.mean(0)[::-1])
        ret = curve(np.concatenate([keep_ab, keep_ba]))
        rc = spearman_karber(rs, ret)
        rng = np.random.default_rng(0); boot = []
        for _ in range(1000):
            b = rng.integers(0, len(ss), len(ss))
            v = spearman_karber(rs, curve(np.concatenate([keep_ab[b], keep_ba[b]])))
            if v: boot.append(v)
        res[nm] = dict(prompts=[pa, pb], seeds=len(ss), refs_read_right=refs_ok, r=rs, retention=ret,
                       retention_AtoB=curve(keep_ab), retention_BtoA=curve(keep_ba), r_commit=rc,
                       r_commit_cross=crossing(rs, ret, 0.5),
                       r_commit_AtoB=spearman_karber(rs, curve(keep_ab)), r_commit_BtoA=spearman_karber(rs, curve(keep_ba)),
                       ci=[float(np.percentile(boot, 5)), float(np.percentile(boot, 95))] if boot else None)
        print(f"{nm:14s} seeds {len(ss)} refs read right {refs_ok:.2f} | r_commit {rc} (A to B "
              f"{res[nm]['r_commit_AtoB']}, B to A {res[nm]['r_commit_BtoA']}) 90% {res[nm]['ci']}", flush=True)
        print("   r   ", " ".join(f"{r:5.2f}" for r in rs)); print("   ret ", " ".join(f"{v:5.2f}" for v in ret))
    json.dump(res, open(os.path.join(OUT, "commit.json"), "w"), indent=1)


def onset():
    res = {}
    for nm in sorted(os.listdir(OUT)):
        ss = seeds_of(nm, "onset")
        if not ss: continue
        rows, rgate = {}, []
        for s in ss:
            d = os.path.join(OUT, nm, "onset", f"s{s}"); ref = os.path.join(OUT, nm, "switch", f"s{s}")
            info = json.load(open(os.path.join(d, "done.json"))); pa, pb = info["prompts"]; rc = info["r_commit"]
            ld = lambda c: np.load(os.path.join(d if os.path.exists(os.path.join(d, c + ".npy")) else ref, c + ".npy")).astype(np.float32)
            zs, za, zb = ld("soft"), ld("A"), ld("B"); dab = np.linalg.norm(za - zb)
            tr = np.array(info["soft_trace"])  # r decreasing, committed share rising
            g = crossing(list(tr[::-1, 0]), list(tr[::-1, 1]), 0.5)
            if g: rgate.append(g)
            cells = ["soft"] + [c for c in info["cells"] if c.startswith(("splt_", "avg_"))]
            imgs = [Image.open(os.path.join(d, c + ".png")).convert("RGB") for c in cells]
            pw = p_first(imgs, pa, pb)
            pt = p_first([t for im in imgs for t in tiles(im)], pa, pb).reshape(len(imgs), -1)
            for j, c in enumerate(cells):
                z = ld(c)
                lam = np.load(os.path.join(d, c + "_lam.npy"))
                r = rows.setdefault(c, dict(change=[], copy=[], clip_amb=[], hybrid=[], both=[], r_eff=info["cells"][c]["r_switch"]))
                r["change"].append(float(np.linalg.norm(z - zs) / dab))
                r["copy"].append(float(min(np.linalg.norm(z - za), np.linalg.norm(z - zb)) / dab))
                r["clip_amb"].append(float(0.3 < pw[j] < 0.7))
                r["hybrid"].append(float((pt[j] > 0.7).any() and (pt[j] < 0.3).any()))
                r["both"].append(float(min((lam >= 0.95).mean(), (lam <= 0.05).mean()) >= 0.1))
        summ = {c: dict(r_eff=v["r_eff"], change=float(np.median(v["change"])), copy=float(np.median(v["copy"])),
                        clip_amb=float(np.mean(v["clip_amb"])), hybrid=float(np.mean(v["hybrid"])),
                        both=float(np.mean(v["both"]))) for c, v in rows.items()}
        out = dict(seeds=len(ss), r_commit=rc, r_gate=float(np.median(rgate)) if rgate else None, cells=summ)
        for g in ("splt", "avg"):
            qs = sorted(float(c.split("_q")[1]) for c in summ if c.startswith(g + "_"))
            if not qs: continue
            ch = [summ[f"{g}_q{q:g}"]["change"] for q in qs]
            out[f"q_half_{g}"] = crossing(qs, ch, ch[-1] / 2)
        res[nm] = out
        print(f"{nm:14s} seeds {len(ss)} r_commit {rc:.2f} r_gate {out['r_gate']} q_half {out.get('q_half_splt')} "
              f"{out.get('q_half_avg')}", flush=True)
        for c, v in summ.items():
            print(f"   {c:12s} r0 {v['r_eff'] or 0:5.2f} change {v['change']:.3f} copy {v['copy']:.3f} "
                  f"amb {v['clip_amb']:.2f} hybrid {v['hybrid']:.2f} both {v['both']:.2f}")
    json.dump(res, open(os.path.join(OUT, "onset_eval.json"), "w"), indent=1)


{"commit": commit, "onset": onset}[MODE]()
