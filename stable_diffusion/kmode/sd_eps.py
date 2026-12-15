"""Adapters from a diffusers-style UNet to the `eps_fn(z, t) -> [B, J, *S]` interface.

Kept free of diffusers imports so the batching/index pairing is unit-testable on CPU
with a stub UNet.
"""
from __future__ import annotations

import torch


def make_mixture_eps_fn(unet, comp_emb: torch.Tensor, unet_dtype=torch.float16, chunk: int | None = None):
    """All J components for every sample: row b*J + j pairs z_b with caption c_j.

    comp_emb: [J, L, D] text embeddings (guidance scale 1: no uncond branch).
    chunk: optional max UNet batch size (B*J rows are split into chunks).
    """
    J = comp_emb.shape[0]
    emb_cache: dict[int, torch.Tensor] = {}

    def eps_fn(z: torch.Tensor, t: int) -> torch.Tensor:
        B = z.shape[0]
        if B not in emb_cache:
            emb_cache[B] = comp_emb.to(z.device, unet_dtype).repeat(B, 1, 1)      # [B*J, L, D]
        emb = emb_cache[B]
        z_rep = z.repeat_interleave(J, dim=0).to(unet_dtype)                       # [B*J, *S]
        out = _run(unet, z_rep, t, emb, chunk)
        return out.float().view(B, J, *z.shape[1:])

    return eps_fn


def make_per_sample_eps_fn(unet, sample_emb: torch.Tensor, unet_dtype=torch.float16, chunk: int | None = None):
    """Label-first: one caption per sample. sample_emb: [B, L, D]. Returns [B, 1, *S]."""
    def eps_fn(z: torch.Tensor, t: int) -> torch.Tensor:
        emb = sample_emb.to(z.device, unet_dtype)
        out = _run(unet, z.to(unet_dtype), t, emb, chunk)
        return out.float()[:, None]
    return eps_fn


def _run(unet, x, t, emb, chunk):
    tt = torch.full((x.shape[0],), int(t), device=x.device, dtype=torch.long)
    if chunk is None or x.shape[0] <= chunk:
        return unet(x, tt, encoder_hidden_states=emb).sample
    outs = [unet(x[i:i + chunk], tt[i:i + chunk], encoder_hidden_states=emb[i:i + chunk]).sample
            for i in range(0, x.shape[0], chunk)]
    return torch.cat(outs, 0)


def make_unet_classifier_eval(unet, null_emb: torch.Tensor, mid_out, head, classes=(0, 1),
                              unet_dtype=torch.float16, grad_scale: float = 256.0):
    """eval_fn for kmode.content_modes: one null-prompt UNet forward with grad on z.

    mid_out(): returns the mid-block output captured (with grad) by a forward hook, [B, C, h, w].
    head.log_posterior(features, t) -> log q(k | z_t, t) over all classes (fp32).
    Returns eps_null [B, *S], grad_z log q_j [B, J, *S] (j in classes), log q [B, K].
    The gradient only traverses the down and mid blocks. fp16 backward is loss-scaled; a
    non-finite gradient is recomputed with a smaller scale.
    """
    classes = list(classes)

    def eval_fn(z: torch.Tensor, t: int):
        B = z.shape[0]
        tt = torch.full((B,), int(t), device=z.device, dtype=torch.long)
        emb = null_emb.to(z.device, unet_dtype).expand(B, -1, -1)
        with torch.enable_grad():
            x = z.detach().float().requires_grad_(True)
            eps0 = unet(x.to(unet_dtype), tt, encoder_hidden_states=emb).sample
            f = mid_out().float().mean(dim=(2, 3))
            lq = head.log_posterior(f, tt)
            scale = grad_scale
            for attempt in range(3):
                grads = []
                for n, j in enumerate(classes):
                    (g,) = torch.autograd.grad(lq[:, j].sum() * scale, x, retain_graph=True)
                    grads.append(g / scale)
                G = torch.stack(grads, 1)
                if torch.isfinite(G).all():
                    break
                scale /= 64.0
        return eps0.detach().float(), G.detach(), lq.detach()

    return eval_fn
