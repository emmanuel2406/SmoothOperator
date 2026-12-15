"""Content labels for prompt-free modes (CLIP zero-shot, used only to label/evaluate images).

Classes: 0 = cat, 1 = dog, 2 = other (complement; never a sampled mode).
An image is "cat" if the CLIP probability mass on the cat prompts is >= 0.5 (any style),
"dog" likewise, otherwise "other". Non-cat/dog animals are explicit negatives so that a fox
or a rabbit is not counted as a cat.
"""
from __future__ import annotations

import torch

CAT_PROMPTS = ["a photo of a cat", "a drawing of a cat", "a painting of a cat"]
DOG_PROMPTS = ["a photo of a dog", "a drawing of a dog", "a painting of a dog"]
OTHER_PROMPTS = ["a photo of a person", "a photo of an object", "a photo of a landscape", "a photo of text",
                 "an abstract pattern", "a photo of food", "a photo of a room", "a photo of a bird",
                 "a photo of a horse", "a photo of a wild animal", "a photo of a fox", "a photo of a rabbit",
                 "a photo of a vehicle", "a photo of a building", "a painting", "a photo of a plant",
                 "a photo of a cow", "a photo of a bear"]
LABEL_PROMPTS = CAT_PROMPTS + DOG_PROMPTS + OTHER_PROMPTS
QUALITY_PROMPTS = ["a high-quality photo", "a blurry image", "a distorted, glitchy image", "a noisy image"]
ALL_PROMPTS = LABEL_PROMPTS + QUALITY_PROMPTS
N_LABEL = len(LABEL_PROMPTS)
CLASS_NAMES = ["cat", "dog", "other"]


def group_probs(logits: torch.Tensor) -> torch.Tensor:
    """[B, len(ALL_PROMPTS)] CLIP logits (100 * cos) -> [B, 3] probabilities of cat/dog/other."""
    p = logits[:, :N_LABEL].float().softmax(1)
    nc, nd = len(CAT_PROMPTS), len(DOG_PROMPTS)
    return torch.stack([p[:, :nc].sum(1), p[:, nc:nc + nd].sum(1), p[:, nc + nd:].sum(1)], 1)


def labels_from_logits(logits: torch.Tensor) -> torch.Tensor:
    g = group_probs(logits)
    y = torch.full((g.shape[0],), 2, dtype=torch.long)
    y[g[:, 0] >= 0.5] = 0
    y[g[:, 1] >= 0.5] = 1
    return y


def quality_prob(logits: torch.Tensor) -> torch.Tensor:
    """P("a high-quality photo") against the degradation prompts."""
    return logits[:, N_LABEL:].float().softmax(1)[:, 0]
