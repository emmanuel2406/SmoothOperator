"""Prompt-free modes defined by image content (paper, "Modes defined by image content").

With an unconditional score eps_null = -sbar grad log p_t(z) and a noisy classifier
q(k | z_t, t) over classes k (the modes plus a complement class "other"), Bayes' rule gives
the exact component scores at guidance scale 1:

    eps_j(z, t) = eps_null(z, t) - sbar_t * grad_z log q(j | z, t)          (j a mode)

and the mode posterior for mode proportions lambda (instead of the classifier's priors pi):

    gamma_j = softmax_j( log q_j - log pi_j + log lambda_j ),   j over the modes only.

The complement class is never sampled (its mixing weight is 0); it is needed so that
q(j | z) is the posterior over everything the unconditional model generates, which is what
makes eps_j the score of p_t(z | j) rather than of p_t(z) tilted by q(j | z, A).
"""
from __future__ import annotations

from typing import Callable, Sequence

import torch

# eval_fn(z, t) -> (eps_null [B, *S], grad_log_q [B, J, *S] for the mode classes, log_q [B, K])
EvalFn = Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def mode_log_weights(log_q: torch.Tensor, log_pi: torch.Tensor, log_lambda: torch.Tensor,
                     classes: Sequence[int]) -> torch.Tensor:
    c = list(classes)
    lg = log_q[:, c] - log_pi.to(log_q)[c] + log_lambda.to(log_q)
    return lg - lg.logsumexp(dim=1, keepdim=True)


def make_content_eps_fn(eval_fn: EvalFn, abar: torch.Tensor, log_pi: torch.Tensor,
                        log_lambda: torch.Tensor, classes: Sequence[int]):
    """Returns (eps_fn, log_weight_fn, state) for `mixture_sample(..., weights="fn")`.

    eps_fn(z, t) -> [B, J, *S] component predictions; log_weight_fn(z, t) returns the mode
    posterior computed in the same call (it must be called after eps_fn at the same (z, t),
    which is what mixture_sample does). state["log_q"] holds the last full classifier output.
    """
    state: dict = {}

    def eps_fn(z: torch.Tensor, t: int) -> torch.Tensor:
        eps0, glq, lq = eval_fn(z, t)
        sbar = (1 - abar[t]).sqrt().to(z.device, z.dtype)
        state["log_q"] = lq.detach()
        state["log_gamma"] = mode_log_weights(lq.detach(), log_pi, log_lambda, classes)
        state["t"] = t
        return eps0.to(z.dtype)[:, None] - sbar * glq.to(z.dtype)

    def log_weight_fn(z: torch.Tensor, t: int) -> torch.Tensor:
        assert state.get("t") == t, "log_weight_fn must follow eps_fn at the same step"
        return state["log_gamma"].to(z.dtype)

    return eps_fn, log_weight_fn, state


def gmm_classifier_eval(G, classes: Sequence[int]) -> EvalFn:
    """Exact analytic version for a DiagGMM whose components are the classes (incl. "other")."""
    c = list(classes)

    def eval_fn(z: torch.Tensor, t: int):
        eps0 = G.eps_mixture_autograd(z, t)
        with torch.enable_grad():
            zz = z.detach().clone().requires_grad_(True)
            lq = G.log_gamma(zz, t)
            grads = [torch.autograd.grad(lq[:, j].sum(), zz, retain_graph=True)[0] for j in c]
        return eps0, torch.stack(grads, 1), lq.detach()

    return eval_fn
