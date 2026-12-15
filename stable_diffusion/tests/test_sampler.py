import types

import torch

from kmode.gmm import DiagGMM
from kmode.sampler import mixture_sample, sd_alphas_cumprod, single_sample, trailing_timesteps
from kmode.sd_eps import make_mixture_eps_fn, make_per_sample_eps_fn

ABAR = sd_alphas_cumprod()


def gmm(d=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.randn(2, d, generator=g, dtype=torch.float64) * 1.5
    s2 = torch.tensor([[0.3], [0.6]], dtype=torch.float64).expand(2, d)
    return DiagGMM(m, s2, torch.tensor([0.3, 0.7]), ABAR)


def test_schedule_and_timesteps():
    assert trailing_timesteps(1000) == list(range(999, -1, -1))
    ts = trailing_timesteps(250)
    assert len(ts) == 250 and ts[0] == 999 and ts[-1] == 3
    assert abs(ABAR[-1].item() - 4.7e-3) < 2e-4


def test_theorem1_mixture_score():
    for d in (2, 64):
        G = gmm(d)
        z = torch.randn(128, d, dtype=torch.float64) * 2
        for t in (0, 100, 500, 999):
            lhs = G.eps_mixture_autograd(z, t)
            rhs = (G.log_gamma(z, t).exp()[..., None] * G.eps_components(z, t)).sum(1)
            assert (lhs - rhs).abs().max() < 1e-10


def test_exact_posterior_is_pathwise_equal_to_mixture_score_sampler():
    G = gmm(2)
    ts = trailing_timesteps(100)
    z = torch.randn(64, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    noises = [torch.randn(64, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(100 + i))
              for i in range(len(ts) - 1)]
    a = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, weights="fn",
                       log_weight_fn=G.log_gamma, noises=noises).z0
    b = single_sample(G.eps_mixture_autograd, ABAR, ts, z, noises=noises)
    assert (a - b).abs().max() < 1e-9


def test_bayes_weights_normalised_and_converge():
    G = gmm(2)
    errs = {}
    for n in (50, 1000):
        ts = trailing_timesteps(n)
        gen = torch.Generator().manual_seed(2)
        z = torch.randn(256, 2, dtype=torch.float64, generator=gen)
        init = G.log_gamma(z, ts[0])
        lt = []
        def eps_fn(zz, t, _lt=lt):
            _lt.append(G.log_gamma(zz, t).exp())
            return G.eps_components(zz, t)
        r = mixture_sample(eps_fn, ABAR, ts, z, G.log_lambda, generator=gen, init_log_weights=init)
        assert torch.allclose(r.traces.sum(-1), torch.ones_like(r.traces.sum(-1)), atol=1e-5)
        exact = torch.stack(lt).float()
        errs[n] = (r.traces - exact).abs().mean().item()
    assert errs[1000] < errs[50]
    assert errs[1000] < 0.01


def test_sd_eps_fn_index_pairing():
    J, B, L, D = 3, 4, 5, 6
    emb = torch.arange(J, dtype=torch.float32)[:, None, None].expand(J, L, D).clone()

    def unet(x, tt, encoder_hidden_states):
        # output = sample + 1000 * caption id, broadcast over latent dims
        cid = encoder_hidden_states[:, 0, 0].view(-1, 1, 1, 1)
        return types.SimpleNamespace(sample=x + 1000 * cid)

    z = torch.arange(B, dtype=torch.float32).view(B, 1, 1, 1).expand(B, 4, 2, 2).clone()
    for chunk in (None, 5):
        out = make_mixture_eps_fn(unet, emb, unet_dtype=torch.float32, chunk=chunk)(z, 10)
        assert out.shape == (B, J, 4, 2, 2)
        for b in range(B):
            for j in range(J):
                assert torch.all(out[b, j] == b + 1000 * j)
    per = make_per_sample_eps_fn(unet, emb[[2, 0, 1, 2]], unet_dtype=torch.float32)(z, 10)
    assert per.shape == (B, 1, 4, 2, 2)
    assert [per[b, 0, 0, 0, 0].item() for b in range(B)] == [2000, 1, 1002, 2003]


def test_last_step_deterministic_given_noise():
    G = gmm(2)
    ts = trailing_timesteps(20)
    z = torch.randn(8, 2, dtype=torch.float64)
    r1 = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, generator=torch.Generator().manual_seed(5))
    r2 = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, generator=torch.Generator().manual_seed(5))
    assert torch.equal(r1.z0, r2.z0)


def test_ddim_matches_gmm_mean():
    from kmode.sampler import ddim_sample
    G = gmm(2)
    ts = trailing_timesteps(200)
    # start from the true p_{A,T} (SD's terminal SNR is nonzero; N(0,I) would bias the modes)
    d0, _ = G.sample_data(4000, torch.Generator().manual_seed(5))
    a = ABAR[ts[0]]
    z = a.sqrt() * d0 + (1 - a).sqrt() * torch.randn(4000, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    x = ddim_sample(G.eps_mixture_autograd, ABAR, ts, z)
    data, _ = G.sample_data(4000, torch.Generator().manual_seed(4))
    assert (x.mean(0) - data.mean(0)).abs().max() < 0.1


def test_classifier_trains_on_cpu():
    from kmode.classifier import train_classifier
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 2, (64,), generator=g)
    z0 = torch.randn(64, 4, 64, 64, generator=g) * 0.5 + (2 * y - 1).float().view(-1, 1, 1, 1)
    model, rep = train_classifier(z0, y, sd_alphas_cumprod(dtype=torch.float32), steps=30, batch=16,
                                  device="cpu", log=lambda *_: None)
    lp = model.log_posterior(z0[:5], 10)
    assert lp.shape == (5, 2) and torch.allclose(lp.exp().sum(1), torch.ones(5), atol=1e-5)
    assert len(rep["bins"]) == model.n_time_bins


# ------------------------------------------------------------------ score smoothing / content modes
from kmode.content_modes import gmm_classifier_eval, make_content_eps_fn  # noqa: E402
from kmode.sampler import tempered  # noqa: E402
from kmode.sd_eps import make_unet_classifier_eval  # noqa: E402
from kmode.smoothing import run_branch, run_trunk, seed_stream, t_on_indices  # noqa: E402


def gmm3(d=2, seed=0):
    """cat, dog, other (other is the rare-mode complement and is never sampled)."""
    g = torch.Generator().manual_seed(seed)
    m = torch.randn(3, d, generator=g, dtype=torch.float64) * 1.5
    s2 = torch.tensor([[0.2], [0.4], [1.0]], dtype=torch.float64).expand(3, d)
    return DiagGMM(m, s2, torch.tensor([0.1, 0.15, 0.75]), ABAR)


def test_content_mode_components_are_exact():
    G = gmm3(4)
    log_pi = G.log_lambda
    lam = torch.tensor([0.5, 0.5], dtype=torch.float64).log()
    eps_fn, lwf, _ = make_content_eps_fn(gmm_classifier_eval(G, (0, 1)), ABAR, log_pi, lam, (0, 1))
    z = torch.randn(64, 4, dtype=torch.float64) * 2
    for t in (0, 200, 600, 999):
        eps = eps_fn(z, t)
        assert (eps - G.eps_components(z, t)[:, :2]).abs().max() < 1e-9
        # with lambda = pi restricted to the modes, sum_j gamma_j eps_j = eps_null - sbar grad log P(A|z)
        lam_pi = log_pi[:2] - log_pi[:2].logsumexp(0)
        e2, lw2, _ = make_content_eps_fn(gmm_classifier_eval(G, (0, 1)), ABAR, log_pi, lam_pi, (0, 1))
        comp = e2(z, t)
        mix = (lw2(z, t).exp()[..., None] * comp).sum(1)
        with torch.enable_grad():
            zz = z.clone().requires_grad_(True)
            logPA = G.log_gamma(zz, t)[:, :2].logsumexp(1).sum()
            (gA,) = torch.autograd.grad(logPA, zz)
        ref = G.eps_mixture_autograd(z, t) - (1 - ABAR[t]).sqrt() * gA
        assert (mix - ref).abs().max() < 1e-9


def test_tempered_limits():
    lam = torch.tensor([0.3, 0.7], dtype=torch.float64).log()
    lw = torch.randn(10, 2, dtype=torch.float64).log_softmax(1)
    assert (tempered(1.0, lam)(lw) - lw).abs().max() < 1e-12
    assert (tempered(float("inf"), lam)(lw) - lam.expand(10, 2)).abs().max() < 1e-12
    G = gmm(2)
    ts = trailing_timesteps(50)
    z, noises = seed_stream(3, (32, 2), len(ts), dtype=torch.float64)
    a = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, weights="fn", log_weight_fn=G.log_gamma,
                       noises=noises, weight_transform=tempered(float("inf"), G.log_lambda)).z0
    b = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, weights="fixed", noises=noises).z0
    assert (a - b).abs().max() < 1e-12


def test_branch_with_tau1_reproduces_trunk():
    G = gmm3(3)
    lam = torch.tensor([0.5, 0.5], dtype=torch.float64).log()
    eps_fn, lwf, _ = make_content_eps_fn(gmm_classifier_eval(G, (0, 1)), ABAR, G.log_lambda, lam, (0, 1))
    ts = trailing_timesteps(100)
    idx = t_on_indices(ts, [999, 500, 100])
    assert [ts[i] for i in idx] == [999, 499, 99]
    z, noises = seed_stream(7, (16, 3), len(ts), dtype=torch.float64)
    tr = run_trunk(eps_fn, ABAR, ts, z, noises, lam, idx, weights="fn", log_weight_fn=lwf)
    for i in idx:
        br = run_branch(eps_fn, ABAR, ts, tr, noises, lam, i, 1.0, weights="fn", log_weight_fn=lwf)
        assert (br.z0 - tr.z0).abs().max() < 1e-10
        assert (br.post_log_traces[-1] - tr.post_log_traces[-1]).abs().max() < 1e-8
    # caption-style Bayes weights (fallback path)
    G2 = gmm(2)
    z, noises = seed_stream(8, (16, 2), len(ts), dtype=torch.float64)
    tr = run_trunk(G2.eps_components, ABAR, ts, z, noises, G2.log_lambda, idx, weights="bayes")
    br = run_branch(G2.eps_components, ABAR, ts, tr, noises, G2.log_lambda, idx[1], 1.0, weights="bayes")
    assert (br.z0 - tr.z0).abs().max() < 1e-10
    br8 = run_branch(G2.eps_components, ABAR, ts, tr, noises, G2.log_lambda, idx[1], 8.0, weights="bayes")
    assert (br8.z0 - tr.z0).abs().max() > 1e-6


def test_unet_classifier_eval_per_sample():
    """Gradient path through a stub UNet + hook + head keeps samples independent."""
    torch.manual_seed(0)
    W = torch.randn(4, 4)
    Hw = torch.randn(4, 3)
    store = {}

    class StubUNet:
        def __call__(self, x, t, encoder_hidden_states):
            mid = torch.tanh(torch.einsum("bchw,cd->bdhw", x, W))
            store["mid"] = mid
            return types.SimpleNamespace(sample=x * 2 + mid)

    class Head:
        def log_posterior(self, f, t):
            return (f @ Hw).log_softmax(1)

    ev = make_unet_classifier_eval(StubUNet(), torch.zeros(1, 2, 3), lambda: store["mid"], Head(),
                                   classes=(0, 1), unet_dtype=torch.float32)
    z = torch.randn(3, 4, 5, 5)
    e, g, lq = ev(z, 10)
    assert g.shape == (3, 2, 4, 5, 5) and lq.shape == (3, 3)
    for b in range(3):
        e1, g1, lq1 = ev(z[b:b + 1], 10)
        assert (g1[0] - g[b]).abs().max() < 1e-5 and (e1[0] - e[b]).abs().max() < 1e-6
    # check against autograd directly
    with torch.enable_grad():
        zz = z.clone().requires_grad_(True)
        StubUNet()(zz, None, None)
        l0 = Head().log_posterior(store["mid"].mean(dim=(2, 3)), None)[:, 0].sum()
        (gr,) = torch.autograd.grad(l0, zz)
    assert (gr - g[:, 0]).abs().max() < 1e-5


# ---------------------------------------------------------------- k > 2 modes and smoothing windows
def gmm_k(k, d=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = torch.randn(k, d, generator=g, dtype=torch.float64) * 1.5
    s2 = torch.linspace(0.3, 0.6, k, dtype=torch.float64)[:, None].expand(k, d)
    return DiagGMM(m, s2, torch.ones(k), ABAR)


def test_k_modes_bayes_weights_and_proportions():
    """k = 3, 4: tracked weights match the exact posterior, and modes come out with proportions 1/k."""
    for k in (3, 4):
        G = gmm_k(k)
        ts = trailing_timesteps(1000)
        gen = torch.Generator().manual_seed(2)
        z = torch.randn(2048, 3, dtype=torch.float64, generator=gen)
        exact = []
        def eps_fn(zz, t):
            exact.append(G.log_gamma(zz, t).exp())
            return G.eps_components(zz, t)
        r = mixture_sample(eps_fn, ABAR, ts, z, G.log_lambda, generator=gen, init_log_weights=G.log_gamma(z, ts[0]))
        assert (r.traces - torch.stack(exact).float()).abs().mean() < 0.01
        r = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, generator=gen)   # lambda init, as for SD
        data, _ = G.sample_data(20000, torch.Generator().manual_seed(3))
        ref = G.log_gamma(data, 0).exp().mean(0)                 # soft mode proportions of exact samples
        got = G.log_gamma(r.z0, 0).exp().mean(0)
        assert (ref - got).abs().max() < 0.05


def test_k_modes_smoothing_limits():
    from kmode.sampler import tempered
    for k in (3, 4):
        lam = torch.full((k,), 1.0 / k, dtype=torch.float64).log()
        lw = (5 * torch.randn(10, k, dtype=torch.float64)).log_softmax(1)
        assert torch.allclose(tempered(float("inf"), lam)(lw).exp(), torch.full((10, k), 1.0 / k, dtype=torch.float64))
        assert (tempered(1.0, lam)(lw) - lw).abs().max() == 0
        w = [tempered(t, lam)(lw).exp().max(1).values for t in (1.0, 2.0, 8.0, 32.0)]
        assert all((a >= b).all() for a, b in zip(w, w[1:]))     # more smoothing -> flatter weights
        assert (tempered(8.0, lam)(lw).argmax(1) == lw.argmax(1)).all()


def test_run_cells_windows_match_direct_schedule():
    """A release run resumed from the smoothed prefix equals sampling with tau(t) = tau if t > t_off else 1."""
    from kmode.smoothing import cell_key, run_cells
    for k in (2, 3, 4):
        G = gmm_k(k)
        ts = trailing_timesteps(100)
        z, noises = seed_stream(5, (16, 3), len(ts), dtype=torch.float64)
        tr, cells = run_cells(G.eps_components, ABAR, ts, z, noises, G.log_lambda, ["8", "inf"],
                              {"8": [600, 300], "inf": [500]}, {"inf": [700]}, control=True)
        assert set(cells) == {"999|8|0", "999|8|600", "999|8|300", "999|inf|0", "999|inf|500", "700|inf|0", "999|1|0"}
        assert (cells["999|1|0"].z0 - tr.z0).abs().max() == 0
        for tau_s, t_on, t_off in (("8", 999, 600), ("8", 999, 300), ("inf", 999, 500), ("inf", 700, 0)):
            sched = lambda t, a=float(tau_s), hi=t_on, lo=t_off: a if hi >= t > lo else 1.0   # noqa: E731
            d = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, noises=noises,
                               weight_transform=tempered(sched, G.log_lambda), track_bayes=True)
            assert (d.z0 - cells[cell_key(t_on, tau_s, t_off)].z0).abs().max() < 1e-9
