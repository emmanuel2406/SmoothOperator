# The four-point two-scale toy (paper §4.1.1–4.1.2, Fig. 1)

The data are four points $\{-A-a, -A+a, A-a, A+a\}$: two coarse groups $2A$ apart, each a fine pair $2a$ apart.
The sampler is the EDM / VE probability-flow ODE. It uses the exact empirical denoiser above the onset $r_0$, and one
of two smoothers below it:

- **Box smoother:** averages the score over $[x-w, x+w]$ with $w = a - \kappa\sigma$. This is the smoother in the
  theory.
- **Chen's S-PL:** keeps a core of width $\kappa\sigma$ around each point and puts a linear ramp in between.

The paper's Fig. 10 (the trajectory picture at $A = 5a$) is drawn by `depth/fig1_schematic.py`.

| Script | Makes |
|---|---|
| `twoscale_gif.py` | Trajectories for a κ × onset grid, plus the GIF and the per-lane bridge fraction on 4,000 particles. `--smoother box` (default), `spl` or `gaincap`; `--A` sets the scale ratio |
| `box_vs_spl_final.py` | **Fig. 1:** the last frame for box (top) and S-PL (bottom), from the two runs above |
| `boomerang_fig.py` | The boomerang: the denoiser's prediction $D(x_t)$ against σ, and how the box smoother stops the last stage |
| `four_mode_check.py` | Numerical check of Theorem 3.1 on the four-mode mixture (`out/RESULTS.md`, `out/results.json`) |
| `four_mode_2d.py` | The same mixture laid out in a plane (`out/2d_*`) |
| `ratio_sweep.py` | How interpolation, ghosts and wrong-group samples change with $A/a$ (`out/ratio_*`) |

```bash
.venv/bin/python toy/twoscale_gif.py --smoother box --no_anim
.venv/bin/python toy/twoscale_gif.py --smoother spl --no_anim
.venv/bin/python toy/box_vs_spl_final.py          # -> toy/out/box_vs_spl_final.png
```

Everything here runs on a CPU in minutes. `out/` holds the committed trajectories (`twoscale_{box,spl}_A*/`), so
`box_vs_spl_final.py` and `boomerang_fig.py` redraw at once. `out/toy_summary/` is a short write-up of the toy, built
by `make_figs.py`.

`misc/theory/Lemma1.pdf` is the original note behind the paper's Theorem 3.1, which these checks follow.
