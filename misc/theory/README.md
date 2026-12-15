# Theory (paper §3 and App. A–E)

The paper proves three things:

- **Interpolation (Theorem 3.1).** A box-smoothed score flow, switched on inside a window of onset scales, keeps a
  positive probability of ending inside the gap between two fine components of a coarse class.
- **Coarse preservation (Theorem A.2).** The same flow loses arbitrarily little coarse-class mass, given enough
  separation.
- **Depth (Theorem 3.2).** An alternating schedule of exact transport and box smoothing passes one trajectory through
  a gap at every level of a $K$-level binary hierarchy.

| File | What it is |
|---|---|
| `final_theory_report.pdf` | The team's full theory report: the long-form version of §3 and the appendices |
| `Lemma1.pdf` | The original two-scale note that became Theorem 3.1; `toy/` checks it numerically |

## Numerical checks

The checks of these statements live next to the experiments that use them, in `depth/`.

| Where | What it checks |
|---|---|
| `toy/four_mode_check.py`, `toy/four_mode_2d.py`, `toy/ratio_sweep.py` | Theorem 3.1 on the four-component mixture: every bound computed by quadrature through the monotone flow map, and how the picture changes with $A/a$ ([`toy/out/RESULTS.md`](../../toy/out/RESULTS.md)) |
| `depth/audit_1210/verify_theory_a/` | Theorem 3.1, Theorem A.2, Theorem 3.2 and Lemma 3.3. `cert.py` checks App. C's numerical witness: $(\alpha,\beta,\beta_g) = (0.30, 0.95, 0.97)$, $(T,B,N) = (1.20, 1.00, 0.15)$, $c = 100$, $m = 1000$, giving $p_0 \approx 0.0756$ and $\Lambda \approx 6.86$ |
| `depth/audit_1210/verify_theory_b/`, `verify_theory_c/` | Referee checks of the theory report's later theorems and propositions (by number in that report), by Monte Carlo and direct evaluation |
| `depth/theory/` | Critical-window and onset-rule checks on hierarchies, FashionMNIST, MNIST and KMNIST (`cw_*.py`, `p3_*` to `p6_*`), with their logs |
| `depth/team_theory_check.py`, `depth/theory_ext_check.py`, `depth/theory_ext2_check.py` | Checks of the team theory report's statements and of `depth/history/THEORY_extension.md` |
| `depth/theory_*.py` (others) | Small exploratory experiments: onset timing, trees, tilted gaps, SDE vs ODE, learned smoothers |

All checks are numpy/scipy, plus torch for the dataset ones, and run on a CPU. The scripts under `depth/audit_1210/`
are standalone referee checks: each prints its numbers and asserts the stated inequalities.
