# Experiment A: what a whole-example smoother can reach

Item 2 of the merged plan (`history/REFRAME_3_alignment.md`, Section 7). It replaces "try more smoothers" with a proof.
Written 2026-12-09, revised the same day after an independent review and on 2026-12-10 after a second (Section 7).
**Not yet checked by the theory report's author**; Section 6 lists what to check first.

**In plain words.** A smoother that blends whole training examples always outputs a weighted average of training
examples. Each feature of the output, large or small, moves by the share of its gap equal to the weight, averaged
over the run, on the examples that differ from the start in that feature (up to the leftover noise and a small
pull back to the start, Section 2). So the only way to move a small feature and leave a large one alone is to put
weight on *partners*: examples that match the start on every large feature. Without partners, moving a small
feature by some distance moves a large one by more, as long as the heaviest example that is not a partner carries
more than $a/A$ of the weight on such examples, or they differ from the start in more than $a/A$ of the large
features on average. That condition is measured, not proved: it held in every sample that moved on the two
random lists where weights were tracked for starts without a partner (Section 5). What the output *looks like*
is a weaker statement, because in the test data one
coordinate carries a large and a small feature at once. Section 4 gives the exact size of that gap.

Terms are those of `history/REFRAME_1_frame.md`: kept split (size $A$), target split (size $a$), sibling (a list point
that agrees with the start on every kept split), cell (one pattern of kept signs).

## 1. Setting

- **List.** Points $y_1, \dots, y_N \in \mathbb{R}^d$.
- **Sampler.** With $t = r^2$ the noise level, $\mathrm{d}x/\mathrm{d}t = (x - D_t(x))/(2t)$, run from $r_0$ down
  to $r_\text{end}$. The start is $x(r_0) = y^0 + r_0 z$, with $y^0$ a list point and $z$ standard normal.
- **Whole-example smoother.** Any denoiser of the form
  $$D_t(x) = \sum_n w_n(x, t)\, y_n, \qquad w_n \ge 0, \quad \sum_n w_n = 1 .$$
  The weights may depend on anything. The exact list score, nearest-pair blending (which falls back to the exact
  score where its gap is unresolved) and a plain average of the exact score over a neighbourhood centred on $x$
  all have this form. The centring is needed: averaging over offsets $u$ gives
  $\tilde D(x) = \mathbb{E}_u D(x + u) - \mathbb{E}\,u$, an average of list points only if $\mathbb{E}\,u = 0$.
- **Data.** Each coordinate $i$ of a list point is $y_{n,i} = A\,\sigma_{n,i} + a\,\tau_{n,i}$ with signs
  $\sigma, \tau = \pm 1$. So a coordinate carries one kept split and one target split. $k$ is the number of
  coordinates. The start has signs $\sigma^0, \tau^0$. For list point $n$, $d^A_n$ and $d^a_n$ count the kept and
  target signs in which it differs from the start. $d^A_n = 0$ means $n$ is a sibling (or the start itself).

## 2. Outputs are averages

**Lemma 1.** Along any path of the sampler,
$$x(r_1) = \frac{r_1}{r_0}\,x(r_0) + \Bigl(1 - \frac{r_1}{r_0}\Bigr)\sum_n \bar w_n\, y_n, \qquad \bar w_n \ge 0, \quad \sum_n \bar w_n = 1 .$$

*Proof.* In terms of $r$ the sampler is $\mathrm{d}x/\mathrm{d}r = (x - D)/r$, so
$\frac{\mathrm{d}}{\mathrm{d}r}\bigl(x/r\bigr) = -D/r^2$. Integrating from $r_1$ to $r_0$ gives
$x(r_1)/r_1 - x(r_0)/r_0 = \int_{r_1}^{r_0} D\, r^{-2}\,\mathrm{d}r$. Since
$\int_{r_1}^{r_0} r^{-2}\,\mathrm{d}r = 1/r_1 - 1/r_0$, the measure $\nu(\mathrm{d}r) \propto r^{-2}\,\mathrm{d}r$
on $[r_1, r_0]$ is a probability measure, and the claim holds with
$\bar w_n = \int w_n(x(r), r^2)\,\nu(\mathrm{d}r)$. $\qquad\blacksquare$

**The integrators satisfy it exactly.** Nearest-pair weights jump where the pair changes, so the continuous
equation need not have a classical solution. The statement used from here on is the discrete one, which needs no
such solution. With $\rho = r_\text{next}/r < 1$:

- Euler: $x \leftarrow \rho\,x + (1 - \rho)\,D(x)$.
- Heun as coded in `simulator.integrate` (a step in $r$ on a geometric grid), with
  $\tilde x = \rho\,x + (1-\rho)\,D(x)$:
  $$x \leftarrow \rho\,x + \frac{(1-\rho)(2\rho - 1)}{2\rho}\,D(x) + \frac{1-\rho}{2\rho}\,D(\tilde x).$$
  The three weights sum to 1 and are non-negative for $\rho \ge 1/2$. The runs use $\rho \ge e^{-0.01}$. Checked
  numerically against the code to $10^{-15}$.

By induction over steps, each run's output is a weighted average of list points plus a remainder:
$$x(r_\text{end}) = \bar y + \frac{r_\text{end}}{r_0}\,(y^0 - \bar y) + r_\text{end}\,z, \qquad \bar y = \sum_n \bar w_n y_n .$$
So the output's movement is $(1 - r_\text{end}/r_0)$ times the movement of $\bar y$, plus noise $r_\text{end} z$.
With $r_\text{end} = 0.01$ the noise is about $0.01$ per coordinate, and the factor is at least $0.93$ on the
onsets used.

## 3. Each split moves by the weight that disagrees there

Define, for each coordinate,
$$\epsilon_i = \sum_n \bar w_n\,\mathbb{1}[\sigma_{n,i} \ne \sigma^0_i], \qquad
\theta_i = \sum_n \bar w_n\,\mathbb{1}[\tau_{n,i} \ne \tau^0_i].$$
$\epsilon_i$ is the share of its gap that kept split $i$ has moved; $\theta_i$ the same for target split $i$.

**Lemma 2.** $\bar y_i = A\,\sigma^0_i\,(1 - 2\epsilon_i) + a\,\tau^0_i\,(1 - 2\theta_i)$, and
$$\sum_i \epsilon_i = \sum_n \bar w_n\, d^A_n, \qquad \sum_i \theta_i = \sum_n \bar w_n\, d^a_n .$$

*Proof.* $\sum_n \bar w_n \sigma_{n,i} = \sigma^0_i (1 - \epsilon_i) - \sigma^0_i \epsilon_i$, and the same for
$\tau$. The sums follow by exchanging the order of summation. $\qquad\blacksquare$

Let $W_\text{non} = \sum_{n:\, d^A_n \ge 1} \bar w_n$ be the weight on non-siblings and $W_\text{sib}$ the weight
on siblings other than the start.

**Theorem (weights).**

1. *Means.* With $\varrho = \max_{n:\, d^A_n \ge 1} d^a_n / d^A_n$,
   $$\frac{1}{k}\sum_i \theta_i \;\le\; W_\text{sib}\,\max_{\text{siblings}} \frac{d^a_n}{k} \;+\; \varrho\,\frac{1}{k}\sum_i \epsilon_i .$$
2. *Largest movements.* Among the non-siblings, let $\mu = \max_{n:\, d^A_n \ge 1} \bar w_n / W_\text{non}$ be the share of their
   weight that sits on the heaviest one, and $\bar d^A = \sum_n \bar w_n d^A_n / W_\text{non}$ the weighted mean
   number of kept signs in which they differ from the start. If $W_\text{sib} = 0$ then
   $$\max_i \theta_i \;\le\; W_\text{non}, \qquad
   \max_i \epsilon_i \;\ge\; W_\text{non}\cdot\max\!\Bigl(\mu,\ \frac{\bar d^A}{k}\Bigr).$$
   If $M$ non-siblings carry weight then $\mu \ge 1/M$, and $\bar d^A \ge d^A_{\min}$, the fewest kept signs in
   which any non-sibling of the list differs from the start.

*Proof.* (1) Split $\sum_n \bar w_n d^a_n$ into siblings and non-siblings and use $d^a_n \le \varrho\, d^A_n$ on
the second part. (2) With no weight on siblings, every $\theta_i$ is a sum of weights of non-siblings, so it is
at most $W_\text{non}$. For the lower bound, $\sum_i \epsilon_i = W_\text{non}\, \bar d^A$ by Lemma 2, and the
largest term is at least the mean. Also the heaviest non-sibling has weight $\mu W_\text{non}$ and differs in some
kept sign $j$, so $\epsilon_j \ge \mu W_\text{non}$. $\qquad\blacksquare$

**Corollary 1 (no target movement without kept movement).** Suppose no sibling carries weight, and either
$\mu > a/A$ or $\bar d^A/k > a/A$. Then for every $\delta > 0$: if some target split has moved a distance of at
least $\delta$, some kept split has moved a distance of more than $\delta$.

*Proof.* A target split that moved by $\delta$ has $2a\,\theta_i \ge \delta$, so $W_\text{non} \ge \delta/2a$. By
the theorem some kept split has moved $2A\,\epsilon_j \ge (A/a)\,\delta\,\max(\mu,\ \bar d^A/k) > \delta$.
$\qquad\blacksquare$

"Moved" here means the movement of the average $\bar y$; Section 2 gives the output's movement in terms of it.

"No sibling carries weight" holds exactly for a start that has no sibling in the list. For a start that has one,
any step that uses the exact score gives the sibling some weight. The same argument then gives the weaker
$W_\text{non} \ge \delta/2a - W_\text{sib}$, because $\theta_i \le W_\text{non} + W_\text{sib}$.

For nearest-pair blending whose pair never changes, which never falls back to the exact score, and whose pair is
the start and one non-sibling partner, $\mu = 1$: with weight $\beta$ on the partner, every kept split in which
the partner differs moves $2A\beta$ and every target split in which it differs moves $2a\beta$. Kept movement is
exactly $A/a$ times target movement. If the pair is two other examples, with weights $\lambda$ and $1 - \lambda$,
then $\mu = \max(\lambda, 1 - \lambda) \ge 1/2$ and the largest kept movement is at least $A/2a$ times the largest
target movement. The smallest ratios measured in Section 5, $5.0$ at $A = 10$ and $1.5$ at $A = 3$, sit at that
bound.

Why the premise is a share of weight and not a count: any step that uses the exact score gives every list point a
positive weight, however small. A count of the points with positive weight is then $N$, and a premise on the count
fails for a reason that has no effect on the output. The share $\mu$ is not disturbed by small weights. $\mu > a/A$
allows fewer than $A/a$ non-sibling partners of equal weight: up to 9 at $A = 10$ and 2 at $A = 3$.

The first premise is the one that holds in the runs. $\mu$ belongs to a run, not to a list, so it has to be
measured: `proof_check.py` tracks the weight on every list point and finds $\mu > a/A$ in every sample that moved
(Section 5). The second, in the form $d^A_{\min}/k > a/A$ that the
ideal plan used, holds for $0.39$ of starts without a sibling at $k = 16$, $N = 4000$, $A = 10$ and for none at
$A = 3$ (`out/reframe_report.txt`, Section 1). $\varrho$ is not small either: its median is 7 and its maximum 15 on that list. So the means of
statement 1 hide the effect, and statement 2 is the one to use.

**Corollary 2 (no new combinations).** If every $\epsilon_i$ and every $\theta_i$ is 0 or 1, the sign pattern of
the average $\bar y$ is in the list. The output has the same pattern when its pull back to the start, at most
$2(A + a)\,r_\text{end}/r_0$ in a coordinate (Section 2), is under $a$.

*Proof.* Let $p$ be the pattern that differs from the start exactly where $\epsilon_i$ or $\theta_i$ is 1. For
each sign, the list points that disagree with $p$ there have total weight 0. There are $2k$ signs, so the points
that disagree with $p$ anywhere have total weight 0. The weights sum to 1, so some list point equals $p$.
$\qquad\blacksquare$

The same argument with a tolerance: if every $\epsilon_i$, $\theta_i$ is within $\eta$ of 0 or 1 and
$\eta < 1/2k$, the pattern is in the list.

## 4. From weights to positions

Lemma 2 gives one equation per coordinate in two unknowns, $\epsilon_i$ and $\theta_i$. A position does not
determine them. This is where "no valid in-between values without siblings" stops being exact for anything judged
by position.

**The lookalike.** Take a start coordinate on an outer value, $\sigma^0_i(A + a)$, and one non-sibling partner
with weight $\beta$ that differs in the kept sign of coordinate $i$ only. The coordinate slides inward to
$A + a - 2A\beta$ (taking $\sigma^0_i = +1$). With the group's data on $[A - a, A + a]$ and a tolerance $\delta$
for "off the data":

- it stays inside its group while $\beta \le (2a + \delta)/2A$, which is $0.11$ at $A = 10$ and $0.37$ at $A = 3$
  for $\delta = 0.2a$;
- it reads as in between, within $b\,a$ of the group's centre, for
  $\beta \in \bigl[(1-b)\,a/2A,\ (1+b)\,a/2A\bigr]$: that is $[0.025, 0.075]$ at the $0.5a$ band and
  $[0.01, 0.09]$ at the $0.8a$ band, at $A = 10$;
- at $\beta = a/A$ it sits on the group's other fine value and reads as a new combination.

A start coordinate on an inner value leaves its group as soon as $2A\beta > \delta$. So the same blend is invalid
about as often as it looks valid.

**Position bound.** Suppose all the weight is on the start and one non-sibling partner, with weight $\beta$ on the
partner. In a coordinate where the partner's kept sign differs, the blend sits at
$A - 2A\beta + a\,(\tau^0 + \beta(\tau - \tau^0))$ (taking $\sigma^0_i = +1$), which is at most $A + a - 2A\beta$.
So a sample with no loss (no coordinate off the data, none in the other group) has
$\beta \le (2a + \delta)/2A$, and a target split in any *other*
coordinate has moved at most
$$2a\beta \;\le\; (2a + \delta)\,\frac{a}{A}.$$
With $\delta = 0.1a$ (the $0.5a$ band) this is $0.21a$ at $A = 10$ and $0.70a$ at $A = 3$; with $\delta = 0.2a$ it
is $0.22a$ and $0.73a$. A target split reads as in between once it has moved $0.5a$ (or $0.2a$ at the $0.8a$
band). So at $A = 10$ and the $0.5a$ band, the only in-between positions are in coordinates where the partner's
kept sign differs. They are valid only if every such coordinate started on an outer value. One that started on an
inner value moves outward by $2A\beta$, or by $2(A - a)\beta$ if the partner's target sign differs there too, and
is off the data once that exceeds $\delta$. At the $0.5a$ band this happens before any outer coordinate reads as
in between. At $A = 3$, and narrowly at $A = 10$ with the $0.8a$
band, target splits in other coordinates can also read as in between.

**The sibling rule.** Count a target split as in between only where the sample's final pair are siblings of each
other. That removes the lookalike by construction, and it is the count the proof is about.

## 5. What was measured against this

**From tracked weights** (`proof_check.py`, `out/proof_check.txt`). Nearest-pair blending on four of the lists,
1000 samples at each of 5 or 6 onsets, with the weight on every list point followed through every step. Every
sample is covered, including those whose pair changed (up to $0.21$ of the samples whose target level moved) or
that used the exact score.

| Statement | Measured |
|---|---|
| Outputs are averages (Lemma 1) | The tracked weights reproduce every output to $1.3 \times 10^{-4}$ and sum to 1 to $10^{-6}$ |
| Lemma 2 and both statements of the theorem | Hold for every sample, to float32 rounding: the identities to $6 \times 10^{-5}$, the theorem's inequalities to $2 \times 10^{-6}$ |
| Corollary 1's premise, starts without a sibling | $\mu > a/A$ in $1.000$ of the samples that moved, at every onset, at $A = 10$ and $A = 3$. The smallest $\mu$ among samples whose target level moved is $0.50$ at $A = 10$ and $0.42$ at $A = 3$. The other premise holds in $0.43$ to $0.96$ of samples at $A = 10$ and $0.00$ to $0.11$ at $A = 3$ |
| Corollary 1's conclusion, starts without a sibling | Where a target split moved $0.2a$ or more, a kept split moved more in $1.000$ of samples. The smallest ratio of kept to target movement is $5.0$ at $A = 10$ and $1.5$ at $A = 3$. The share with a target split moved and no kept split moved is $0.000$ at every onset |
| With siblings the target level moves alone | Starts with a sibling: a target split moved $0.2a$ or more with no kept split moved in up to $0.44$ of samples on the random list, $0.49$ at $k = 8$ and $0.94$ on the list built with 62 partners. The weight on non-siblings in those samples is at most $0.015$ |

The first, second and fourth rows are identities or follow from the theorem once the premise holds. They check
the code and the bookkeeping, not the mathematics. The evidence is the third row, the premise, on two random
lists ($k = 16$, $N = 4000$, $A = 10$ and $A = 3$). The premise never failed, so the runs say nothing about what
happens when it does.

**From the saved samples** (`report_reframe.py`, `out/reframe_summary.json`; 330 nearest-pair runs). These are
read from positions.

| Statement | Measured |
|---|---|
| Outputs lie on their pair's line where the pair never changed | Largest coordinate residual $0.051$, in one sample; every other sample is under $0.05$. This holds only if no step used the exact score |
| The lookalike exists and is small (Section 4) | Starts without a sibling, by position: peak $V$ per list from $0.000$ to $0.018$ at the $0.5a$ band and $0.001$ to $0.026$ at the $0.8a$ band; at most $0.06$ and $0.09$ of samples. It is zero or near zero at $k = 64$ |
| It grows as the levels get closer | On the three $k = 16$ lists, $A = 3$ against $A = 10$: 1.0 to 1.8 times at the $0.5a$ band and 2.1 to 2.4 times at the $0.8a$ band. By share of samples it does not grow (0.034 against 0.047 at $N = 4000$) |
| With siblings the target level does move | At $A = 10$: $V$ peaks at $0.08$ to $0.12$ for S1 starts with a sibling and $0.12$ to $0.20$ on the S1c lists, with validity loss $0.000$. At $A = 3$ it is lower and comes with validity loss (`history/REFRAME_3_alignment.md`, Section 10) |

Two things an earlier version of this table listed as measured are true by construction and are not evidence.
"$V = 0$ under the sibling rule for starts without a sibling" follows from the rule. "No target movement without
kept movement", when computed from the final blend weight as `report_reframe.py` does, is the identity
kept $= (A/a)\,\times$ target. The tracked-weight test above replaces it.

## 6. Limits, and what to check

**Not covered.**

- A denoiser that is not an average of training examples. A trained network is one.
- A sampler that adds noise at each step. Lemma 1 is for the deterministic sampler of Section 1. A stochastic
  step is still a weighted average of the iterate and $D$ plus fresh noise, so a version of the lemma with an
  extra noise term should hold. It is not written out, and no such run was made.
- `simulator.Ball` as coded. It estimates the ball average from 16 random directions; one call returns
  $\sum_m P_m \bar D_m$ with matrices $P_m$ that sum to the identity. Its expectation is an average of training
  examples; one call is not. An average of the exact score over a neighbourhood centred on $x$ is covered.
- The per-feature smoother it is compared with. It averages over all $4^k$ combinations, not over the list, so
  it is not a whole-example smoother and nothing here applies to it.
- Data with features of mixed sizes or tilted directions.
- Weight spread over many non-siblings that each differ in few kept signs ($\mu \le a/A$ and
  $\bar d^A/k \le a/A$). Averaging many of them can stay valid.
- Data in which a kept and a target split do not share a coordinate. There Section 4's gap closes, and positions
  equal weights.

**Not tested in `proof_check.py`.**

- That the tracked weights are non-negative. Lemma 1 says so and the update makes it so, but the script checks
  only that they reproduce the output and sum to 1.
- That its sampler matches the simulator's. It runs `image_run.integrate_track`, a float32 copy of
  `simulator.integrate` with the weights carried along. The two were compared by reading, not by a run.

**For the theory report's author to check.**

1. Lemma 1's use of $\mathrm{d}x/\mathrm{d}t = (x - D_t)/(2t)$ against the report's convention.
2. The appendix below. Its claim is the report's Theorem 11.1 (interpolation for a fixed active pair), derived
   again in $r$ in place of $t$; the two should agree line for line.
3. Whether the gap in Corollary 1 can be closed: a neighbourhood average with weight spread thinly over many
   non-siblings ($\mu \le a/A$ and $\bar d^A/k \le a/A$) is not covered.

## 7. Review record

An independent review on 2026-12-09 found the lemmas, the theorem, both corollaries, the numbers of Section 4 and
the appendix correct, and the appendix in agreement with the report's Theorem 11.1. It found these faults, all
now corrected above:

- Two rows of Section 5 were true by construction (see the end of Section 5). `proof_check.py` was written in
  response.
- The claim that the premise on $\mu$ fits the lists was not measured. It now is.
- Several quoted ranges in Section 5 were narrower than the data.
- The inner-value case of the position bound ignored a partner whose target sign also differs.
- Section 6 did not list the per-feature smoother, mixed sizes or tilt.

Before that review the premise was a count of the examples with positive weight ($M < A/a$). It was replaced by
the share $\mu$ because any exact-score step gives every example a positive weight.

A second independent review on 2026-12-10 derived every step again, the Heun weights from `simulator.py` and the
appendix from the report's Theorem 11.1, and found no error in any result. It found these faults of wording and
scope, all now corrected above:

- The plain-words summary said "exactly the weight" and "not spread thinly", and "in every run measured" for a
  premise tracked on two lists.
- The neighbourhood average is an average of list points only if the neighbourhood is centred on $x$.
- $\mu = 1$ for a fixed pair needs the pair to contain the start.
- Corollary 2 is about the average $\bar y$, not the output.
- Section 5 quoted rounding tolerances that the data slightly exceed, and did not say which rows are evidence.
- The appendix said the theory report makes two points of which it makes one.

It left two things open, listed in Section 6 under "Not tested in `proof_check.py`".

## Appendix: the partner's weight under nearest-pair blending

Used by the predictor and by formula (F). The claim is Theorem 11.1 of the theory report
(`theory/final_theory_report.pdf`), with the same hypotheses: a fixed pair and a ramp of positive width at the
start. Fix a pair $y_1, y_2$ with midpoint $m$, half-difference
$e = (y_1 - y_2)/2$ and $h = \lVert e\rVert$. The smoother is $D = m + c\,e$ with
$c = \operatorname{clip}(u/b, -1, 1)$, $u = \langle x - m, e\rangle/h^2$, $b = 1 - \kappa r/h$.

**Claim.** While the pair stays the same and $b > 0$, $c$ does not change along the path.

*Proof.* Projecting $\mathrm{d}x/\mathrm{d}r = (x - D)/r$ on $e$ gives $\mathrm{d}u/\mathrm{d}r = (u - c)/r$. On
the ramp $c = u/b$, so $\mathrm{d}u/\mathrm{d}r = -u\kappa/(hb)$, and $\mathrm{d}b/\mathrm{d}r = -\kappa/h$. Then
$\frac{\mathrm{d}}{\mathrm{d}r}(u/b) = (u'b - ub')/b^2 = 0$. Off the ramp, say $c = 1$:
$\mathrm{d}(u-1)/\mathrm{d}r = (u-1)/r$, so $u = 1 + Cr$, and $u/b \ge 1$ is the condition $C \ge -\kappa/h$,
which does not depend on $r$. So a path on the ramp stays on it with the same $c$, and a path off it stays off.
$\qquad\blacksquare$

As $r \to 0$ the part of $x - m$ across $e$ decays like $r$ and $b \to 1$, so the output is $m + c\,e$: weight
$\lambda = (1 + c)/2$ on $y_1$, set at the onset. This is the predictor (`report_reframe.predict`). Against the
simulator's own integration on a two-point list it agrees to $0.04a$ over 2000 samples.

**Formula (F).** If the start is $y_1$, then $u(r_0) = 1 + r_0\zeta/h$ with $\zeta$ standard normal, and the
partner's final weight is
$$\beta = \operatorname{clip}\!\Bigl(\frac{-(\zeta + \kappa)}{2\,(h/r_0 - \kappa)},\ 0,\ 1\Bigr), \qquad
\Pr(\beta \ge \beta_0) = \Phi\bigl(-\kappa - 2\beta_0\,(h/r_0 - \kappa)\bigr) \quad (r_0 < h/\kappa,\ 0 < \beta_0 \le 1).$$
It matches the predictor to $0.0003$ over 200000 draws.

**Where it stops.** (F) is for one fixed partner. On a sparse list a start has many candidate partners at about
the same distance. The pair is the nearest two to the *noised* start, so the noise picks the partner it points
towards, and the share on a ramp passes $\Phi(-\kappa)$. The pair can also change during the run. The predictor
handles the first by reading the pair at the noised start; it does not handle the second, and is too high where
the pair changes often (`history/REFRAME_3_alignment.md`, Sections 5.2 and 10). The report makes the second point:
its Proposition 11.2 shows the nearest pair need not stay fixed. It also notes that a start in the exact-score
fallback ($b \le 0$) needs its own analysis. The predictor takes the nearer image there, which is a rule of thumb
and not part of the claim.
