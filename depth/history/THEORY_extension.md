# Theory extension. Seven theorems and seven propositions that settle the onset, the windows and the depth cost of the team's sampler

This extends the team theory report (Kitty Wang, 7 Dec 2026, `theory/final_theory_report.pdf`). I keep its model, its box score (2) and its schedules. Equation numbers in parentheses and decimal theorem numbers such as Theorem 5.1 refer to the report.

The report proves sufficient conditions and leaves three questions open. It proves no optimal onset. Its exact-sampler comparison (22) holds only for small terminal variance. Its multilevel bound decays by Λ = 6.86 per level, and the certificate needs a level ratio m ≥ 94. Theorems 1 to 4 and Proposition 5 answer all three. Their checks on the report's sampler use exact interval computations, with no Monte Carlo.

Theorems 7 to 9 and Propositions 10 to 15 explain what my experiments measure when many images compete at once. One random energy model gives the windows, the constants of the distance law, the fall of the fine window with dimension, the filling of the ramp, the interpolation plateau and the onset of a trained U-Net. A Gaussian fitted to each class gives that onset, the gain below it and the copy ratio of a regularised U-Net with no training. A mixture of them says when a U-Net stretches and when it copies. It stretches when it splits more than half of the nearest pairs into separate modes. It copies at low onsets when its modes are narrow. A trained U-Net ends its tail at its own posterior spread at the onset, read off its Jacobian. That spread concentrates, so each training image has its own onset below which the net copies it. The gap sets most of that onset, so nets trained on the same images copy the same ones, the most isolated first. Its checks compare Monte Carlo of the model with my measured values.

| Result | Claim | Check |
|---|---|---|
| Theorem 1 | More smoothing gives a pathwise smaller distance to the split's midpoint, so terminal bridge mass never falls with the onset | 16,000 random pairs, 0 violations |
| Theorem 2 | With h = H, staying in the bridge throughout has probability equal to the onset mass of the bridge, best at r* = H√(β / artanh β) | Equal to 3·10⁻¹³ at 28 onsets |
| Theorem 3 | S-PL on one split has best onset 2a / (κ + √(κ² + 2q_τ)) | 0.60a against 0.57a to 0.63a simulated |
| Theorem 4 | As m → ∞ the staged sampler acts on node quantiles through one map, and each level costs its slope, 1.979 | Limit within 0.2% of the runs from m = 10 |
| Proposition 5 | Terminal bridge mass lies between two onset masses set by the integrated largest and smallest slope of the field along the gap | Within 0.03 for β = 0.5 |
| Lemma 3 | The team's mean posterior curves never rise with the noise, so every window is a well-defined crossing | Proof by Jensen |
| Theorem 7 | With K competitors the fine window tends to a sharp threshold at h/√(ln K), and the distance law sits below it by about 1 + 0.3/ln K | Constant 1.03 to 1.06 against 1.03 measured |
| Corollary 7.1 | An i.i.d. cloud tends to the simplex, so the fine window falls to 0.48 half-gaps with dimension | Within 0.04 of B2 from 4 to 64 dimensions |
| Theorem 8 | The noise picks the partner, so the ramp share is 1 − E[Φ(√2κ − G₀)^K] | κ = 1 share within 0.08 from a κ = 0.5 fit |
| Theorem 9 | With many competitors S-PL interpolates every state from τ fine windows up | Peak moves from 0.39 to 1.13 fine windows as K grows from 2 to 127 |
| Proposition 10 | The reverse SDE ends at y_j with probability w_j(x), so the windows are SDE return levels | 20,000 paths within 0.0031 |
| Proposition 11 | The escape rate of the T8 diffusion and the SDE fall it predicts | Within 0.004 at all four κ |
| Proposition 12 | The exact gain at a gap's midpoint is at least (h/r)² times the pair's posterior mass, so a net whose gain stays below 3 has its onset at or above the fall of that gain at the fine window | Model onset 0.90 to 1.13 fine windows against 1.05 to 1.40 over 22 nets, low by 0.01 to 0.28 |
| Proposition 13 | A Gaussian mixture's gain is a part inside the components, below 1, plus the variance between them, and one Gaussian has a closed tail map and copy distance | Onset from the data alone within 0.08 fine windows of 5 U-Nets, I and L of a regularised U-Net within 0.06 |
| Proposition 14 | Two Gaussian modes stretch along their gap exactly below r* = √(δ² − s²), with Γ in closed form | Within 1.3·10⁻⁶ in 6 cases |
| Corollary 14.1 | A mixture's median gain passes 1 only when more than a share q* of nearest pairs sit in different modes, and q* ≥ ½ when unsplit pairs rarely stretch | On the ladder Γ < 0 up to a split share of 0.52 and Γ > 0 from 0.58 |
| Proposition 15 | A tail inside one mode ends r₀√(Σb_i²) from its image, about r₀√q for a wide mode of rank q | Near copies of 15 mixture tails within 0.09 over 8 onsets |
| Corollary 15.1 | Under a Gaussian denoiser centred at the image, a tail started at the noisy image ends r₀√(tr J(r₀)) from it in root mean square, and never inside the denoising error at the onset | Median copy ratio of 13 U-Nets within 0.09 in 42 of 52 cells |
| Corollary 15.2 | Each image has one copy onset, where r₀√(tr J(r₀)) reaches c times its gap, and a tail overshoot κ moves it by κ^{1/α} | Copy onsets of 7 U-Nets within 35% from the Jacobian alone and within 4% with each net's measured overshoot, and 89% to 94% of images copied in all 4 draws or none |
| Corollary 15.3 | The gap cancels between two nets on the same images, so their copy lists differ only as their tail distances vary differently, and Sheppard's formula gives the disagreement | Copy calls of 6 U-Nets agree on 92.5% to 99% of images, disagreement within 0.03 of the formula in 15 pairs |

## Setting

One split is a parent with two atoms, ν = ½δ(−H) + ½δ(H), centred at m. I write z = x − m. At variance v the exact score is

S_v(z) = (H tanh(Hz/v) − z) / v.

A smoothing kernel μ_v is a symmetric law on ℝ with E|Z| < ∞, piecewise continuous in v. The smoothed field is S^μ_v(z) = E S_v(z + Z) with Z ~ μ_v. The report's box score (2) is μ_v uniform on [−h(v), h(v)]. Trajectories solve dX/dv = −½ S(X) as v falls to ρ² > 0. The onset draw is X_{r²} = m + y_i + rZ, as in (1). A bridge is B_b = [m − b, m + b], and the report's bridge is B_{βH}.

## Theorem 1. More smoothing never moves a trajectory away from the midpoint, so the box smoother gains 0 from an interior onset

**Lemma 1.** Let f be odd, C¹ and concave on [0, ∞). For x ≥ 0 and s ≥ 0 put g_x(s) = ½[f(x + s) + f(x − s)]. Then g_x is nonincreasing in s, and g_x(s) ≤ f(x).

*Proof.* g_x′(s) = ½[f′(x + s) − f′(x − s)]. f′ is even and nonincreasing on [0, ∞). If s ≤ x then 0 ≤ x − s ≤ x + s, so f′(x + s) ≤ f′(x − s). If s > x then f′(x − s) = f′(s − x) with 0 < s − x < s + x, with the same conclusion. Finally g_x(0) = f(x). ∎

For a symmetric Z, E f(x + Z) = E g_x(|Z|). So if |Z₂| is stochastically larger than |Z₁|, then E f(x + Z₂) ≤ E f(x + Z₁) ≤ f(x) for every x ≥ 0.

**Theorem 1 (smoothing order).** Take one split and two kernel families μ¹_v, μ²_v such that |Z²_v| is stochastically larger than |Z¹_v| at every v. Run both flows from the same state, from any variance V down to any ρ² > 0. Then at every v the two trajectories sit on the same side of m, and |X²_v − m| ≤ |X¹_v − m|.

*Proof.* S^μ_v(z) = −z/v + E f_v(z + Z), with f_v(t) = (H/v) tanh(Ht/v). The linear part is unchanged because Z is symmetric. f_v is odd and concave on [0, ∞), so Lemma 1 gives S^{μ²}_v(z) ≤ S^{μ¹}_v(z) for z ≥ 0, and the reverse for z ≤ 0. Both fields are odd and smooth for v ≥ ρ². So 0 is an equilibrium, and a trajectory that starts at z > 0 stays positive.

In reverse variance τ = V − v put D = z¹ − z² with D(0) = 0. Then

D′ = ½[S¹(z¹) − S¹(z²)] + ½[S¹(z²) − S²(z²)] ≥ −½K|D|,

where K is a Lipschitz constant of S¹ on the bounded region the trajectories visit. On any interval where D < 0 this reads D′ ≥ ½KD, so D e^{−Kτ/2} cannot fall below its value 0 at the last zero. Hence D ≥ 0, which is the claim for z > 0. The case z < 0 is the mirror image. ∎

For two atoms in ℝ^D the same holds for any centrally symmetric kernel, Z and −Z equal in law. The posterior depends on x only through the gap coordinate. The orthogonal coordinates follow w ∝ √v, since E Z_⊥ = 0. So the gap coordinate obeys the one-dimensional flow with the gap marginal of the kernel.

**Corollary 1.1.** Use the report's rule h(v) = H − λ√v ≥ 0 on one split. For every symmetric bridge B_b, every source leaf and every ρ > 0:

1. The probability of ending in B_b is nondecreasing in the onset r. The probability of ending at |X − m| ≥ H − ε is nonincreasing in r, for every ε.
2. The same probabilities are nonincreasing and nondecreasing in λ, respectively.
3. The box sampler ends in B_b at least as often as the exact sampler. This is the report's comparison (22), now for every terminal variance and every bridge.

*Proof.* For onsets r₁ < r₂, run the exact flow from r₂² to r₁² in the first sampler. That flow carries the averaged onset law p_{r₂²} to p_{r₁²}. So both samplers start from one draw, and their width schedules satisfy h₁ ≤ h₂ at every v. Theorem 1 orders |X_{ρ²} − m| pathwise. A smaller λ gives a larger h at every v. The exact sampler is h ≡ 0. The split is mirror-symmetric, so each source leaf has the averaged probability. ∎

So the terminal bridge mass of a fixed-scale smoother has no best onset inside a band. On one split the band's top is best. Any interior optimum of interpolation must come from the coarse level.

**Checks.** Script `theory_ext_check.py order`, output `out/theory_ext_check.json`.
- Lemma 1 for tanh on 2,401 points and 301 widths: largest excess 6·10⁻¹².
- 16,000 pairs on random piecewise width schedules h₁ ≤ h₂: no violation. The largest value of |X²| − |X¹| is −1.4·10⁻⁴.
- One split, λ ∈ {0, 0.25, 0.5}, onsets 0.25H to 1.9H, β ∈ {0.5, 0.95}: monotone in every sweep.
- Four atoms ±A ± H (`team_theory_check.py`, Part 1): onset order holds in all 9 groups with A/H ≥ 5. Order in λ holds in all 56 cells, A/H = 3 included.
- At A/H = 3 the onset order fails at the top of the band by up to 0.024 (λ = 0, β = 0.95: 0.526 at 1.4H, 0.502 at 1.9H). The second parent breaks the single split.

My toy run A3 reported that the box smoother gains 0.006 from its best onset over running from the start. Theorem 1 says the true gain on one split is zero. The 0.006 is the upward bias of the largest of 40 Monte Carlo estimates with noise 0.005.

## Theorem 2. Staying in the bridge throughout has a best onset in closed form, 0.72H at β = 0.95

The report's Theorem 5.1 bounds the event that a trajectory stays in the bridge for the whole run. Terminal mass has no interior optimum (Theorem 1). Staying does.

**Lemma 2 (invariance).** In one dimension, suppose that for every v ∈ [ρ², r²] the field satisfies S_v(m + b) < 0 < S_v(m − b). Then B_b is forward invariant, and P{X_v ∈ B_b for all v ∈ [ρ², r²]} = P{X_{r²} ∈ B_b}.

*Proof.* A trajectory that leaves B_b must cross an edge moving outward. At the upper edge dX/d(−v) = ½S < 0, and the same holds by mirror at the lower edge. A trajectory that starts outside B_b fails at v = r². ∎

**Theorem 2.** On one split with h ≡ H (λ = 0), for every source leaf and every ρ ∈ (0, r),

P{X_v ∈ B_{βH} for all v ∈ [ρ², r²] | i} = Φ(−(1 − β)H/r) − Φ(−(1 + β)H/r).

It has a unique maximum at r* = H √(β / artanh β).

*Proof.* Write S^H_v(z) = (A_v(z) − z)/v with A_v(z) = E[H tanh(H(z + U)/v)], U uniform on [−H, H]. Then

A_v″(z) = (H/2v)[sech²(H(z + H)/v) − sech²(H(z − H)/v)] ≤ 0 for z ≥ 0,

since |z + H| ≥ |z − H|. So A_v is concave on [0, ∞) with A_v(0) = 0. Then A_v(z) ≤ A_v′(0) z = tanh(H²/v) z < z, and S^H_v < 0 on z > 0. Lemma 2 applies to every bridge. The onset draw from leaf ±H gives the displayed mass.

With s = H/r the derivative in s is (1 + β)φ((1 + β)s) − (1 − β)φ((1 − β)s). It vanishes where 2βs² = ln((1 + β)/(1 − β)) = 2 artanh β. It is positive below that point and negative above it. ∎

| β | 0.5 | 0.95 |
|---|---|---|
| Best onset r* / H | 0.954 | 0.720 |
| Probability at r* | 0.242 | 0.469 |
| Grid maximum in Part 1 | 0.242 at 1.0H | 0.469 at 0.7H |

**Checks.** Part 1 of `team_theory_check.py` at λ = 0. The stay probability equals the formula within 3·10⁻¹³ at all 7 onsets, for A/H = 3, 5, 10 and 50. So the edge condition of Lemma 2 survives a second parent from A = 3H. The report's bound p*, with θ at its best, is 2.4·10⁻⁵ at onset 0.25H for both bridges.

Both best onsets sit below the fine window of the exact score, 1.08H. With λ > 0 the field turns outward near the bridge edges as the box narrows. Staying is then smaller than the onset mass. Proposition 5 bounds it.

## Theorem 3. S-PL on one split has best onset 0.60a at κ = 0.5

This is my item T1, stated as a theorem. It uses the report's Theorem 11.1, the fixed-pair S-PL flow. In one dimension with two atoms the active pair never changes.

**Theorem 3.** Take one split {m − a, m + a}. Use the exact score above the onset r₀ and S-PL with core κ below it. Count an output as an interpolant when it ends farther than τa from both atoms, 0 < τ < 1. For κr₀ < a, for each source leaf,

I(r₀) = Φ(−κ(1 − τ) − τa/r₀) − Φ(κ(1 − τ) − (2 − τ)a/r₀),

and I = 0 for κr₀ ≥ a, under the nearest-atom convention of T1. I has a unique maximum at

r₀* = 2a / (κ + √(κ² + 2q_τ)), with q_τ = ln((2 − τ)/τ) / (1 − τ).

*Proof.* By Theorem 11.1, a ramp state ends at a z₀/(a − κr₀), and a state outside the ramp ends at an atom. So the output is an interpolant iff |z₀| < (1 − τ)(a − κr₀). The onset state from leaf +a is a + r₀Z, which gives the formula. By symmetry leaf −a gives the same.

With s = a/r₀ write u₁ = −κ(1 − τ) − τs and u₂ = κ(1 − τ) − (2 − τ)s. Then dI/ds = 0 iff τφ(u₁) = (2 − τ)φ(u₂), that is, u₂² − u₁² = 2 ln((2 − τ)/τ). Here u₂² − u₁² = 4(1 − τ)s(s − κ). So s² − κs − q_τ/2 = 0, whose positive root is s* = (κ + √(κ² + 2q_τ))/2 > κ. I vanishes at r₀ → 0 and at r₀ = a/κ and is positive between, so s* gives the maximum. ∎

| κ | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| Best onset, Theorem 3 (a) | 0.66 | 0.60 | 0.51 | 0.37 |
| Best onset, simulated, A/a 3 to 50 (a) | 0.59 to 0.72 | 0.57 to 0.63 | 0.47 to 0.55 | 0.32 to 0.39 |

τ = 0.05. Simulation from `plan_toy.py`, 8,000 trajectories and 40 onsets per separation.

Theorems 1 and 3 explain the difference between the two smoothers. The box width depends on the variance only, so a later onset never costs fine-level interpolation. The S-PL ramp has half-width a − κr₀, which shrinks with the onset and closes at r₀ = a/κ. So S-PL has an interior optimum at the fine level and the box smoother does not.

## Theorem 4. Across levels the exact sampler is the binary shift, and the box sampler pays 1.979 per level

Take the balanced hierarchy (29) with a_{j+1} = a_j/m. Use the staged schedule of Section 6 with fixed c > 1, the anchors α < β < βg of Section 8 and ρ = ϱH_{K−1} for a fixed ϱ. E_n is the alternating path event (31) over n = K − d₀ levels.

**Limit objects.** In node units (centre 0, radius 1):
- start law G_c, the CDF of ½N(−1, c²) + ½N(1, c²);
- checkpoint law F = G₁;
- B_c, the box flow of the two atoms {−1, 1} with h = 1, from v = c² to v = 1;
- reflected level map S_c(w) = 2[1 − F(B_c(G_c⁻¹(w)))] on start quantiles w ∈ (0, 1);
- target J_c = G_c(B_c⁻¹([α, β]));
- J_c^fin ⊂ J_c, the part whose final box continuation from v = 1 to ϱ² stays in [−βg, βg].

**Theorem 4.**
1. *(Scale-separation limit.)* As m → ∞ with c, α, β, βg, ϱ and n fixed, P(E_n), averaged uniformly over the source leaves of u_{d₀}, converges to P_n^∞(c), the length of the set of w ∈ J_c with S_c^k(w) ∈ J_c for k < n − 1 and S_c^{n−1}(w) ∈ J_c^fin.
2. *(Binary shift.)* If every box stage is replaced by the exact flow and J_c ⊂ S_c(J_c), as for the report's anchors, the level map becomes w ↦ 2(1 − w). Its fixed point is 2/3, the alternating binary digits. Each level then halves the probability exactly.
3. *(Depth rate.)* Suppose S_c is C¹ and expanding on J_c, J_c ⊂ S_c(J_c), and its fixed point w* lies in J_c^fin. Then P_n^∞ / P_{n+1}^∞ → Λ*(c) = |S_c′(w*)|, and

Λ*(c) = 2 f(y*) B_c′(x*) / g_c(x*), with x* = G_c⁻¹(w*), y* = B_c(x*), f = F′ and g_c = G_c′.

*Proof.*

**Fields converge.** In the coordinates of a depth-d node, the mixture at variance vH_d² with v ∈ [1, c²] consists of the node's two children and all other nodes. Each child is a sub-mixture at ±(1 − H_{d+1}/H_d), of spread at most 1/m. The other nodes' atoms lie at distance at least 2m − 3 in node units. By the report's Lemma 4.2, their share of the box score is of order exp(−κ₀m²/c²) for a constant κ₀. The score of a Gaussian mixture is Lipschitz in its atom positions, uniformly for x in compacts and v ≥ 1. So the box field converges to the two-atom field with h = 1, uniformly on compacts. The fields have linear growth. Grönwall's inequality then gives uniform convergence of each box stage to B_c on compacts, and of the final continuation likewise.

**Transfers converge.** An exact transfer is T = F_b⁻¹ ∘ F_a with the global CDFs (8). The node's quantile range is an interval up to tails of order exp(−κ₀m²). At v = H_d², the global CDF restricted to the node is an offset plus the node weight times a node CDF that tends to F. At v = c²H²_{d+1}, the right child holds the upper half of that range, and its CDF in child coordinates tends to G_c. G_c has a positive continuous density, so its inverse converges on compacts of (0, 1). So the transfer tends to y ↦ G_c⁻¹(2F(y) − 1) toward the right child, and G_c⁻¹(2F(y)) toward the left.

**Reduce to one map.** B_c is odd, and F and G_c are symmetric. So the left-child map equals the right-child map conjugated by w ↦ 1 − w, and the alternating targets are J_c and 1 − J_c. Reflecting every second level turns the alternating path into iteration of the single map S_c with target J_c.

**Probabilities converge.** By the report's Theorem 3.2, E_n is an interval of onset points. Each endpoint is the root of a strictly increasing composite map that converges locally uniformly to a strictly increasing limit, so the endpoints converge. The source-averaged onset law in node units tends to G_c. This proves part 1.

**Part 2.** With exact stages B_c carries G_c to F, so F(B_c(G_c⁻¹(w))) = w. Then S(w) = 2(1 − w), and when J ⊂ S(J) each preimage halves the length.

**Part 3.** The survival sets are I₁ = J^fin and I_{k+1} = J ∩ S_c⁻¹(I_k). Since J ⊂ S_c(J) and S_c is expanding on J, the inverse branch contracts. So I_k shrinks to w*, and |I_{k+1}| = |I_k| / |S_c′(ξ_k)| with ξ_k → w*. The chain rule gives the formula for Λ*. ∎

Λ* is the branching factor 2 times the Jacobian distortion of the box stage at the fixed point. The distortion is the box stage's density ratio against exact transport. The exact sampler has distortion 1.

| c | 1.5 | 2 | 3 | 5 to 100 |
|---|---|---|---|---|
| Two levels, limit P₂^∞ | 0.0788 | 0.0791 | 0.0792 | 0.0792 |
| Two levels, runs at m = 1,000 | 0.0788 | 0.0791 | 0.0792 | 0.0792 |
| Two levels, runs at m = 10 | 0.0789 | 0.0792 | 0.0792 | 0.0792 |
| Two levels, runs at m = 3 | 0.0766 | 0.0726 | | |
| Three levels, limit P₃^∞ | 0.0398 | 0.0400 | 0.0401 | 0.0401 |
| Three levels, runs at m = 1,000 | 0.0398 | 0.0400 | 0.0401 | 0.0401 |
| Per-level factor Λ*(c) | 1.984 | 1.980 | 1.979 | 1.979 |
| Distortion at w* | 0.992 | 0.990 | 0.989 | 0.989 |

**Checks.** Script `theory_ext_check.py limit`; runs from `team_theory_check.py` Part 2.
- The conditions of part 3 hold for every c tested. |S_c′| lies between 1.93 and 2.02 on J_c. J_c = [0.576, 0.733] sits inside S_c(J_c) = [0.546, 0.855]. w* = 0.670 and y* = 0.684 ∈ [α, β].
- With starting sign +1 the limit matches the runs within 0.2% from m = 10 and within 2% at m = 5, and at m = 3 the runs are 3% to 8% lower. With sign −1 the runs are 10% lower at m = 5 and 13% to 25% lower at m = 3. From m = 10 the two signs agree to 4 digits.
- One level gives P₁^∞ = 0.157. The ratio P₇^∞ / P₈^∞ is 1.9787, equal to |S_c′(w*)|.

At c = 100 the report's certificate gives p₀ = 0.0756 and Λ = 6.86. It first holds at m = 94, with c = 35.5. The true per-level cost is 1.979, and the limit holds from m = 10. The sampler pays almost nothing beyond the choice of one child at each split. For c ≥ 3 the limit does not depend on c. Above a few node radii the box score equals the exact score to order v⁻³, so the box stage begins as exact transport.

## Proposition 5. The gain integral of T7 brackets terminal bridge mass within 0.03 at β = 0.5

T7 defines Γ as the integral of (g − 1)/t below the onset, where g is the denoiser's Jacobian along the gap. With t = v this is the integral of the field's slope along the gap. Proposition 5 turns it into a two-sided bound.

**Proposition 5.** Let S̃ be any field below the onset, odd about m. In ℝ^D it is the gap component of the field of a fixed pair, and the bounds must hold uniformly in the orthogonal coordinates. Suppose that for 0 < |z| ≤ R,

ℓ_v |z| ≤ sgn(z) S̃_v(m + z) ≤ L_v |z|.

Put Γ_L = ∫ L_v dv, Γ_ℓ = ∫ ℓ_v dv and Γ_ℓ⁻ = ∫ max(−ℓ_v, 0) dv, over [ρ², r²], and Γ̄_L = max over u ∈ [ρ², r²] of ∫_u^{r²} L_v dv, so Γ̄_L ≥ max(Γ_L, 0). Let M(q) be the onset mass of [m − q, m + q]. For b ≤ R:

1. Onset states with |z| ≤ b e^{−Γ̄_L/2} stay in B_b throughout. If b e^{(Γ̄_L − Γ_L)/2} ≤ R, onset states with |z| ≤ b e^{−Γ_L/2} end in B_b.
2. If b e^{Γ_ℓ⁻/2} ≤ R, every output in B_b started with |z| ≤ b e^{−Γ_ℓ/2}.

Hence M(b e^{−Γ̄_L/2}) ≤ P(stay in B_b), and M(b e^{−Γ_L/2}) ≤ P(end in B_b) ≤ M(b e^{−Γ_ℓ/2}) under the conditions of parts 1 and 2.

*Proof.* In reverse variance, d|z|/dτ = ½ sgn(z) S̃ lies between ½ℓ_v|z| and ½L_v|z| while |z| ≤ R. Part 1: up to the first exit, Grönwall with L gives |z_v| ≤ |z₀| exp(½∫_v^{r²} L) ≤ |z₀| e^{Γ̄_L/2}, which keeps the path inside B_b, or inside R for the end-point claim, where v = ρ² gives |z| ≤ |z₀| e^{Γ_L/2} ≤ b. For part 2, run backward from |z| ≤ b. By Grönwall with ℓ, |z| grows by at most e^{Γ_ℓ⁻/2}, so the path stays in the region. Grönwall with ℓ along the whole path then gives |z| ≤ b e^{−Γ_ℓ/2} at the onset. ∎

The sign of the gain integral decides the regime.
- **Contracting (L_v ≤ 0 at every v).** Then Γ̄_L = 0, and a smoother that contracts along the gap retains every onset state that starts in the bridge. It never moves a state toward an atom along the gap. My trained U-Net has Γ = −1.9 between 0.17 fine windows and the fine window, so it contracts on average there (T7). It copies nothing from 0.011 fine windows up (D3).
- **Strongly expanding (Γ_ℓ ≫ 0).** Only a core of width b e^{−Γ_ℓ/2} survives. The exact score has Γ = ∞ and copies everything. My memorising net has Γ from −0.66 to +2.14, and its near copies grow with Γ (D5).

**Checks.** Script `theory_ext_check.py sandwich`, one split, box rule, λ ∈ {0, 0.5}, onsets 0.25H to 1.9H.
- β = 0.5: the two bounds bracket the exact terminal mass within 0.03 in all 12 cells. For example, at λ = 0.5 and c = 1.0 they give 0.152 ≤ 0.157 ≤ 0.163.
- β = 0.95: the lower bound is within 0.06. The upper bound is vacuous in 7 of the 12 cells, since the box field turns inward near the atoms and the condition of part 2 fails. At λ = 0 the stay bound of part 1 equals the stay probability of Theorem 2.

## Conjecture 6. Coarse loss rises with the onset in all 24 sampler groups

**Conjecture.** For the report's box sampler with a fixed width rule and parents at A ≥ 2H, L^δ_coarse (3) is nondecreasing in the onset. The separation is needed. At A = 1.5H and λ = 0 the mean coarse loss is 0.50, 0.40 and 0.50 at onsets 0.15H, 0.86H and 2.5H, and the worst-leaf loss falls from 1.00 to 0.66.

Theorem 1 does not cover it. On four atoms the posterior mean has steps at the coarse and the fine scale, so f_v is not concave on z > 0. The smoothed field then pushes toward the parent centre on the outer side of each fine pair and away from it on the inner side.

| Runs | Groups | Monotone |
|---|---|---|
| Part 1, four atoms, A/H 3 to 50, λ ∈ {0, 0.25, 0.5} | 12 | 12 |
| Part 2, hierarchies, K ∈ {3, 4}, m 3 to 1,000 | 12 | 12 |
| D3 and D3v, U-Net on FashionMNIST, 25 and 17 onsets | 2 | 2 within noise |

D3 dips once, by 0.002 between onsets 14.2 and 18.5, against sampling noise of 0.02. D3v rises at every onset.

With Theorem 1, the conjecture makes fine-level terminal interpolation and coarse loss rise together with the onset. Under a damage limit L ≤ ε, the best onset of a fixed-scale smoother is then the largest onset that meets the limit.

## What this changes. Five of the report's seven open items now have a result

| Report, Section 12 | Status now |
|---|---|
| No optimal onset is proved | Terminal mass of a fixed-scale smoother: the largest onset (Theorem 1). Staying in the bridge: H√(β / artanh β) (Theorem 2). S-PL: 2a / (κ + √(κ² + 2q_τ)) (Theorem 3) |
| Exact comparison (22) for small ρ/H | Every ρ and every symmetric bridge, on one split (Corollary 1.1) |
| Path bound decays by Λ = 6.86, certificate needs m ≥ 94 | Exact per-level factor 1.979, limit reached by m = 10 (Theorem 4) |
| Higher dimensions | Theorem 1 holds for two atoms in any dimension, for any centrally symmetric kernel |
| Learned scores | Gain integral bounds on terminal bridge mass (Proposition 5) |
| Adaptive nearest-pair switching | Open. My C4 measured pair changes in 31% to 58% of trajectories |
| Coarse loss in the onset | Conjecture 6 for separated parents, monotone in all 24 sampler groups |

## Many competitors. One random energy model gives the law constant 1.03 and the fall of the fine window with dimension within 0.04

The results so far concern one split. The experiments also measure things that depend on how many images compete at once. These are the law constants of T6, the fall of the fine window with dimension in B2, the filling of the ramp in T4 rule 2 and the interpolation plateau of Gate 2. The model below covers all four.

**Simplex model.** A source y₀ and K competitors y₁ to y_K sit at equal mutual distance D = 2h. The onset state is x = y₀ + rz. Put s = D/r and u_j = (y_j − y₀)/D. The u_j have pairwise inner products ½. So z·u_j = (G₀ + G_j)/√2 with G₀, G₁, …, G_K independent standard normals. The log-odds of y_j against y₀ is

ℓ_j = −s²/2 + s(G₀ + G_j)/√2,

and the source share is w₀ = 1 / (1 + Σ_j e^{ℓ_j}). The team's window at level q is the r at which E w₀ crosses q. The T6 law replaces Σ_j e^{ℓ_j} by its mean over the G_j at G₀ = 0. That mean is K e^{−s²/4}, which is the weight exp(−d²/4r²) on each competitor.

**Lemma 3 (windows are crossings).** Draw the source I uniformly from the training set and put X_t = y_I + √t z. Let ℓ(I) be any label of the source, such as its index, class or group, and let W(x) be the posterior law of that label. Then the team's curve E W_{ℓ(I)}(X_t) is nonincreasing in t.

*Proof.* Given X_t the label has law W(X_t), so E W_{ℓ(I)}(X_t) = E Σ_c W_c(X_t)². For s < t, X_t = X_s + √(t − s) z′ with z′ independent, so ℓ(I) → X_s → X_t is a Markov chain and W(X_t) = E[W(X_s) | X_t]. The map w ↦ Σ_c w_c² is convex. Jensen gives E Σ_c W_c(X_t)² ≤ E Σ_c W_c(X_s)². ∎

So each of the team's windows is the crossing of a curve that never rises, and bisection on it is well defined. This holds for any training set, at every level of the hierarchy, and in the simplex model, where every source sees the same picture.

## Theorem 7. With K competitors the fine window tends to a sharp threshold at h/√(ln K), and the law sits 1.03 to 1.06 below it

**Theorem 7.** Put r_K = D / (2√(ln K)) = h / √(ln K).

1. If r/r_K < 1 is fixed, E w₀ → 1 as K → ∞. If r/r_K > 1 is fixed, E w₀ → 0.
2. The law crosses q at h / √(ln K + ln(q / (1 − q))). For every fixed q this is r_K(1 + o(1)).
3. At q = ½ the true window is never below the law's, for every K.

*Proof.* Part 1. Put t = s/√2 and η = r_K/r, so t = η√(2 ln K). The free energy of the random energy model gives, in probability,

(1 / ln K) · ln Σ_j e^{tG_j} → 1 + η² for η ≤ 1, and → 2η for η ≥ 1.

The term sG₀/√2 is of order √(ln K), so it vanishes after division by ln K. With s² = 4η² ln K,

(1 / ln K) · ln Σ_j e^{ℓ_j} → −2η² + 1 + η² = 1 − η² for η ≤ 1, and → 2η(1 − η) for η ≥ 1.

The limit is positive for η < 1 and negative for η > 1. So Σ_j e^{ℓ_j} tends to ∞ or to 0 in probability, and w₀ tends to 0 or 1. Bounded convergence gives the claim for E w₀.

Part 2. K e^{−s²/4} = (1 − q)/q gives s² = 4[ln K + ln(q/(1 − q))].

Part 3. Fix G₀. The map S ↦ 1/(1 + S) is convex. Jensen over the G_j gives E[w₀ | G₀] ≥ 1 / (1 + K e^{−s²/4} e^{sG₀/√2}). At the law's crossing K e^{−s²/4} = 1. The right side is then 1/(1 + e^{sG₀/√2}), whose mean over the symmetric G₀ is exactly ½. So E w₀ ≥ ½ at the law's window. E w₀ does not rise with r (Lemma 3), so the true window lies at or above it. ∎

The window sits at the freezing point of the random energy model. For r above r_K the competitor sum is self-averaging and equals its annealed value. That is why the law, which is annealed, finds the threshold. For r below r_K the sum is carried by its largest term, and the annealed value overcounts it by (1 − η)² ln K in the exponent. At finite K that overcount reaches the threshold and sets the constant of the law.

| Competitors K | 99 | 127 | 299 | 999 | 2,999 | 5,999 |
|---|---|---|---|---|---|---|
| True window / law window, q = ½ | 1.064 | 1.061 | 1.052 | 1.043 | 1.037 | 1.034 |
| (ratio − 1) · ln K | 0.29 | 0.29 | 0.29 | 0.29 | 0.30 | 0.29 |

So the constant is close to 1 + 0.3 / ln K over this range of K. The threshold sharpens slowly, at the rate of √(ln K).

| E w₀ at r / r_K | 0.8 | 0.9 | 1.0 | 1.1 | 1.25 |
|---|---|---|---|---|---|
| K = 10 | 0.768 | 0.675 | 0.589 | 0.514 | 0.424 |
| K = 100 | 0.830 | 0.703 | 0.575 | 0.461 | 0.325 |
| K = 1,000 | 0.867 | 0.723 | 0.564 | 0.420 | 0.257 |
| K = 10,000 | 0.895 | 0.741 | 0.558 | 0.391 | 0.210 |

**The law constants of T6.** The constant c(K, q) is the true window over the law window in the simplex model.

| Level | Crossing q | Competitors in my data | c(K, q) | Measured constant |
|---|---|---|---|---|
| Fine | ½ | 99 to 5,999 images per class | 1.03 to 1.06 | 1.03 on both families |
| Class | 0.625 | 1 to 3 sibling classes | 1.26 (K = 1), 1.12 (K = 3) | 1.13 on images, 1.16 on hierarchies |
| Group | 0.75 | 1 other group | 1.14 | 1.13 on images, 1.16 on hierarchies |

Part 3 explains the sign at the fine level. The measured fine window sits at or above the law in all 27 sets with one fine scale. It falls below only in the two hierarchies with spread fine gaps, at 0.87 and 0.90, where the competitors are not equidistant. The size matches at the fine level and within 0.02 at the group level. At the class level the measured constant lies inside the range of the model. There a competitor is a class of many images, not one point.

**Checks.** Script `theory_ext2_check.py rem`. Monte Carlo of E w₀ with 8,000 to 400,000 onset draws and 32 bisection steps in s. The tables use independent draws per cell, with errors of at most 0.0005. Measured constants from `out/gate2_points.json`, 91 windows.

## Corollary 7.1. An i.i.d. cloud reproduces the fall of the fine window with dimension within 0.04 from 4 to 64 dimensions

**Corollary 7.1.** Draw N points i.i.d. from N(0, I_d). As d → ∞ with N fixed, the fine window over the nearest-neighbour half-gap tends to the simplex value with K = N − 1. At N = 128 that value is 2/s(127) = 0.482.

*Proof.* By the law of large numbers |y_i − y_j|² / 2d → 1 and (y_j − y₀)·(y_k − y₀) / 2d → ½. The share w₀ depends on the configuration only through these inner products and the projections of z on the u_j. Those projections are Gaussian with the limiting covariance. So E w₀(r), with r in units of the typical gap, converges to the simplex curve for every r. The crossings converge because the simplex curve crosses ½ with nonzero slope. ∎

| Dimension | 2 | 4 | 8 | 16 | 32 | 64 | 256 | 1,024 | 4,096 |
|---|---|---|---|---|---|---|---|---|---|
| Fine window / NN half-gap, cloud of 128 | 1.33 | 1.02 | 0.81 | 0.71 | 0.63 | 0.59 | 0.53 | 0.50 | 0.49 |
| Fine window / NN half-gap, measured (B2) | 1.51 | 0.98 | 0.81 | 0.68 | 0.62 | 0.58 | | | |
| NN distance / typical distance, cloud | 0.10 | 0.27 | 0.46 | 0.61 | 0.73 | 0.80 | 0.90 | 0.95 | 0.98 |

The B2 sweep uses a 2 × 2 hierarchy with 128 images per class. One class alone, as a structureless cloud, gives its fine window within 0.04 from 4 to 64 dimensions. Each column is one cloud. Over 12 clouds the spread is 0.03 at d = 4, and d = 2 gives 1.30 to 1.62. The fall has one cause. As d grows the nearest neighbour stops being special, all 127 classmates compete, and the window drops from above the half-gap toward h/√(ln 127).

FashionMNIST sits at 0.67 half-gaps with 100 images per class and 0.59 with 6,000 (C5). In the simplex model that is K = 15 and K = 29. So on images a few dozen classmates compete at the fine window, not thousands, and 60 times more data less than doubles them.

**Checks.** Script `theory_ext2_check.py cloud`. 128 points, 2,048 onset draws per dimension, bisection on the crossing.

## Theorem 8. The noise picks the partner, so the ramp fills from Φ(−κ) toward 1 as competitors grow

S-PL below the onset uses the two nearest images at the onset. At small onsets the nearest image is the source (C4 found this in 100% of trajectories). Since every competitor is at distance D,

|x − y_j|² = r₀²|z|² + D² − 2r₀D z·u_j,

so the partner is the competitor with the largest z·u_j. The position of the onset state along the partner gap, in units of r₀, is G* = (G₀ + M_K)/√2, where M_K is the largest of G₁ to G_K. The state is in the ramp when κ < G* < D/r₀ − κ.

**Theorem 8.** As D/r₀ → ∞ the ramp share tends to

R_K(κ) = P(G* > κ) = 1 − E[Φ(√2κ − G₀)^K].

R_1(κ) = Φ(−κ). R_K rises strictly with K and tends to 1.

*Proof.* P(M_K < m) = Φ(m)^K, so P(G* ≤ κ) = E P(M_K ≤ √2κ − G₀ | G₀). M_K is strictly stochastically increasing in K and tends to ∞ almost surely. ∎

| K | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| R_K(0.5) | 0.31 | 0.45 | 0.60 | 0.73 | 0.82 | 0.89 | 0.93 | 0.96 | 0.98 |
| R_K(1) | 0.16 | 0.26 | 0.37 | 0.50 | 0.62 | 0.72 | 0.80 | 0.86 | 0.91 |

On FashionMNIST the competitors are not equidistant. So I read one effective K per onset from the measured κ = 0.5 share of run C2, then predict the κ = 1 share with no free parameter.

| Onset | 0.35 | 0.78 | 1.32 | 1.72 | 2.24 | 2.92 |
|---|---|---|---|---|---|---|
| Ramp share, κ = 0.5, measured | 0.46 | 0.67 | 0.82 | 0.90 | 0.95 | 0.97 |
| Effective K | 2.1 | 5.7 | 16 | 37 | 96 | 191 |
| Ramp share, κ = 1, predicted | 0.26 | 0.44 | 0.61 | 0.74 | 0.84 | 0.89 |
| Ramp share, κ = 1, measured | 0.32 | 0.51 | 0.69 | 0.78 | 0.85 | 0.87 |

The prediction is within 0.08 at every onset and within 0.05 from onset 1.72 up. The effective number of competitors grows from 2 to 191 across the table. The noise reaches more neighbours as the onset grows, and the most aligned one becomes the partner.

**Checks.** Script `theory_ext2_check.py ramp`, 200,000 draws per K.

## Theorem 9. With many competitors S-PL interpolates every state from τ fine windows up, and the peak moves from 0.39 to 1.13 fine windows as K grows from 2 to 127

S-PL sends the onset state along the gap of its two nearest images (T2). Score each competitor against the source by S_j = (|x − y₀|² − |x − y_j|²) / 2h², and give the source the score 0. In the simplex model S_j = √2 ξ(G₀ + G_j) − 2 with ξ = r₀/h. For a pair (a, b) with midpoint m and unit gap vector e, |x − y_a|² − |x − y_b|² = 2D(x − m)·e. So the onset sits t = −(S_top − S_second)/2 half-gaps from the midpoint, on the side of the nearest image. S-PL sends it to clip(t / (1 − κξ), −1, 1). It is an interpolant when it ends more than τ half-gaps from both images. The copy ratio 0.025 of the experiments is τ = 0.05.

**Theorem 9.** Fix κ and τ ∈ (0, 1), and put θ = r₀/r_K. As K → ∞ the interpolation share at θr_K tends to 0 for θ < τ and to 1 for θ > τ.

*Proof.* The two largest competitor scores come from M₁ > M₂, the two largest of G₁ to G_K. M₁/√(2 ln K) → 1, and M₁ − M₂ → 0 in probability. With ξ = θ/√(ln K) this gives S₁, S₂ → 2θ − 2, S₁ − S₂ → 0 and κξ → 0. The state is an interpolant when S_top − S_second < 2(1 − τ)(1 − κξ).
- θ < 1. Both scores tend to 2θ − 2 < 0. The source is nearest, the pair is (y₀, partner), and S_top − S_second = −S₁ → 2 − 2θ. The condition reads θ > τ.
- θ > 1. Both scores tend to 2θ − 2 > 0. With probability tending to 1 the pair is the top two competitors, and S₁ − S₂ → 0.
- θ = 1. All three scores tend to 0, so the gap between the top two does too. ∎

So in the limit the plateau of S-PL starts at τ fine windows and does not end inside any fixed multiple of the window. Above the fine window the source leaves the pair. The onset state then sits near the midpoint of its two nearest competitors, which is a deep blend.

The limit sets in slowly, at the rate of √(ln K). With κ = 0.5 and τ = 0.05 the model gives these shares.

| I at θ r_K | θ = 0.04 | 0.06 | 0.1 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| K = 10² | 0.038 | 0.260 | 0.613 | 0.921 | 0.940 | 0.859 | 0.115 |
| K = 10⁴ | 0.019 | 0.353 | 0.839 | 0.996 | 0.998 | 0.996 | 0.751 |
| K = 10⁸ | 0.007 | 0.492 | 0.975 | 1.000 | 1.000 | 1.000 | 0.991 |
| K = 10¹⁶ | 0.001 | 0.677 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| K = 10³² | 0.000 | 0.866 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

At finite K the plateau has a top. Its location in fine windows grows with K.

| K | 2 | 3 | 7 | 15 | 31 | 63 | 127 | 1,023 | 5,999 |
|---|---|---|---|---|---|---|---|---|---|
| Fine window (half-gaps) | 1.51 | 1.15 | 0.82 | 0.67 | 0.59 | 0.53 | 0.48 | 0.40 | 0.35 |
| Peak, κ = 0.5 (half-gaps) | 0.60 | 0.59 | 0.58 | 0.57 | 0.57 | 0.55 | 0.54 | 0.53 | 0.50 |
| Peak, κ = 0.5 (fine windows) | 0.39 | 0.51 | 0.71 | 0.85 | 0.97 | 1.05 | 1.13 | 1.31 | 1.43 |
| I at the peak, κ = 0.5 | 0.425 | 0.512 | 0.675 | 0.792 | 0.869 | 0.919 | 0.952 | 0.990 | 0.998 |
| Peak, κ = 1 (fine windows) | 0.33 | 0.43 | 0.60 | 0.72 | 0.83 | 0.90 | 0.98 | 1.15 | 1.27 |
| I at the peak, κ = 1 | 0.236 | 0.299 | 0.446 | 0.579 | 0.691 | 0.776 | 0.843 | 0.951 | 0.983 |
| Source nearest at the peak, κ = 0.5 | 0.92 | 0.89 | 0.82 | 0.75 | 0.66 | 0.58 | 0.50 | 0.30 | 0.21 |
| Source in the pair at the peak, κ = 0.5 | 0.99 | 0.98 | 0.93 | 0.87 | 0.79 | 0.72 | 0.63 | 0.40 | 0.28 |

At K = 2 the source is the nearest image at the peak in 92% of states and in the pair in 99%, and the peak sits at 0.60 half-gaps. That is the isolated pair of T1, whose closed form gives 0.60. As K grows the peak drifts from 0.60 to 0.50 half-gaps while the fine window falls toward h/√(ln K). So the peak moves up in fine-window units, and I at the peak rises toward 1.

This is the B2 dimension trend. Corollary 7.1 maps each dimension to an effective K through its fine window: K ≈ 2 at d = 2, 7 at d = 8, 15 at d = 16 and 31 at d = 64.

| Dimension, measured (B2) | 2 | 8 | 16 | 64 |
|---|---|---|---|---|
| Effective K from the fine window | 2 | 7 | 15 | 31 |
| Peak / fine window, κ = 0.5, model | 0.39 | 0.71 | 0.85 | 0.97 |
| Peak / fine window, κ = 0.5, measured | 0.53 | 1.10 | 1.25 | 1.25 |
| Peak / fine window, κ = 1, model | 0.33 | 0.60 | 0.72 | 0.83 |
| Peak / fine window, κ = 1, measured | 0.34 | 0.91 | 1.01 | 1.02 |
| I at the peak, κ = 0.5, model | 0.43 | 0.68 | 0.79 | 0.87 |
| I at the peak, κ = 0.5, measured | 0.35 | 0.60 | 0.77 | 0.83 |

The model has no classes. So it counts every blend as an interpolant and sits above the measured I, by 0.02 to 0.08. Its peak sits below the measured one, by 0.01 fine windows at d = 2 with κ = 1 and by up to 0.40 elsewhere. At K = 31 the plateau is flat, with I at 0.869 at the fine window and 0.852 at 1.25 fine windows. At K = 7 and 15 it is not. I falls from 0.675 to 0.543 and from 0.792 to 0.741 by 1.25 fine windows. So at d = 8 and 16 the model misplaces the peak by 0.3 to 0.4 fine windows.

**Checks.** Script `theory_ext2_check.py peak`. M₁ and M₂ drawn exactly from their joint law, 400,000 draws per K, 1,200 onsets. Fine windows from the crossing of Theorem 7.


## Proposition 10. The team's windows are the levels at which a reverse SDE returns to its source half the time

**Proposition 10.** Run the reverse SDE of the exact score of p̂ from a state x at noise level r down to 0. It ends at y_j with probability w_j(x) = softmax_j(−|x − y_j|² / 2r²).

*Proof.* The reverse SDE has the path law of the forward noising process read backwards (Anderson 1982). So its end point, given the start x, has the law of X₀ given X_r = x. For the empirical law p̂ that is the posterior over the training points, w_j(x). ∎

Two consequences follow.

1. **The windows are return levels.** The fine window is the onset at which a reverse SDE, restarted from a noised training image, returns to that same image with probability ½ on average. The class and group windows are the levels at which it keeps the class with probability 0.625 and the group with probability 0.75. So the team's posterior windows measure what the exact stochastic sampler forgets.
2. **Doubt is the early commitment of an SDE completion.** Let c be the class of the nearest image at the onset. If the exact completion runs as an SDE, the probability that it ends outside c is 1 − W_c(x), with W_c the class weight. Its mean is the doubt row of T4 rule 3, with no sampling. The measured early commitment uses an ODE completion. It sits below doubt at all seven onsets, for example 0.068 against 0.237 at onset 3.50. So doubt is exact for an SDE completion and an upper limit at every measured onset for the ODE.

**Checks.** Script `theory_ext2_check.py sde`. Six points in 8 dimensions, 20,000 reverse SDE paths with 3,000 steps from each of three starts. The end frequencies match w_j(x) within 0.0015, 0.0003 and 0.0031. The Monte Carlo error is 0.0034.

## Proposition 11. The escape picture of T8 predicts the SDE fall within 0.004 at all four κ

T8 models one coordinate near a training point under the SDE. In v = (x − y)/σ and τ = ln(1/σ) it is the diffusion dv = −U′(v) dτ + √2 dB with

U(v) = v²/2 on v ≥ −κ, and U(v) = κ² − (v + 2κ)²/2 on v < −κ.

The core is a well with curvature 1. The barrier top sits at −2κ with height κ² and curvature −1.

**Proposition 11.** Let T(κ) be the mean time to reach −2κ from 0, and λ₁(κ) the principal eigenvalue of −(d²/dv² − U′ d/dv) with absorption far down the ramp. Then

T(κ) = ∫_{−2κ}^{0} e^{U(y)} ∫_{y}^{∞} e^{−U(w)} dw dy,

and 1/(2T) ~ λ₁ ~ e^{−κ²}/2π as κ → ∞. If the core mass 1 − I empties at the escape rate λ₁, the SDE interpolation rate falls by (1 − I)(1 − 4^{−λ₁}) / ln 4 per factor e of copy tolerance between 0.2a and 0.05a, with I at tolerance 0.2a.

*Proof.* The formula for T is the mean first-passage time of a one-dimensional diffusion with a reflecting end at +∞. Laplace's method on both integrals gives T ~ π e^{κ²}. For a high barrier half of the particles that reach the top go on into the ramp, so 1/(2T) is Kramers' rate with unit curvatures, and λ₁ has the same limit. The surviving core mass decays as e^{−λ₁τ}, so I(τ) = 1 − (1 − I₀)e^{−λ₁τ}, and the fall follows over Δτ = ln 4. ∎

| κ | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| Escape rate λ₁ | 0.244 | 0.164 | 0.062 | 0.003 |
| Passage rate 1/(2T) | 0.645 | 0.252 | 0.066 | 0.003 |
| Kramers rate e^(−κ²)/2π | 0.150 | 0.124 | 0.059 | 0.003 |
| Predicted fall per factor e | 0.130 | 0.107 | 0.052 | 0.003 |
| Measured fall per factor e (T8) | 0.134 | 0.106 | 0.054 | 0.005 |

The predicted fall is within 0.004 of the measured one at all four κ. From κ = 1 the escape rate is within 5% of Kramers. At κ ≤ 0.5 the barrier is at most 0.25, and the escape rate is 1.3 to 1.6 times Kramers. There 1/(2T) is not the escape rate. From the top, only 28% to 41% of particles run off before returning to the core, against half for a high barrier.

**Checks.** Script `theory_ext2_check.py kramers`. Adaptive quadrature for T. Finite differences for λ₁, unchanged to 4 digits when the absorbing wall moves from 8 to 12 past the top.

## Proposition 12. The exact gain falls from 100 to 1 below the fine window, and the 22 trained nets, whose gain stays below 3, leave it at 1.05 to 1.40 fine windows

D4 and D5 find the onset of a trained net by scanning down from high noise. It is the first level at which the net's gain along a nearest gap, after agreeing with the exact gain within a factor 2, leaves it by more. Over 22 nets the onset sits at 1.05 to 1.40 fine windows. It holds still over 10 training checkpoints, 4 weight decays, 3 widths and 3 initialisation seeds, and follows the fine window as data grow. Proposition 12 says why.

The probe is the midpoint m of a training image y₀ and its nearest image y₁, at half-gap h, plus noise rz orthogonal to the gap direction ê. The gain is g = ê·J·ê, with J the Jacobian of the exact denoiser. Put u = h/r.

**Proposition 12.** (i) At the probe the two images have equal posterior weight w₀ = w₁, and

g ≥ u² (w₀ + w₁),

with equality when every other training image is as far from y₀ as from y₁.

(ii) In the simplex model with K competitors the gain at the probe is

g = u² · 2 / (2 + Σ_{k=2}^{K} exp(−u² + √2 u Z_k − u G₀)),

with G₀ and the Z_k independent standard normals.

(iii) If a net's gain agrees with g within a factor 2 at some noise above r and is below g/2 at r, its onset is at r or above.

*Proof.* (i) The noise is orthogonal to y₁ − y₀, so |m + rz − y₀| = |m + rz − y₁| and the two log-odds are equal. The Jacobian of the exact denoiser is the posterior covariance over r² (B5). Put a_k = ê·(y_k − m), so a₀ = −h and a₁ = h. Then r²g = Σ w_k a_k² − (Σ w_k a_k)². The pair's terms cancel in the mean, since w₀ = w₁. By Cauchy–Schwarz the square of the remaining mean is at most (Σ_{k≥2} w_k)(Σ_{k≥2} w_k a_k²) ≤ Σ_{k≥2} w_k a_k². So r²g ≥ h²(w₀ + w₁). Equal distances give a_k = 0 for k ≥ 2, and equality.

(ii) Put y_i = √2 h e_i, so the mutual distance is 2h. Then m = (h/√2)(e₀ + e₁), |m − y_k|² = 3h² and a_k = 0 for k ≥ 2. Noise orthogonal to ê has z₀ = z₁ = G₀/√2 with G₀ standard normal, and free z_k = Z_k. The log-odds of y_k against y₀ is (|m − y₀|² − |m − y_k|²)/2r² + z·(y_k − y₀)/r = −u² + √2 u Z_k − u G₀. Equality in (i) gives the formula.

(iii) Scanning down from the agreeing level, the first level at which the two gains part lies at r or above. ∎

At small noise w₀ + w₁ → 1 and g → u², which is 100 at 0.15 fine windows. The competitors take the pair's mass in a random energy transition at the fine window (Theorem 7). So the exact gain falls from about 100 to 1 between 0.15 and 0.9 fine windows. A trained net's gain stays between 0.01 and 3 over the whole range. That is a measurement and not part of the proposition. At 0.8 to 0.9 fine windows every one of the 22 nets sits below the exact gain by a factor 2.8 or more, so (iii) puts every onset above that level. Above each measured onset the two measured gains agree within a factor 1.8. So the net leaves the exact score during the last part of the exact fall.

**Checks.** Script `theory_ext2_check.py probe`. I read K for each data size from its fine window over the half-gap, as in Corollary 7.1. It is 16 at 100 images per class, 17 at 300, 23 at 1,000 and 29 at 3,000 and 6,000. Nothing else is fitted. The measured gains are the D4 and D5 probes, 256 pairs each.

| Noise / fine window, 6,000 per class | 0.17 | 0.33 | 0.64 | 0.90 | 1.26 | 1.76 |
|---|---|---|---|---|---|---|
| Exact gain, probe | 95.4 | 26.4 | 4.66 | 0.64 | 0.20 | 0.10 |
| Exact gain, posterior variance | 103 | 27.0 | 4.67 | 0.64 | 0.20 | 0.10 |
| Exact gain, model | 100 | 26.2 | 2.72 | 0.46 | 0.15 | 0.07 |

| Noise / fine window, 100 per class | 0.15 | 0.29 | 0.57 | 0.80 | 1.12 | 1.56 |
|---|---|---|---|---|---|---|
| Exact gain, probe | 93.1 | 25.8 | 5.81 | 1.72 | 0.40 | 0.15 |
| Exact gain, posterior variance | 101 | 26.4 | 5.83 | 1.71 | 0.40 | 0.15 |
| Exact gain, model | 101 | 26.5 | 4.76 | 0.97 | 0.29 | 0.12 |

The probe takes a central difference with step 0.05r, which reads the exact gain 7% to 8% low at the lowest level. Below 0.5 fine windows the model is within 12% of the exact posterior variance at all five sizes. The exact gain falls through 1 at 0.80 to 0.83 fine windows in the model and at 0.86 to 0.96 measured.

For the onset I keep each net's measured gain and replace the measured exact gain by the model.

| Net | Images per class | K | Onset, measured | Onset, model | Model onset, net gain doubled | Model onset, net gain halved |
|---|---|---|---|---|---|---|
| General U-Net | 100 | 16 | 1.33 | 1.05 | 0.75 | 2.24 |
| Regularised U-Net | 100 | 16 | 1.37 | 1.13 | 0.84 | 2.11 |
| Memorising U-Net, 10 checkpoints | 100 | 16 | 1.24 to 1.32 | 0.98 to 1.08 | 0.68 to 0.78 | 2.04 to 2.52 |
| General U-Net | 300 | 17 | 1.08 | 1.07 | 0.80 | 1.92 |
| General U-Net | 1,000 | 23 | 1.12 | 1.00 | 0.79 | 1.56 |
| General U-Net | 3,000 | 29 | 1.06 | 0.91 | 0.77 | 1.24 |
| General U-Net | 6,000 | 29 | 1.05 | 0.90 | 0.77 | 1.26 |

The model puts all 16 onsets at 0.90 to 1.13 fine windows, 0.01 to 0.28 below the measured ones. Three consequences follow.

1. **The onset is pinned from below.** Doubling every gain of every net lowers the model onset only to 0.68 to 0.84 fine windows, because the exact gain rises 100-fold below the window. Halving every gain raises it to 1.2 to 2.5, since above the window the measured gains differ by less than a factor 1.8.
2. **Training below the window cannot move it.** Over the 10 checkpoints the net's gain at 0.15 fine windows rises from 1.57 to 2.93. The exact gain there is 93, so the net has left it by a factor 31 or more at every checkpoint. At 1.12 fine windows the net's gain stays at 0.16 to 0.18. The model onset stays at 0.98 to 1.08 and the measured one at 1.24 to 1.32.
3. **Data move it with the fine window.** Over the five data sizes the model onset stays at 0.90 to 1.07 fine windows, so in absolute noise it falls with the fine window. The measured onset does the same from 300 up, at 1.05 to 1.12. At 100 per class the measured onset jumps to 1.22 to 1.40, and the model does not follow. All 17 nets there sit 0.18 to 0.28 above the model, against 0.01 to 0.16 from 300 up.

**On the training sets.** Script `prop12_real.py`. It computes the exact posterior at the same 256 probes and 12 levels on each of the five sets. The two probe images' weights agree to 10⁻¹¹. No probe at any level falls below the bound, in 15,360 cases.

| Images per class | 100 | 300 | 1,000 | 3,000 | 6,000 |
|---|---|---|---|---|---|
| Level near the window (fine windows) | 0.80 | 0.81 | 0.86 | 0.90 | 0.90 |
| Pair mass there | 0.52 | 0.33 | 0.21 | 0.16 | 0.12 |
| Share of the gain off the pair term there | 0.07 | 0.15 | 0.22 | 0.27 | 0.32 |
| Level above the window (fine windows) | 1.12 | 1.14 | 1.21 | 1.26 | 1.26 |
| Pair mass there | 0.14 | 0.06 | 0.03 | 0.02 | 0.02 |
| Share of the gain off the pair term there | 0.34 | 0.55 | 0.69 | 0.78 | 0.83 |
| Onset of the general U-Net, pair term alone | 1.02 | 1.03 | none | none | 0.87 |
| Onset of the general U-Net, model | 1.05 | 1.07 | 1.00 | 0.91 | 0.90 |
| Onset of the general U-Net, full exact gain | 1.33 | 1.08 | 1.12 | 1.06 | 1.05 |

Below 0.65 fine windows the pair term carries at least 98% of the gain. Above the window the rest takes over. It is the spread along the gap of images off the pair's bisector, which the simplex model sets to zero. With the pair term alone the onsets sit at 0.87 to 1.06 fine windows in 19 of the first 21 nets, where the model puts them. In the other two the pair term is never within a factor 2 of the net's gain. So the model's onsets sit low because it lacks this spread.

The jump at 100 per class comes from the pair term. At 1.12 fine windows the pair there still holds 0.14 of the mass, and the model with K = 16 gives 0.16. With the spread on top, the exact gain there is 2.3 to 2.7 times the net's gain. On the larger sets the pair has lost most of its mass by 1.14 to 1.26 fine windows, and the exact gain there stays within a factor 1.7 of the net's.

## Proposition 13. A Gaussian mixture contracts inside each component, and one Gaussian per class gives the U-Net's onset within 0.08 fine windows from the data alone

Proposition 12 takes each net's measured gain as given. Proposition 13 replaces it by a closed form. The reference is the denoiser of a Gaussian mixture Σ_j π_j N(μ_j, Σ_j). With one component per class it is a Wiener filter inside each class. With one component per image and Σ_j = 0 it is the exact score.

**Proposition 13.** At noise level r put A_j = Σ_j (Σ_j + r²I)⁻¹ and D_j(x) = μ_j + A_j (x − μ_j), and let w_j(x) be the posterior weight of component j.

(i) *Total gain.* The Jacobian of the mixture denoiser is

J = Σ_j w_j A_j + Cov_w(D_j) / r².

Along a unit direction e the gain is g = Σ_j w_j e·A_j e + Var_w(e·D_j) / r², and the first term is below 1.

(ii) *One Gaussian.* Let Σ have eigenpairs (λ_i, v_i). Then g(r) = Σ_i (e·v_i)² λ_i / (λ_i + r²) < 1 in every direction at every level. The ODE from a state x at r₀ ends at

μ + Σ^(1/2) (Σ + r₀²I)^(−1/2) (x − μ).

(iii) *Copy distance.* Let the onset state be y + r₀z with z standard normal. Under the tail of (ii) the output's mean squared distance from y is Σ_i [(1 − b_i)² (v_i·(y − μ))² + r₀² b_i²], with b_i² = λ_i / (λ_i + r₀²). Averaged over y with covariance Σ it is Σ_i [λ_i (1 − b_i)² + r₀² b_i²].

*Proof.* (i) The denoiser is D = Σ_j w_j D_j, and ∇D_j = A_j. Component j has score (D_j − x)/r² at level r, so ∇w_j = w_j (D_j − D)/r². Summing gives the formula. The eigenvalues of A_j are λ/(λ + r²) < 1. (ii) is (i) with one component. In the eigenbasis the ODE dx/dr = (x − D)/r reads da_i/dr = a_i r/(λ_i + r²), so a_i(r) is proportional to √(λ_i + r²). (iii) With B = Σ^(1/2)(Σ + r₀²I)^(−1/2), the output minus y is (B − I)(y − μ) + r₀Bz. ∎

With Σ_j = 0 and one component per training image, (i) is the posterior variance over r², and Proposition 12 (i) is its bound for two images. So (i) splits any mixture's gain into a part inside the components, which always contracts, and a part between them. A gain above 1 along a gap needs at least two components with weight whose denoisers differ along the gap.

**Checks.** Script `theory_ext2_check.py mix`. For a random mixture of 5 components in 12 dimensions the Jacobian matches (i) within 3·10⁻¹⁵ at 40 states. The integrated ODE of one Gaussian matches (ii) within 4·10⁻⁹.

**The U-Net's gain.** Script `wiener_gain.py`, on the probes of D4 and D5. I fit one Gaussian to each class of the training set, with no training.

| Noise / fine window, 6,000 per class | 0.17 | 0.33 | 0.64 | 0.90 | 1.26 | 1.76 | 2.46 |
|---|---|---|---|---|---|---|---|
| General U-Net | 0.80 | 0.55 | 0.32 | 0.23 | 0.15 | 0.09 | 0.06 |
| One Gaussian per class | 0.66 | 0.46 | 0.26 | 0.19 | 0.13 | 0.09 | 0.06 |
| One pooled Gaussian | 0.60 | 0.39 | 0.22 | 0.15 | 0.11 | 0.07 | 0.05 |

| Noise / fine window, 100 per class | 0.15 | 0.29 | 0.57 | 0.80 | 1.12 | 1.56 | 2.19 |
|---|---|---|---|---|---|---|---|
| Regularised U-Net | 0.85 | 0.59 | 0.31 | 0.21 | 0.15 | 0.09 | 0.06 |
| One Gaussian per class | 0.76 | 0.54 | 0.32 | 0.22 | 0.15 | 0.09 | 0.06 |
| General U-Net | 2.20 | 1.48 | 0.56 | 0.30 | 0.16 | 0.09 | 0.06 |
| Memorising U-Net | 2.93 | 2.10 | 0.80 | 0.36 | 0.18 | 0.10 | 0.06 |

The regularised U-Net is the per-class Gaussian along the gaps. Their gains agree within 12% from 0.15 to 2.19 fine windows. The general U-Nets trained on 1,000 images per class or more sit a factor 1.09 to 1.26 above it up to 1.26 fine windows. Γ of the per-class Gaussian is −2.07 to −2.23 at the five data sizes. The regularised net has −1.97 and the general nets −1.67 to −1.86. The two nets that stretch join the Gaussian only above the fine window.

**The onset from the data alone.** I take the exact gain from the posterior variance and the net's gain from the per-class Gaussian. Their factor-2 departure needs no trained net.

| Images per class | 100 | 300 | 1,000 | 3,000 | 6,000 |
|---|---|---|---|---|---|
| Onset from the data (fine windows) | 1.36 | 1.14 | 1.16 | 1.14 | 1.12 |
| Onset of the general U-Net | 1.33 | 1.08 | 1.12 | 1.06 | 1.05 |

The five onsets agree within 0.08 fine windows, and the jump at 100 per class is there. At 100 per class the regularised net sits at 1.37 and the 10 memorising checkpoints at 1.24 to 1.32, against 1.36.

**The tail.** Script `fmnist_wiener.py`. I run the switched sampler with the exact score above the onset and the per-class Gaussian below, on the starts and noise of D2x. So each output pairs with an output of the regularised U-Net. 100 images per class, 400 trajectories.

| Onset (fine windows) | 0.15 | 0.24 | 0.39 | 0.62 | 1.00 | 1.61 |
|---|---|---|---|---|---|---|
| I, Gaussian tail | 0.86 | 0.81 | 0.75 | 0.66 | 0.56 | 0.52 |
| I, regularised U-Net | 0.89 | 0.84 | 0.77 | 0.67 | 0.57 | 0.50 |
| L, Gaussian tail | 0.14 | 0.19 | 0.25 | 0.34 | 0.45 | 0.48 |
| L, regularised U-Net | 0.12 | 0.17 | 0.24 | 0.34 | 0.44 | 0.50 |
| Copy ratio, Gaussian tail | 0.39 | 0.54 | 0.71 | 0.85 | 0.98 | 1.06 |
| Copy ratio, regularised U-Net | 0.40 | 0.53 | 0.67 | 0.81 | 0.90 | 0.95 |
| Copy ratio, formula (iii) | 0.40 | 0.56 | 0.74 | | | |

A tail with no training gives the U-Net's I and L within 0.06 at all 16 onsets. Neither tail makes a copy. Formula (iii), divided by the gap 2h, gives the copy ratio of both tails within 0.07 up to 0.4 fine windows. Above that the nearest image is no longer the source and the ratio saturates near 1. The match is in law and not image by image. A paired output of the two tails sits 0.93 to 1.01 nearest-image distances apart.

## Proposition 14. Two modes stretch along their gap only when their centres sit farther apart than their spread along it

Proposition 13 splits a mixture's gain into a part inside the components, always below 1, and the variance between them. Proposition 14 says when the part between them wins. It is the step between one Gaussian per class, which contracts, and the exact score, which stretches without limit.

**Proposition 14.** Take two Gaussian modes N(m ± δê, Σ) with equal weights, and suppose Σê = s²ê. At x = m + rz with z orthogonal to ê, the gain along ê is

g(r) = s² / (s² + r²) + δ² r² / (s² + r²)².

So g(r) > 1 exactly when r² < δ² − s². Between levels r_lo and r_hi, with u = r²,

Γ = ln[(s² + u_lo) / (s² + u_hi)] + δ² [1 / (s² + u_lo) − 1 / (s² + u_hi)].

*Proof.* Put C = Σ + r²I. The log-odds of the two modes at x is 2δ xᵀC⁻¹ê = 2δ (x·ê) / (s² + r²) = 0, so both weights are ½. In Proposition 13 (i) the part inside the modes is ê·Aê = s² / (s² + r²). The two mode denoisers differ by (I − A)(2δê) = 2δ r² / (s² + r²) ê, so the variance between them over r² is δ² r² / (s² + r²)². Γ = ∫ (g − 1) du / u, and (g − 1)/u = −1/(s² + u) + δ²/(s² + u)² integrates to the formula. ∎

Two limits fix the ends. With s = 0 the modes are two images, g = δ²/r² as in Proposition 12, and Γ → ∞ as r_lo → 0. With δ = 0 there is one mode and Γ = ln[(s² + u_lo)/(s² + u_hi)] < 0. In between, stretching needs δ > s, and Γ > 0 needs the stretch below r* = √(δ² − s²) to outweigh the contraction above it. So a mixture stretches along a nearest gap when it gives the two images separate modes that are narrow along the gap.

**Checks.** Script `theory_ext2_check.py twomode`. Two clouds of 400 points in 16 dimensions, with covariance exactly s² along ê, in six cases from s = 0 to s = 1.5δ. The finite-difference gain of the mixture denoiser matches the formula within 1.3·10⁻⁶ at 64 states and 5 levels. Γ over r from 0.15δ to δ matches quadrature to three decimals.

| δ | s | r* | Γ from 0.15δ to δ |
|---|---|---|---|
| 1 | 0 | 1.00 | +39.65 |
| 1 | 0.5 | 0.87 | +1.35 |
| 1 | 0.9 | 0.44 | −0.13 |
| 1 | 1.0 | 0 | −0.19 |
| 1 | 1.5 | 0 | −0.23 |
| 2 | 0.7 | 1.87 | +3.96 |

At s = 0.9δ the modes stretch below 0.44δ and still have Γ < 0 over the probe range.

## Corollary 14.1. On a mixture whose unsplit pairs rarely stretch, the median gain passes 1 only once more than half of the nearest pairs sit in different modes, and on the ladder Γ is negative up to a split share of 0.52 and positive from 0.58

The probe reports the median gain over 256 nearest pairs. A mixture treats each pair one of two ways. If both images share a component, Proposition 13 (i) puts the gain near the part inside it, below 1. If the pair is split, Proposition 14 lets it stretch. So the median counts split pairs.

**Corollary 14.1.** Let q be the share of probe pairs whose images fall in different components. At a level r let p be the share of split pairs with gain above 1, and u that of the other pairs, with u < ½. If p ≤ u the median gain is at most 1. If p > u it is above 1 exactly when

q > q* = (½ − u) / (p − u),

and q* ≥ ½ when p + u ≤ 1. So if u < ½ and p + u ≤ 1 at every level, Γ > 0 needs q > ½.

*Proof.* A share u + q(p − u) of all pairs has gain above 1. If p ≤ u it is at most u < ½. If p > u it passes ½ exactly when q > q*. With p > u, q* ≥ ½ rearranges to p + u ≤ 1. Γ = ∫ (g − 1) dt/t is positive only if the median g passes 1 at some level. ∎

**Checks.** Script `split_gain.py`, on the k-means mixtures of the ladder near its sign change. In 9 mixtures at 100 and 300 images per class, unsplit pairs have gain above 1 in at most 4% of cases at any level, and p + u is at most 0.99. So the corollary applies. Split pairs stretch most at 0.41 to 0.57 fine windows.

| Images per class | 100 | 100 | 100 | 100 | 300 | 300 |
|---|---|---|---|---|---|---|
| Components per class | 40 | 50 | 60 | 70 | 96 | 150 |
| Split share q | 0.47 | 0.51 | 0.58 | 0.66 | 0.50 | 0.64 |
| Split pairs above 1 at 0.41 to 0.42 fine windows, p | 0.84 | 0.89 | 0.94 | 0.94 | 0.72 | 0.91 |
| Threshold q* there | 0.59 | 0.56 | 0.53 | 0.52 | 0.69 | 0.54 |
| Largest median gain | 0.98 | 0.99 | 1.99 | 11.19 | 0.97 | 2.42 |
| Γ | −0.55 | −0.42 | +0.65 | +16.82 | −0.69 | +1.45 |

On the ladder Γ turns positive between 50 and 60 components per class at 100 per class, where q goes from 0.51 to 0.58. At 300 per class it turns between 96 and 150, where q goes from 0.50 to 0.64. At 1,000 to 6,000 per class q stays at 0.52 or less up to 256 and 1,024 components per class, and Γ stays negative, at −0.79 to −1.22 for the largest M.

Proposition 14 says why p rises with M. The split components narrow along the gap. At 100 per class the median of s/δ over split pairs falls from 0.63 at 30 components to 0.23 at 60 and 0 at 80. The median r* rises from 0.59 to 1.40 fine windows. Below 1.3 fine windows, r < r* gives the sign of a split pair's gain in 64% to 82% of cases. Pairs it calls stretching that do not stretch are 16% to 20% of split pairs. The reverse error is at most 20% of split pairs and falls to 1% at 80 components.

**Two unequal modes.** Proposition 14 places the probe on the bisector of two mirror-image modes. In the ladder the two components of a split pair differ. At small r a component of rank q has log-likelihood −ρ²/(2r²) − ½(d − q) ln r² plus a bounded term, with ρ the distance from x to the component's span. So the log-odds of two components is (ρ_b² − ρ_a²)/(2r²) + ½(q_a − q_b) ln r² plus a bounded term. Unless ρ_a = ρ_b and q_a = q_b, as for two single images, one weight goes to 1 as r → 0 and the variance between the two dies. At 60 components per class the share of split pairs that stretch falls from 0.94 at 0.41 fine windows to 0.72 at 0.15. So q* rises from 0.53 to 0.69, above q = 0.58, and the median gain falls from 1.99 to 0.99. At 80 components 39% of probe pairs join two single images, and the median gain at 0.15 fine windows is 37.9.

## The U-Nets as mixtures. Ten of the 11 U-Nets that stretch fall between the ladder's 50 and 60 modes per class in median gain, the one step where the ladder's Γ changes sign

Script `mode_count.py`. For each net I take its gain over the ladder's gain, as a median over the levels below 1.3 fine windows. M_eff is the number of components per class where that ratio crosses 1, interpolated in log M. The split share is the ladder's at M_eff.

| Net | Images per class | Γ | M_eff per class | Images per mode | Split share at M_eff | Near copies |
|---|---|---|---|---|---|---|
| Regularised | 100 | −1.97 | 1.1 | 87 | 0.02 | |
| Width (32, 64, 64) | 100 | −1.48 | 3.2 | 31 | 0.12 | 0 |
| Weight decay 3 | 100 | −1.00 | 7.0 | 14 | 0.23 | 0.004 |
| Memorising, 3,000 steps | 100 | −0.66 | 10.8 | 9.3 | 0.31 | 0.02 |
| Width (48, 96, 96) | 100 | −0.39 | 15.6 | 6.4 | 0.32 | 0.05 |
| Memorising, 4,000 steps | 100 | −0.05 | 29.6 | 3.4 | 0.39 | 0.17 |
| Weight decay 1 | 100 | +0.25 | 44.6 | 2.2 | 0.49 | 0.13 |
| Memorising, 5,000 steps | 100 | +0.38 | 50.5 | 2.0 | 0.51 | 0.34 |
| General | 100 | +0.45 | 50.1 | 2.0 | 0.51 | 0.20 |
| General, seed 2 | 100 | +0.47 | 50.2 | 2.0 | 0.51 | 0.23 |
| General, seed 1 | 100 | +0.49 | 50.7 | 2.0 | 0.51 | 0.21 |
| Weight decay 0.3 | 100 | +0.54 | 50.9 | 2.0 | 0.51 | 0.21 |
| Memorising, 6,000 steps | 100 | +0.86 | 52.2 | 1.9 | 0.53 | 0.36 |
| Memorising, 7,000 steps | 100 | +1.09 | 53.1 | 1.9 | 0.53 | 0.52 |
| Memorising, 8,000 steps | 100 | +1.24 | 53.5 | 1.9 | 0.54 | 0.66 |
| Memorising, 9,000 steps | 100 | +1.53 | 54.3 | 1.8 | 0.54 | 0.72 |
| Memorising, 10,000 steps | 100 | +1.75 | 54.7 | 1.8 | 0.54 | 0.73 |
| Memorising, 11,000 steps | 100 | +2.01 | 55.3 | 1.8 | 0.55 | 0.72 |
| Memorising, 12,000 steps | 100 | +2.14 | 55.8 | 1.8 | 0.55 | 0.75 |
| General | 300 | −1.67 | 6.1 | 49 | 0.15 | 0 |
| General | 1,000 | −1.85 | 12.5 | 80 | 0.21 | 0 |
| General | 3,000 | −1.82 | 43.9 | 68 | 0.29 | 0 |
| General | 6,000 | −1.86 | 57.1 | 105 | 0.25 | 0 |

Near copies are those of whole samples, from D5, F5 and F7. Twelve of the 13 nets with Γ > 0 have M_eff between 50 and 56, inside the ladder step from 50 to 60 components in which Γ changes sign. So their split share at M_eff is 0.51 to 0.55, and their images per mode 1.8 to 2.0. The thirteenth has weight decay 1, Γ = +0.25 and M_eff 44.6, at a split share of 0.49. Every net with Γ < 0 matches the ladder at a split share of 0.02 to 0.39. Over the 17 nets at 100 per class M_eff rises with Γ at Spearman 0.998, and with near copies at 0.99 over the 16 with a measured share. Training moves the memorising net from 10.8 modes per class to 55.8. Weight decay 3 moves the general net from 50.1 to 7.0, and narrowing it to (32, 64, 64) moves it to 3.2. The general nets on 300 to 6,000 per class hold 49 to 105 images per mode, and M_eff grows as n^0.80.

The match is in strength and not in shape. The general net at 100 per class has gain 2.20 at 0.15 fine windows and 0.97 at 0.41. The ladder at 60 components per class has 0.99 and 1.99 there. Its split pairs stop stretching at low noise, as the remark on unequal modes says, and the net's gain keeps rising.

## Proposition 15. A tail inside one mode ends r₀√(Σb_i²) from its image, about r₀√q for a mode of rank q that is wide against r₀, and the mode's spectrum gives the near copies of 15 mixture tails within 0.09

Corollary 14.1 ties stretching to split pairs. Copying has a second route that needs no stretch. Below the onset a mixture keeps the trajectory in the component of the image it started near. Proposition 13 (ii) then fixes the end point, and a narrow component leaves little room.

**Proposition 15.** Let the onset state be y + r₀z, with z standard normal and y in a component of rank q with eigenpairs (λ_i, v_i), and let that component hold all the weight below r₀. The output's mean squared distance from y is

E D² = Σ_{i ≤ q} [(1 − b_i)² a_i² + r₀² b_i²], with a_i = v_i·(y − μ) and b_i² = λ_i / (λ_i + r₀²).

If every λ_i is large against r₀² then E D² ≈ q r₀². With g the distance from y to its nearest other image, the copy ratio is then about r₀√q / g, and the tail ends a near copy once r₀ < g / (3√q).

*Proof.* Proposition 13 (iii) with y − μ in the component's span. Off the span the component has variance 0, so b = 0 there and the noise off the span is removed. With λ_i ≫ r₀², 1 − b_i ≈ r₀²/(2λ_i), so the first term is of order r₀⁴/λ_i and b_i² ≈ 1. ∎

So the copy ratio falls with the square root of the modes' rank. A mixture with narrower modes copies up to a higher onset, with Γ < 0 throughout.

**Checks.** Script `rank_copy.py`. I draw 400 training images y and one z each, take y's k-means component, and compare with the mixture tails of F3, which run the full switched sampler. 6,000 images per class.

| Components per class | 1 | 16 | 64 | 256 | 1,024 |
|---|---|---|---|---|---|
| Median rank of y's component | 765 | 382 | 107 | 32 | 8 |
| Γ of the mixture | −2.15 | −2.01 | −1.88 | −1.52 | −0.92 |
| Near copies at 0.17 fine windows, Proposition 15 | 0.003 | 0.062 | 0.282 | 0.760 | 0.970 |
| Near copies at 0.17 fine windows, mixture tail | 0.004 | 0.057 | 0.295 | 0.740 | 0.963 |

Over the 8 lowest onsets, up to 1.07 fine windows, Proposition 15 gives the near copies of the 1, 16, 64 and 256-component tails within 0.02, and of the 1,024-component tail within 0.04. It gives their median copy ratio within 0.04 up to 0.37 fine windows. For the 1,024-component tail it stays within 0.03 up to 1.07. Above that more than one component shares the weight and the formula runs high, 1.37 against 1.20 at 1.07 fine windows for one Gaussian per class.

At 100 images per class the tails of F3b run from 1 to 80 components per class, on the starts and noise of D2x.

| Components per class | 1 | 5 | 20 | 40 | 50 | 60 | 80 |
|---|---|---|---|---|---|---|---|
| Median rank of y's component | 99 | 24 | 6 | 2 | 2 | 1 | 0 |
| Γ of the mixture | −2.07 | −1.53 | −0.91 | −0.55 | −0.42 | +0.65 | +44.65 |
| Near copies at 0.39 fine windows, Proposition 15 | 0.005 | 0.13 | 0.61 | 0.85 | 0.93 | 0.96 | 0.99 |
| Near copies at 0.39 fine windows, mixture tail | 0.003 | 0.11 | 0.67 | 0.88 | 0.94 | 0.97 | 1.00 |
| Median copy ratio at 0.15 fine windows, Proposition 15 | 0.41 | 0.22 | 0.12 | 0.06 | 0.04 | 0.03 | 0 |
| Median copy ratio at 0.15 fine windows, mixture tail | 0.39 | 0.23 | 0.11 | 0.06 | 0.04 | 0.02 | 0.004 |
| Copies at 0.15 fine windows, mixture tail | 0 | 0.003 | 0.06 | 0.29 | 0.41 | 0.52 | 0.76 |

Over the 8 lowest onsets Proposition 15 gives the near copies of all 8 tails within 0.09, and their median copy ratio within 0.015 up to 0.31 fine windows. The tails with 40 and 50 components per class have Γ < 0 and still copy 29% and 41% of samples at ratio 0.025.

One Gaussian per class on 300 and 1,000 per class, rank 299 and 708, completes the count of 15. The formula gives their near copies within 0.005 at the 8 lowest onsets, and their median copy ratio within 0.01 and 0.06 up to 0.34 fine windows.

The same formula with M_eff components per class tracks the contracting U-Nets. For the net on 300 per class, 6 modes of median rank 58, it gives the median copy ratio within 0.03 from 0.15 to 0.31 fine windows. For the net on 1,000 per class, 12 modes of median rank 96, it gives it within 0.04 up to 0.34 fine windows. For the net on the full set, 57 modes of median rank 121, within 0.04 up to 0.37. At the lowest onset it puts their near copies at 0.54, 0.30 and 0.26, in the order the nets make them, 0.39, 0.14 and 0.09. For the net with weight decay 3 on 100 per class, 7 modes of median rank 15, it gives the median copy ratio within 0.02 from 0.31 to 0.79 fine windows. For the two narrower nets on 100 per class, 3 modes of median rank 33 and 16 modes of median rank 7, it gives it within 0.07 from 0.15 to 0.49 fine windows and from 0.15 to 0.79. At the lowest onset it orders the near copies of the three contracting nets on 100 per class as the nets make them, 0.72, 0.95 and 1.00 against 0.52, 0.75 and 0.98. All six nets have Γ < 0. For the nets that stretch, with 2 images per mode, the formula puts the copy ratio at 0.04 to 0.05 at the lowest onset, against 0.15 to 0.18 measured.

## Corollary 15.1. A tail started at a noisy training image ends r₀√(tr J) from it, and each U-Net's Jacobian at the onset gives its median copy ratio within 0.09 in 42 of 52 cells

Proposition 15 needs a list of modes, and a trained net has none. Below the fine window it does not need one. There the exact score above the onset has already picked one image y, so the onset state is y + r₀z. The rest of the run is the net's own tail from there.

**Corollary 15.1.** Let the denoiser below r₀ be the Gaussian one centred at y with covariance S, D_σ(x) = y + S(S + σ²)⁻¹(x − y). Its Jacobian at the onset is J(r₀) = S(S + r₀²)⁻¹. The tail from y + r₀z ends at

out − y = S^{1/2}(S + r₀²)^{−1/2} r₀z.

(i) E|out − y|² = r₀² tr J(r₀). By Tweedie's formula this is the posterior variance at the onset.

(ii) Every draw ends at least as far from y as the denoising error at the onset, |out − y| ≥ |D_{r₀}(y + r₀z) − y|.

*Proof.* In the eigenbasis of S the ODE dx/dσ = (x − D_σ(x))/σ reads du_i/dσ = σu_i/(λ_i + σ²). So u_i(0) = u_i(r₀)√(λ_i/(λ_i + r₀²)) = r₀b_iz_i, with b_i² = λ_i/(λ_i + r₀²). Then |out − y|² = r₀² Σ b_i²z_i², with mean r₀² Σ b_i² = r₀² tr J(r₀). Tweedie gives Cov[x₀ | x] = r₀²J(r₀). The onset error is |J(r₀)r₀z| = r₀(Σ b_i⁴z_i²)^{1/2}, and b_i⁴ ≤ b_i². ∎

This is Proposition 15 with a = 0 and the mode read off the net. The empirical score copies below the fine window because its posterior variance there is 0. By (ii) a net copies an image only where its own denoising error at the onset is below 0.025 of the gap. The error of the last step does not enter.

(ii) is also a test of the corollary's premise, since a Gaussian tail can never end inside the onset error. Where most tails end inside it, the net is not one Gaussian around y between 0 and r₀.

**Any linear tail.** Let the denoiser be linear around y with fixed eigenvectors and eigenvalues a_i(t), t = σ², of any shape. Then u_i(0) = u_i(r₀)·exp(Γ_i/2), with Γ_i = ∫₀^{r₀²}(a_i(t) − 1) dt/t. The Gaussian case has Γ_i = ln b_i². So the copy distance is the probe's gain integral, taken at the image along each direction instead of at a gap's midpoint along the gap.

*Proof.* du_i/dσ = (1 − a_i)u_i/σ and dσ/σ = dt/(2t). ∎

**Checks.** Scripts `floor_check.py`, `jac_tail.py` and `jac_tail_table.py`. For each net I draw 200 training images y and one z each, and run the net's own 24-step tail from y + r₀z. I estimate tr J(r₀) at y + r₀z with 4 Hutchinson probes and central differences. The formula's copy ratio is r₀√(tr J) over the same gap as the tail's.

First, the switched runs are these tails. In the 22 cells where a switched run has an onset within 0.06 fine windows, from 0.15 fine windows up, the tail's median copy ratio matches it within 0.05. The net's error on a single step at σ_min is 0.007 of the gap for the 100-per-class net and 0.009 for the full-set net, so it sets no floor.

At 0.15 fine windows:

| Net | 100 per class | Memorising, 3,000 steps | Memorising, 12,000 steps | Weight decay 0.3 | Weight decay 1 | Weight decay 3 | Width (32, 64, 64) | Width (48, 96, 96) | Regularised | 300 per class | 1,000 per class | 3,000 per class | 6,000 per class |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tr J(r₀) | 11 | 15 | 1.2 | 10 | 11 | 40 | 46 | 19 | 57 | 43 | 66 | 71 | 77 |
| Median copy ratio, tail | 0.148 | 0.145 | 0.056 | 0.152 | 0.174 | 0.283 | 0.336 | 0.195 | 0.407 | 0.355 | 0.420 | 0.430 | 0.447 |
| Median copy ratio, Corollary 15.1 | 0.159 | 0.186 | 0.059 | 0.142 | 0.143 | 0.302 | 0.338 | 0.211 | 0.370 | 0.329 | 0.375 | 0.389 | 0.409 |
| Median copy ratio, switched run | 0.150 | | | 0.152 | 0.176 | 0.281 | 0.329 | 0.198 | 0.404 | 0.352 | 0.426 | 0.445 | 0.461 |
| Tails past the onset error | 0.89 | 0.01 | 0.07 | 0.93 | 0.99 | 0.99 | 0.94 | 0.97 | 0.94 | 0.98 | 0.98 | 0.94 | 0.94 |

At 0.39 fine windows:

| Net | 100 per class | Memorising, 3,000 steps | Memorising, 12,000 steps | Weight decay 0.3 | Weight decay 1 | Weight decay 3 | Width (32, 64, 64) | Width (48, 96, 96) | Regularised | 300 per class | 1,000 per class | 3,000 per class | 6,000 per class |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tr J(r₀) | 6 | 12 | 3 | 6 | 8 | 18 | 20 | 11 | 25 | 21 | 29 | 31 | 36 |
| Median copy ratio, tail | 0.192 | 0.239 | 0.067 | 0.195 | 0.227 | 0.417 | 0.512 | 0.273 | 0.666 | 0.591 | 0.685 | 0.717 | 0.709 |
| Median copy ratio, Corollary 15.1 | 0.326 | 0.422 | 0.223 | 0.313 | 0.360 | 0.509 | 0.543 | 0.416 | 0.603 | 0.569 | 0.594 | 0.627 | 0.645 |
| Tails past the onset error | 0.01 | 0.04 | 0.02 | 0.03 | 0.06 | 0.37 | 0.43 | 0.05 | 0.88 | 0.62 | 0.94 | 0.93 | 0.92 |

Over the onsets 0.003, 0.03, 0.15 and 0.39 fine windows there are 52 cells. In 42 of them at least half of the tails end past the onset error, and the formula gives the median copy ratio within 0.09. At 0.003 and 0.03 fine windows it is within 0.01 for all 13 nets, with tr J from 265 to 642 and from 17 to 213. The other 10 cells belong to the eight nets on 100 per class other than the regularised one. All eight fail at 0.39 fine windows, and the two memorising nets also at 0.15. There at most 0.43 of the tails end past the onset error, and the tail ends closer than the formula in all 10, by up to a factor of 3.3.

Weight decay and width move a net along this formula. At weight decay 3 the trace at 0.03 fine windows doubles from 75 to 163, and the tail at 0.15 fine windows ends at 0.28 of the gap instead of 0.15. The formula gives 0.30. At width (32, 64, 64) the trace is 160, and the tail ends at 0.336 against 0.338 from the formula.

So the corollary says when a U-Net copies. At 0.003 fine windows the starting noise is already about 0.03 of the gap. The tails remove 18% to 44% of it, and every net copies 48% to 96% of samples. From 0.03 fine windows up the onset error alone is 0.03 to 0.66 of the gap, and no net copies more than 1.5%. This is why the switched runs on the main grids, from 0.15 fine windows up, made no exact copy, while the full-set net copies on the low grid of D3.

**A net that picks its own image.** In the 10 failing cells the net brings the tail back toward y. It acts like the exact score from r₀ down to some r_c and like a Gaussian around y below it. The tail then ends about r_c√(tr J(r_c)) out. In 9 of the 10 cells the tail's distance lies between the formula's value at the next lower onset of the grid and at the onset itself, and in the tenth it lies 3% above. This is the flat copy ratio of 0.15 to 0.19 that the 100-per-class net keeps from 0.15 to 0.39 fine windows. It is not set by Γ. The memorising net at 3,000 steps has Γ = −0.66 and picks its image from 0.15 fine windows. The net with weight decay 3 has Γ = −1.00 and still picks it for 0.63 of its tails at 0.39, and the narrowest net, with Γ = −1.48, for 0.57. The regularised net on the same 100 images per class never does.

## Corollary 15.2. Each image has one copy onset, and the Jacobian places the copy onsets of 7 U-Nets, 0.0029 to 0.0061 fine windows, within 35%, and within 4% with each net's measured overshoot

Corollary 15.1 gives the median copy ratio. The copy share needs the spread around it. A tail's distance is a sum over many directions, so it concentrates. Each image then gets one onset below which it is copied.

**Corollary 15.2.** In the setting of Corollary 15.1 write T = tr J(r₀), m(r₀) = r₀²T and Q = |out − y|². Let α = Σ b_i⁴ / Σ b_i², so 0 < α ≤ 1.

(i) m rises strictly with r₀, from 0 to tr S, and d ln m / d ln r₀ = 2α. So the copy distance grows like r₀^α.

(ii) Q/m has mean 1 and variance 2α/T. For x > 0, each of Q ≥ m(1 + 2√(αx/T) + 2x/T) and Q ≤ m(1 − 2√(αx/T)) has probability at most e^{−x}.

(iii) Fix a training image y with gap g(y) to its nearest neighbour, and a copy cutoff c. Its copy onset r_c(y) is the one root of m(r) = c²g(y)². A tail from y + r₀z copies y with probability at least 1 − e^{−x} wherever m(r₀)(1 + 2√(αx/T) + 2x/T) ≤ c²g(y)². It copies with probability at most e^{−x} wherever m(r₀)(1 − 2√(αx/T)) ≥ c²g(y)². The onset at which a single draw crosses the cutoff scatters around r_c(y) by a relative 1/√(2αT).

(iv) The copy share at onset r₀ is the share of images with r_c(y) > r₀, up to the images within that scatter of r₀. It falls with r₀.

(v) If a net's tails end κ times as far out as the Gaussian tail, |out − y|² = κ²Q, its copy onsets sit a factor κ^{1/α} below the formula's.

*Proof.* By Corollary 15.1, Q = r₀² Σ b_i²z_i² with b_i² = λ_i/(λ_i + r₀²). Each term r₀²b_i² = λ_ir₀²/(λ_i + r₀²) rises from 0 to λ_i, with derivative 2r₀²b_i⁴ in ln r₀. Summing gives (i). The z_i² are independent χ²₁, so Var Q = 2r₀⁴ Σ b_i⁴ = 2αm²/T. Since b_i² ≤ 1, b_i⁴ ≤ b_i² and α ≤ 1. The two tails are the Laurent–Massart bounds for Σ a_i(z_i² − 1) with a_i = b_i², |a|₂ = √(αT) and max a_i ≤ 1. (iii) follows from (ii) because m is monotone. To first order ln Q has spread √(2α/T), and ln m moves 2α per unit of ln r₀, so the crossing moves 1/√(2αT) in ln r₀. (iv) averages (iii) over images. In (v) the measured copy ratio is κ times the formula's, so the measured onset solves m(r) = (c/κ)²g², and m grows like r^{2α} there. ∎

The growth exponent α is the b²-weighted mean of b_i². Directions much wider than r₀ have b_i² near 1 and carry the starting noise through. Directions much narrower contribute their width λ_i whatever the onset. A net whose tail keeps mostly narrow directions has a small α, and its copy distance grows slowly with the onset. The same α sets the spread in (ii).

**Checks.** Script `jac_tail.py` with `JAC_R0W` adds five onsets from 0.0015 to 0.012 fine windows to the rows at 0.003 and 0.03. That gives 7 onsets for each of seven nets, on the same 200 images and draws as Corollary 15.1. They are the 100-per-class, memorising, regularised and full-set nets, the 100-per-class net at weight decay 3, and its two narrower widths from F7. Script `copy_onset_table.py` reads off the numbers below. I take c = 0.025. I read α from the Jacobian alone, as half the slope of ln(r₀²T) between the grid points around each copy onset.

| Net | 100 per class | Memorising, 12,000 steps | Regularised | 6,000 per class | Weight decay 3 | Width (32, 64, 64) | Width (48, 96, 96) |
|---|---|---|---|---|---|---|---|
| Copy onset, tails (fine windows) | 0.0036 | 0.0061 | 0.0031 | 0.0034 | 0.0032 | 0.0030 | 0.0029 |
| Copy onset, Jacobian rule | 0.0041 | 0.0069 | 0.0030 | 0.0040 | 0.0030 | 0.0034 | 0.0039 |
| tr J at the copy onset | 379 | 130 | 621 | 499 | 610 | 548 | 466 |
| Growth exponent α | 0.69 | 0.46 | 0.63 | 0.72 | 0.70 | 0.71 | 0.68 |
| Overshoot κ | 1.086 | 1.059 | 0.984 | 1.137 | 0.960 | 1.071 | 1.195 |
| Rule onset over tails' onset | 1.149 | 1.126 | 0.972 | 1.176 | 0.927 | 1.133 | 1.345 |
| κ^{1/α} | 1.126 | 1.134 | 0.974 | 1.195 | 0.943 | 1.102 | 1.298 |
| Copy onset, rule moved by κ^{1/α} | 0.0037 | 0.0061 | 0.0031 | 0.0033 | 0.0032 | 0.0031 | 0.0030 |
| Draw scatter 1/√(2αT) | 0.044 | 0.092 | 0.036 | 0.037 | 0.034 | 0.036 | 0.040 |

(i) holds on the whole grid. r₀²T rises at all 42 steps. The median copy ratio of the tails grows with the onset at the exponent α read off the Jacobian, within 0.12 on 38 of the 42 intervals and 0.15 to 0.19 on three more. The 42nd is the lowest interval of the (48, 96, 96) net, taken up below.

(iv) holds in all seven nets. The copy share never rises along the grid. It goes from 0.96 to 1.00 at 0.0015 fine windows to at most 0.015 at 0.03. In the six nets that do not memorise it falls from at least 0.79 at 0.002 fine windows to at most 0.04 at 0.007. The memorising net falls later, from 1.00 at 0.002 to 0.14 at 0.012.

The rule has no fitted constant. It places the copy onset within 18% in six nets and 35% in the seventh. In the 46 cells with T ≥ 100 it gives the copy share within 0.05 in 33. Where it misses it errs the way the tails do. It calls too many copies, by up to 0.33, in the five nets whose tails overshoot, with κ from 1.06 to 1.20. It calls too few, by 0.08, in the net with weight decay 3, whose tails fall short with κ = 0.96. (v) accounts for both. With each net's κ from its own tails, κ^{1/α} matches the rule's error in the onset within 0.023 in five nets and within 0.047 in all seven. The moved rule puts each copy onset within 4% of the tails' and gives the copy share within 0.045 in 45 of the 46 cells.

Where T falls below 100 the scatter of (iii) grows to 0.11 to 0.29, and a copy depends on the draw as much as on the image. This happens at 0.03 fine windows for the 100-per-class net, and at 0.012 and 0.03 for the memorising one. In those 3 cells the formula's and the tails' copy ratios correlate across images at 0.26 to 0.68, against 0.75 to 0.96 in 44 of the other 46.

The last 2 cells are the two lowest onsets of the (48, 96, 96) net. Its tr J falls from 975 at 0.0015 fine windows to 593 at 0.002. The dimension, 1,024, caps it. That interval gives α = 0.14 against a copy-ratio slope of 0.74. At 0.0015 the trace sits within 5% of the cap, so the formula gives every image nearly the same distance, and the correlation across images is −0.02. At 0.002 the tails run 1.25 times the formula, the correlation is 0.64, and the moved rule misses the copy share by 0.08.

**Draws.** Script `copy_onset.py` reruns each net's tail at its measured copy onset, from the same 200 images with 4 noise draws each. The first draw is the grid's. (iii) says a copy is set by the image and not by the draw.

| Net | 100 per class | Memorising, 12,000 steps | Regularised | 6,000 per class | Weight decay 3 | Width (32, 64, 64) | Width (48, 96, 96) |
|---|---|---|---|---|---|---|---|
| Copy share by draw | 0.49 to 0.51 | 0.47 to 0.49 | 0.47 to 0.49 | 0.46 to 0.47 | 0.48 to 0.50 | 0.51 to 0.52 | 0.48 to 0.51 |
| Images copied in all 4 draws or none | 0.92 | 0.89 | 0.93 | 0.92 | 0.93 | 0.94 | 0.90 |
| Same, if draws copied independently of the image | 0.12 | 0.13 | 0.13 | 0.13 | 0.13 | 0.13 | 0.13 |
| Spread of the tail distance across draws | 0.023 | 0.034 | 0.022 | 0.022 | 0.023 | 0.022 | 0.022 |
| Spread from (ii), √(α/2T) | 0.030 | 0.042 | 0.023 | 0.026 | 0.024 | 0.025 | 0.027 |
| Spread of one image's copy onset across draws | 0.034 | 0.075 | 0.035 | 0.031 | 0.034 | 0.031 | 0.032 |
| Spread of the copy onset across images | 0.33 | 0.48 | 0.36 | 0.42 | 0.32 | 0.32 | 0.34 |
| Share of the variance of ln ρ between images | 0.986 | 0.972 | 0.988 | 0.993 | 0.987 | 0.988 | 0.988 |

Spreads are medians over images, relative for the distance and in ln r₀ for the onsets. Each draw copies 0.46 to 0.52 of the images. Between 89% and 94% of the images are copied in all 4 draws or in none, against 12% to 13% for draws that copy at the same rate independently of the image. The tail distance moves across draws by 0.79 to 0.98 of the spread that (ii) gives. The median of 4-draw spreads runs at 0.89 of the true spread for Gaussian draws, so this is the size (ii) predicts. It sits below the bound 1/√(2T) in every net. An image's copy onset moves across draws by 0.03 to 0.08 in ln r₀, at or below (iii)'s 1/√(2αT) in the first table. The copy onsets of different images spread 6 to 14 times wider.

So below 0.03 fine windows a U-Net's copies are a list of images, and the onset only sets how far down the list it reaches. The memorising net reaches furthest, to 0.0061 fine windows against 0.0029 to 0.0036 for the other six. Its tail keeps the least of the starting noise, with T = 130 at its copy onset and α = 0.46. The three contracting 100-per-class nets stop shortest, at 0.0029 to 0.0032 against 0.0036 for the same net at full width without weight decay. At 0.003 fine windows their traces are 458 to 639 against its 425.

## Corollary 15.3. U-Nets trained on the same images copy the same images, and the copy calls of 6 of them agree on 92.5% to 99%

Corollary 15.2 makes each net's copies a list of images. The copy ratio divides the tail distance by the gap, and the gap belongs to the data. So two nets on the same images can order the list differently only through their tail distances.

**Corollary 15.3.** Let nets a and b be trained on the same images, and take each at its own copy onset. For a training image y write u_a(y) = ln ρ_a(y) = ln D_a(y) − ln g(y), with D_a(y) its tail distance and g(y) its gap. Let σ_a and σ_b be the spreads of u_a and u_b over images.

(i) corr(u_a, u_b) = 1 − [Var(ln D_a − ln D_b) − (σ_a − σ_b)²] / (2σ_aσ_b) ≥ 1 − Var(ln D_a − ln D_b) / (2σ_aσ_b).

(ii) If u_a and u_b are jointly Gaussian with correlation r, and each net copies the images below its median copy ratio, the two copy lists differ on a share arccos(r)/π of the images.

*Proof.* The gap is the same for both nets, so it cancels in u_a − u_b = ln D_a − ln D_b. Expanding Var(u_a − u_b) = σ_a² + σ_b² − 2 cov(u_a, u_b) gives the identity in (i), and (σ_a − σ_b)² ≥ 0 gives the bound. (ii) is Sheppard's formula: two standard Gaussians with correlation r have opposite signs with probability arccos(r)/π. ∎

By Corollary 15.2 (iii), ln D_a(y) is ln(κ_a r₀) plus ½ ln T_a(y), up to the draw scatter. The constant sets the net's copy onset and drops out of (i). So two nets copy different images only as far as their tail distances vary differently over the same images.

**Checks.** The six nets on 100 images per class run `copy_onset.py` from the same 200 images and the same 4 draws, each at its own copy onset. I average u over the draws. Script `copy_list.py` gives the numbers.

| Net | 100 per class | Memorising, 12,000 steps | Regularised | Weight decay 3 | Width (32, 64, 64) | Width (48, 96, 96) | 6,000 per class |
|---|---|---|---|---|---|---|---|
| Spread of ln ρ over images | 0.229 | 0.218 | 0.224 | 0.224 | 0.226 | 0.231 | 0.304 |
| Spread of ln D over images | 0.113 | 0.124 | 0.118 | 0.121 | 0.098 | 0.062 | 0.102 |
| Spread of ln g over images | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.308 |
| Slope of ln D on ln g | 0.19 | 0.25 | 0.21 | 0.22 | 0.18 | 0.11 | 0.07 |
| Rank correlation of ρ with 1/g | 0.895 | 0.873 | 0.881 | 0.877 | 0.921 | 0.969 | 0.931 |
| Share of copy calls matched by the gap alone | 0.850 | 0.830 | 0.855 | 0.850 | 0.880 | 0.900 | 0.920 |
| Same, from (ii) | 0.853 | 0.837 | 0.845 | 0.841 | 0.873 | 0.922 | 0.893 |

The gap spreads 2.0 to 4.0 times wider than the tail distance in every net. The tail distance rises with the gap, at a log slope of 0.07 to 0.25. That damps the gap's effect on ρ and keeps its sign. So the most isolated images are copied first, at rank correlation 0.87 to 0.97. A net whose tails all end the same distance out copies by the gap alone. It is the case Var(ln D_b) = 0 of the corollary. Copying the images with the largest gaps, as many as each net copies, matches that net's copy calls on 83% to 92% of images, and (ii) gives that share within 0.03.

| 100 per class against | Memorising, 12,000 steps | Regularised | Weight decay 3 | Width (32, 64, 64) | Width (48, 96, 96) |
|---|---|---|---|---|---|
| Correlation of ln ρ | 0.985 | 0.996 | 0.996 | 0.996 | 0.975 |
| Bound (i) | 0.984 | 0.996 | 0.996 | 0.996 | 0.974 |
| Correlation of ln D | 0.95 | 0.98 | 0.99 | 0.99 | 0.99 |
| Share of images where median splits differ | 0.060 | 0.020 | 0.010 | 0.030 | 0.060 |
| Same, from (ii) | 0.056 | 0.029 | 0.028 | 0.029 | 0.072 |
| Share of images where copy calls differ | 0.045 | 0.020 | 0.010 | 0.035 | 0.060 |

Over all 15 pairs the correlation of ln ρ runs from 0.955 to 0.996, and bound (i) sits at most 0.002 below it. Var(ln D_a − ln D_b) is 0.0004 to 0.0047, against σ_aσ_b of 0.049 to 0.053. The tail distances correlate across nets at 0.92 to 0.99. (ii) gives the share of images where the median splits differ within 0.03 in all 15 pairs. The observed shares are 0.01 to 0.07, so a constant 0.04 does as well, and the formula runs high in 12 of the 15. At each net's own onset the copy calls differ on 1% to 7.5% of the images. The pair that differs most is the memorising net and the (48, 96, 96) net. Their ln D correlate at 0.94 but spread 0.124 and 0.062.

So six nets that differ in training length, regularisation and width copy one list of images. They differ in how far down it they go, from 0.0029 to 0.0061 fine windows.

## What the many-competitor results explain. Twenty measured findings follow from the simplex model, the SDE identity and Gaussian mixtures

| Finding | Measured | Result |
|---|---|---|
| The windows follow from distances, and the law sits low (T6, Gate 2) | Constant 1.03 at the fine level, 1.13 to 1.16 above | Theorem 7: the law is the annealed free energy at the freezing point, low by 1 + 0.3/ln K |
| The fine window falls with dimension (B2) | 1.51 to 0.58 half-gaps from d = 2 to 64 | Corollary 7.1: the cloud tends to the simplex, limit 0.48 |
| The fine window falls faster than the gap as data grow (C5) | 0.67 to 0.59 half-gaps from 100 to 6,000 per class | Theorem 7 with an effective K from 15 to 29 |
| The ramp fills with the onset (T4 rule 2) | 0.46 to 0.97 at κ = 0.5 | Theorem 8: the partner is the best aligned of K neighbours |
| The peak moves up in fine windows and I rises with dimension (B2, Gate 2) | 0.53 to 1.25 fine windows, I 0.35 to 0.83 | Theorem 9: the fine window falls as h/√(ln K) while the peak stays between 0.5 and 0.6 half-gaps |
| Doubt bounds early commitment (T4 rule 3) | Doubt above it at all 7 onsets | Proposition 10: doubt is the exact early commitment of an SDE completion |
| SDE interpolation falls with the copy tolerance (T8) | 0.054 per factor e at κ = 1 | Proposition 11: escape rate, within 0.004 at all four κ |
| A trained U-Net leaves the exact score near the fine window (D4) | 1.05 to 1.40 fine windows over 22 nets | Proposition 12: the exact gain falls from 100 to 1 below the window, model 0.90 to 1.13 |
| Training moves the strength below the onset and not the onset (D5 ladder) | Onset 1.24 to 1.32 while the gain at 0.15 fine windows rises from 1.57 to 2.93 | Proposition 12: the exact gain there is 93, model onset 0.98 to 1.08 |
| The learned onset follows the fine window as data grow (D5 data size) | 1.05 to 1.12 fine windows from 300 to 6,000 per class | Proposition 12 with K from 17 to 29, model 0.90 to 1.07 |
| A regularised U-Net, or a general one from 300 per class up, has median gain below 1 below its onset (D4) | Γ = −1.67 to −1.97 | Proposition 13: one Gaussian per class has gain below 1 everywhere and Γ = −2.07 to −2.23 |
| A regularised U-Net tail interpolates and never copies (D2x) | I 0.89 to 0.46 over 16 onsets, no copies | Proposition 13: the per-class Gaussian tail gives I and L within 0.06 with no training |
| A k-means mixture turns from contracting to stretching at a sharp number of modes (F3) | Γ from −0.42 to +0.65 between 50 and 60 modes per class at 100 per class | Corollary 14.1: split pairs stretch, pairs inside a mode do not, and the median needs more than half split |
| A U-Net that stretches falls on the ladder's step where it turns (D5, F3, F5, F7) | M_eff 50 to 56 per class for 12 of the 13 nets with Γ > 0 and 44.6 for the thirteenth, 1.1 to 29.6 for the 6 with Γ < 0 | Corollary 14.1: a mixture with Γ > 0 splits more than half of the nearest pairs |
| Mixtures and U-Nets that contract still near-copy at low onsets (F3, F4) | 0.004 to 0.96 near copies at 0.17 fine windows as modes narrow from rank 765 to 8 | Proposition 15: the copy ratio is r₀√(Σb_i²) over the gap |
| U-Nets copy at most 1.5% from 0.03 fine windows up, and all copy at 0.003 (D2, D5, F8) | At most 0.015 copies from 0.03 fine windows, 0.48 to 0.96 at 0.003 | Corollary 15.1: a Gaussian tail ends r₀√(tr J) out and never inside the onset error |
| Weight decay 3 moves the 100-per-class tail past near-copy distance (F5) | Best far interpolants with L ≤ 0.1 from 0.21 to 0.59, copy ratio at 0.15 fine windows from 0.15 to 0.28 | Corollary 15.1: tr J at 0.03 fine windows doubles from 75 to 163, and the formula gives 0.30 |
| Narrowing the 100-per-class net to (32, 64, 64) moves its tail further (F7) | Best far interpolants with L ≤ 0.1 from 0.21 to 0.71, copy ratio at 0.15 fine windows from 0.15 to 0.33 | Corollary 15.1: tr J at 0.03 fine windows from 75 to 160, and the formula gives 0.338 against 0.336. Proposition 15 at 3 modes of rank 33 within 0.07 |
| The copy share falls from at least 0.79 to at most 0.04 between 0.002 and 0.007 fine windows, later for the memorising net (F8 fine grid) | Copy onsets 0.0029 to 0.0036 fine windows, 0.0061 for the memorising net | Corollary 15.2: each image copies below the onset where r₀√(tr J) reaches 0.025 of its gap, moved by each net's measured κ^{1/α}, within 4% |
| U-Nets trained on the same images copy the same images, the most isolated first (F8 draws) | Copy calls of 6 nets on 100 per class agree on 92.5% to 99% of images, rank correlation of ρ with 1/g 0.87 to 0.97 | Corollary 15.3: the gap cancels between nets, tail distances correlate at 0.92 to 0.99, and Sheppard's formula gives the disagreement within 0.03 |

## Reproduction

| Result | Script | Output |
|---|---|---|
| Theorem 1, Theorem 4, Proposition 5 | `theory_ext_check.py order`, `limit`, `sandwich` | `out/theory_ext_check.json` |
| Report runs on four atoms and hierarchies, Theorem 2 check | `team_theory_check.py` | `out/team_theory_check.json` |
| Theorem 3 simulation | `plan_toy.py` | `out/plan_toy.json` |
| D3 and D3v coarse loss | `fmnist_net.py switch` | `out/fmnist_net_switch_{d3,d3lo,d3v}.json` |
| Theorems 7 to 9, Corollary 7.1, Propositions 10 to 12 | `theory_ext2_check.py rem`, `cloud`, `ramp`, `peak`, `sde`, `kramers`, `probe` | `out/theory_ext2_check.json` |
| Proposition 12 on the training sets | `prop12_real.py` | `out/prop12_real.json` |
| Proposition 13 and 14 identities | `theory_ext2_check.py mix`, `twomode` | `out/theory_ext2_check.json` |
| Mixture ladder and Corollary 14.1 | `mixture_ladder.py`, `split_gain.py` | `out/mixture_ladder.json`, `out/split_gain.json` |
| Proposition 15 | `rank_copy.py`, `f4_near.py` | `out/rank_copy.json`, `out/f4_near.json` |
| Corollary 15.1 | `floor_check.py`, `jac_tail.py`, `jac_tail_table.py` | `out/floor_check.json`, `out/jac_tail.json`, `out/jac_tail_table.json` |
| Corollary 15.2 | `jac_tail.py` with `JAC_R0W=0.0015,0.002,0.0045,0.007,0.012 JAC_OUT=jac_fine`, `copy_onset.py`, `copy_onset_table.py` | `out/jac_fine.json`, `out/copy_onset.json`, `out/copy_onset_table.json` |
| Corollary 15.3 | `copy_list.py` | `out/copy_list.json` |
| Mode count of the U-Nets | `mode_count.py` | `out/mode_count.json` |
| Gaussian gains and onsets from the data | `wiener_gain.py` | `out/wiener_gain.json` |
| Gaussian tails paired with the U-Net runs | `fmnist_wiener.py`, `wiener_tail_table.py` | `out/fmnist_net_switch_w_*.json`, `out/wiener_tail_table.json` |
| Measured gains of the trained nets | `fmnist_net.py gain`, `d5_size.py` | `out/fmnist_net_gain_{size100,size300,size1000,size3000,full,ladder*}.json`, `out/d5_size.json` |
| Measured law constants | `fig_gate2.py` | `out/gate2_points.json` |
