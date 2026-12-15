# CS 2243 Project Exploratory Notes

*Emmanuel Rassou*

## 1. Smoothing interpolants vs Critical Window Theory

On the one hand we see the regularization of networks create a smoothing effect between different individual training examples in the score function — so it is not merely the inexactitude of the ESF that elicits creativity, but also inherent learning dynamics given by supervised learning to not overfit as in other literature.

On the other hand, at a higher level of abstraction, Li's theory of critical windows shows that a phase transition happens when locking in one of the features/classes of images, and so there is some granularity threshold where smoothing may or may not happen, and this is strongly dependent on the noise level ($t$) during the reverse process for denoising diffusers.

**• Denoiser**

$$
\begin{aligned}
D_t(x) &:= \mathbb{E}[x_0 \mid x_t = x] \\
s_t &= \big(D_t(x) - x\big)/\sigma_t^2
\end{aligned}
$$

**• Assume original data $x_0$ is a mixture of Gaussians**

$$
D_t(x) = \sum_k q_k(x)\,\mu_k
$$

**• Jacobian of the denoiser**

$$
J_t(x) = \nabla D_t(x) = \frac{\mathrm{Cov}_q(\mu)}{\sigma_t^2}
$$

**• The mixture tree that gives hierarchy in how the total covariance splits**

$$
J_t = \sigma_t^{-2} \sum_\nu q_\nu(x)\, \mathrm{Cov}_{\mathrm{children}(\nu)}(\mu \mid x)
$$

**• Tangential eigenvalue in a level-$\ell$ gap = gain $g_\ell(x,t)$**

- can take $v_c \propto \mu_{\mathrm{cat}} - \mu_{\mathrm{dog}}$

$$
g_c(x,t) = \frac{v_c^\top J_t(x)\, v_c}{\lVert v_c \rVert^2}
$$

**• Reverse probability-flow ODE near gap midpoint $m$**

- first-order Taylor expansion

$$
\begin{aligned}
D &\approx m + g\,(x - m) \\
\frac{d}{dt}(x - m) &= -\tfrac{1}{2}(g - 1)(x - m)/t \\
(x - m) &\propto t^{-(g-1)/2}
\end{aligned}
$$

**• Intuition for $g$ (three modes)**

- $g \gg 1$: trajectories close to a leaf → commitment/memorization
- $g < 1$: trajectories contract onto $m$ → barycenter collapse — blurry average
- $g \to 1^+$ with $\int (g-1)\,dt/t < \infty$ → trajectories are retained and the gap is filled with smooth interpolation

**• Two parameter knob $(t_0, w(\cdot))$**

- from $\sigma_t > \sigma_{t_0}$, run the learned denoiser $D_\theta$ unchanged (nothing is smoothed); the exact denoiser is a theory reference only, never the sampler (Section 2)
- anything before $t_0$ is locked in and not blended in range $(T_{\mathrm{upper}}, T_{\mathrm{lower}})$
- since $g \approx \Delta_f / w_t$, we have $w_t \to \Delta_f$ gives $g \to 1^+$

**• $\Gamma$ — integrated excess gain ⇒ smoothness effect**

$$
\begin{aligned}
\Gamma &:= \int_0^{t_0} (g_t - 1)/t \, dt \\
g_t &= \frac{\Delta}{w_t} \\
(x - m)_0 &= (x - m)_{t_0}\, e^{\Gamma/2}
\end{aligned}
$$

**• $\kappa$ — basin coeff ⇒ memorization weight**

$$
\begin{aligned}
\delta_t &= \kappa\,\sigma_t \\
&= \Delta - w_t \\
\sum_k a_k &\approx \Pr(|Z| < \kappa)
\end{aligned}
$$

## 2. Learned-score smoothing (no training data at inference)

Principle: the sampler only ever calls the trained denoiser $D_\theta(x, \sigma_t)$ and its derivatives. Training images are used to fit $\theta$ and for offline evaluation (mode histograms, memorization metrics), never at sampling time. The exact ESF, S-PL and nearest-neighbour constructions are theory references / analysis baselines only. Training is what makes the network learn the data modes; the smoothing reads those modes back out of the network itself.

**• Learned Jacobian — the analogue of $J_t = \mathrm{Cov}_q(\mu)/\sigma_t^2$**

$$
\begin{aligned}
J_\theta(x,t) &:= \nabla_x D_\theta(x, \sigma_t) \\
\bar J_\theta &= \tfrac{1}{2}\big(J_\theta + J_\theta^\top\big)
\end{aligned}
$$

- never formed explicitly: only $J_\theta v$ (JVP) and $J_\theta^\top v$ (VJP) are needed

**• Learned mode direction and gain — replaces $v_c \propto \mu_{\mathrm{cat}} - \mu_{\mathrm{dog}}$, which needs the data**

$$
\begin{aligned}
\hat v &= \arg\max_{\lVert v \rVert = 1} v^\top \bar J_\theta\, v \\
\hat g &= \hat v^\top J_\theta\, \hat v
\end{aligned}
$$

- power iteration on $\bar J_\theta$, warm-started from the previous ODE step's $\hat v$ (1–2 iterations per step)
- in the gap the top eigenvector is the inter-mode direction (top eigenvector of $\mathrm{Cov}_q(\mu)$); if $\hat g \le 1$ there is no gap to tame and nothing is changed

**• Learned half-gap — two equal-weight modes at $m \pm \Delta v$ give $g = 4q(1-q)\,\Delta^2/\sigma_t^2$**

$$
\hat\Delta_t = \sigma_t \sqrt{\hat g}
$$

- exact at the gap midpoint ($q = 1/2$), a lower bound elsewhere; option: freeze $\hat\Delta$ at its value at the onset $t_0$, where trajectories have not committed yet

**• Target gain — S-PL written in gain form, with learned quantities only**

$$
\begin{aligned}
w_t &= \hat\Delta - \kappa\,\sigma_t \\
\tilde g_t &= \frac{\hat\Delta}{w_t} = \frac{\hat\Delta}{\hat\Delta - \kappa\,\sigma_t} \ge 1
\end{aligned}
$$

- larger $\kappa$ ⇒ larger $\tilde g$ ⇒ less smoothing (bigger copy zone, as in S-PL); if $w_t \le 0$ leave $D_\theta$ unchanged

**• Gain-capped learned denoiser — from $\hat v^\top (D - x) \approx (g - 1)\,\hat v^\top (x - m)$, rescale only the $\hat v$ component of the update so that its gain becomes $\tilde g_t$**

$$
\begin{aligned}
\rho_t &= \mathrm{clip}\!\left(\frac{\tilde g_t - 1}{\hat g - 1},\, 0,\, 1\right) \quad \text{if } \hat g > \tilde g_t, \quad \text{else } \rho_t = 1 \\
\tilde D_\theta(x) &= D_\theta(x) - (1 - \rho_t)\, \hat v \hat v^\top \big(D_\theta(x) - x\big) \\
\tilde s_\theta &= s_\theta - (1 - \rho_t)\, \hat v \hat v^\top s_\theta
\end{aligned}
$$

- the midpoint $m$ drops out, so it never has to be known; directions orthogonal to $\hat v$ (within-mode detail) are untouched

**• Two parameter knob $(t_0, \kappa)$**

- $\sigma_t > \sigma_{t_0}$: run $D_\theta$
- $\sigma_t \le \sigma_{t_0}$: run $\tilde D_\theta$

**• Retention without data — with $\hat\Delta$ held fixed, $\tilde g_t - 1 = \kappa\sigma_t / w_t = O(\sqrt t)$, so**

$$
\begin{aligned}
\tilde\Gamma &= \int_0^{t_0} (\tilde g_t - 1)/t \, dt = 2 \ln \frac{\hat\Delta}{w_{t_0}} < \infty \\
(x - m)_0 &= (x - m)_{t_0}\, e^{\tilde\Gamma/2} = \tilde g_{t_0}\, (x - m)_{t_0}
\end{aligned}
$$

- this is the $g \to 1^+$ regime of Section 1: the total amplification across the gap equals the target gain at onset, so trajectories are retained and the gap is filled smoothly instead of snapping to a memorized leaf

**• Extensions and cost**

- $K > 2$ modes / hierarchy levels $\ell$: top-$r$ eigenpairs $(\hat v_i, \hat g_i)$ (block power / Lanczos), one $\rho_i$ per direction; coarse gaps have larger $\hat\Delta$, so the same $\kappa$ smooths fine gaps first
- class-conditional models: apply the same cap to $D_\theta(x, t, y)$
- cost: about $n_{\mathrm{power}} + 1$ extra JVP/VJP per denoiser call, and only for $\sigma_t \le \sigma_{t_0}$
- evaluation may still use the training set (class histogram, nearest-neighbour match rate as a memorization metric), because it is outside the sampler
