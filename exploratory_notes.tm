<TeXmacs|2.1.2>

<style|generic>

<\body>
  <doc-data|<doc-title|CS 2243 Project Exploratory
  Notes>|<doc-author|<author-data|<author-name|Emmanuel Rassou>>>>

  <section|Smoothing interpolants vs Critical Window Theory>

  On the one hand we see the regularization of networks create a smoothing
  effect between different individual training examples in the score function
  \U so it is not merely the inexactitude of the ESF that elicits creativity,
  but also inherent learning dynamics given by supervised learning to not
  overfit as in other literature.

  \;

  On the other hand, at a higher level of abstraction, Li's theory of
  critical windows shows that a phase transition happens when locking in one
  of the features/classes of images, and so there is some granularity
  threshold where smoothing may or may not happen, and this is strongly
  dependent on the noise level (t) during the reverse process for denoising
  diffusers.

  \;

  \<bullet\> Denoiser

  <\eqnarray*>
    <tformat|<table|<row|<cell|D<rsub|t><around*|(|x|)>>|<cell|\<assign\>>|<cell|\<bbb-E\><around*|[|x<rsub|0>\|x<rsub|t>=x|]>>>|<row|<cell|s<rsub|t>>|<cell|=>|<cell|<around*|(|D<rsub|t><around*|(|x|)>-x|)>/\<sigma\><rsub|t><rsup|2>>>>>
  </eqnarray*>

  \<bullet\> Assume original data <math|x<rsub|0>> is a mixture of Gaussians

  <\eqnarray*>
    <tformat|<table|<row|<cell|D<rsub|t><around*|(|x|)>>|<cell|=>|<cell|<big|sum><rsub|k>q<rsub|k><around*|(|x|)>\<mu\><rsub|k>>>>>
  </eqnarray*>

  \<bullet\> Jacobian of the denoiser

  <\eqnarray*>
    <tformat|<table|<row|<cell|J<rsub|t><around*|(|x|)>>|<cell|=>|<cell|\<nabla\>D<rsub|t><around*|(|x|)>=<frac|Cov<rsub|q><around*|(|\<mu\>|)>|\<sigma\><rsub|t><rsup|2>>>>>>
  </eqnarray*>

  \<bullet\> The Mixture tree that gives hierarchy in how the total
  covariance splits

  <\eqnarray*>
    <tformat|<table|<row|<cell|J<rsub|t>>|<cell|=>|<cell|\<sigma\><rsub|t><rsup|-2><big|sum><rsub|\<nu\>>q<rsub|\<nu\>><around*|(|x|)>Cov<rsub|children<around*|(|\<nu\>|)>><around*|(|\<mu\>\|x|)>>>>>
  </eqnarray*>

  \<bullet\> Tangential eigenvalue in a level-<math|>\<ell\> gap = gain
  <math|g<rsub|\<ell\>><around*|(|x,t|)>>

  <space|1em>- can take <math|v<rsub|c>\<propto\>\<mu\><rsub|cat>-\<mu\><rsub|dog>>

  <\eqnarray*>
    <tformat|<table|<row|<cell|g<rsub|c><around*|(|x,t|)>>|<cell|=>|<cell|<frac|v<rsub|c><rsup|T>J<rsub|t><around*|(|x|)>
    v<rsub|c>|<around*|\<\|\|\>|v<rsub|c>|\<\|\|\>><rsup|2>>>>>>
  </eqnarray*>

  \<bullet\> Reverse probability-flow ODE near gap midpoint <math|m>

  <space|1em>- first-order taylor expansion

  <\eqnarray*>
    <tformat|<table|<row|<cell|D>|<cell|\<approx\>>|<cell|m+g<around*|(|x-m|)>>>|<row|<cell|<frac|d|dt>
    <around*|(|x-m|)>>|<cell|=>|<cell|-<frac|1|2><around*|(|g-1|)><around*|(|x-m|)>/t>>|<row|<cell|<around*|(|x-m|)>>|<cell|\<propto\>>|<cell|t<rsup|-<around*|(|g-1|)>/2>>>>>
  </eqnarray*>

  \<bullet\> Intuition for <math|g> (three modes)

  <space|1em>- <math|g\<gg\>1> : trajectories close to a leaf
  <math|\<rightarrow\>> commitment/memorization

  <space|1em>- <math|g\<less\>1> : trajectories contract onto <math|m>
  <math|\<rightarrow\>> barycenter collapse - blurry average

  <space|1em>- <math|g\<rightarrow\>1<rsup|+>> with
  <math|<with|font-shape|italic|<big|int><around*|(|g-1|)>d
  t/t\<less\>\<infty\>>> <math|\<rightarrow\>> trajectories are retained and
  gap is filled with smooth interpolation

  \<bullet\> Two parameter knob <math|<around*|(|t<rsub|0>,w<around*|(|\<cdummy\>|)>|)>>

  <space|1em>- from <math|\<sigma\><rsub|t>\<gtr\>\<sigma\><rsub|t<rsub|0>>>,
  run exact denoiser where nothing is smoothed

  <space|1em>- anything before <math|t<rsub|0>> is locked in and not blended
  in range<space|1em><math|<around*|(|T<rsub|upper>,T<rsub|lower>|)>>

  \ - Since <math|g\<approx\>\<Delta\><rsub|f>/w<rsub|t>,we<space|1em>have
  w<rsub|t>\<rightarrow\>\<Delta\><rsub|f>> gives
  <math|g\<rightarrow\>1<rsup|+>>

  \<bullet\> <math|\<Gamma\>> \U integrated excess gain <math|\<Rightarrow\>>
  smoothness effect

  <\eqnarray*>
    <tformat|<table|<row|<cell|\<Gamma\>>|<cell|\<assign\>>|<cell|<big|int><rsup|t<rsub|0>><rsub|0><around*|(|g<rsub|t>-1|)>/t
    d t>>|<row|<cell|g<rsub|t>>|<cell|=>|<cell|<frac|\<Delta\>|w<rsub|t>>>>|<row|<cell|<around*|(|x-m|)><rsub|0>>|<cell|=>|<cell|<around*|(|x-m|)><rsub|t<rsub|0>>e<rsup|\<Gamma\>/2>>>>>
  </eqnarray*>

  \<bullet\> <math|\<kappa\>> \U basin coeff <math|\<Rightarrow\>>
  memorization weight

  <\eqnarray*>
    <tformat|<table|<row|<cell|\<delta\><rsub|t>>|<cell|=>|<cell|\<kappa\>
    \<sigma\><rsub|t>>>|<row|<cell|>|<cell|=>|<cell|\<Delta\>-w<rsub|t>>>|<row|<cell|<big|sum><rsub|k>a<rsub|k>>|<cell|\<approx\>>|<cell|Pr<around*|(|<around*|\||Z|\|>\<less\>\<kappa\>|)>>>>>
  </eqnarray*>

  \;

  \;
</body>

<\initial>
  <\collection>
    <associate|font|Chalkduster>
    <associate|font-family|rm>
    <associate|page-medium|paper>
  </collection>
</initial>

<\references>
  <\collection>
    <associate|auto-1|<tuple|1|?|../../../../../.Xmacs/texts/scratch/no_name_17.tm>>
    <associate|auto-2|<tuple|1.1|?|../../../../../.Xmacs/texts/scratch/no_name_17.tm>>
  </collection>
</references>