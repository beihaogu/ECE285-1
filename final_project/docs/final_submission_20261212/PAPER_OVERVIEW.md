# What the paper does and how to read it

We ask whether a generative model can propose **new ways to arrange lithium
vacancies at a requested energy**. The spatial autoregressive model (AR) and
conditional variational autoencoder (CVAE) both generate more useful proposals
than uniform sampling and one-swap mutation. The radial CVAE's latent vector
adds little measured yield over its matched AR. Giving the CVAE a richer
structural encoder makes the latent vector useful for steering lithium
ordering. These are two different successes, and the paper measures both.

## How the sections fit together

| Part | Question it answers | Writer |
| --- | --- | --- |
| Abstract and introduction | Why generate vacancy patterns, and how does this extend conditional lattice generation used in materials design? | Ricardo |
| Data and representation | What does a mask mean? How do we attach energies and recognize two equivalent patterns? | Ricardo |
| Methods and evaluation | How do the generators build a mask, and what earns credit under an equal budget? | Varad explains generation. Ricardo defines yield. |
| Main results | How do uniform, mutation, radial AR and radial CVAE compare on the same 24-site task? | Varad |
| Posterior collapse | Does the radial decoder rely on the CVAE's latent vector? How can we tell? | Varad |
| Ablations and physical control | What changes when we vary the model, features or latent sampling procedure? Can the latent steer a physical property? | Beihao |
| Discussion and conclusion | What did the benchmark establish, and what would connect it to better atomic simulations? | Ricardo |

Read the [shared draft](main.pdf) for the flow, then open
[Varad's guide](VARAD.md) or [Beihao's guide](BEIHAO.md) for the evidence and
specific writing assignments.

## From a crystal to a learning problem

Lithium cobalt oxide has planes of candidate lithium sites between
cobalt–oxygen slabs. Removing lithium leaves vacancies. Two patterns with
the same number of vacancies can arrange them differently, so they can have
different energies. A generated pattern can help select a candidate for an
expensive follow-up calculation. This is the link to cathode modeling and to
Wakamiya and Ishikawa's paper, which used a CVAE to propose arrangements in
Pt–Ni catalyst surfaces under requested properties.
[Introduction and bibliography](sections/introduction.tex) · [Catalyst study](https://doi.org/10.1038/s41524-026-02075-0)

- **Output.** A mask $o=(o_1,\ldots,o_M)$ represents $M$ possible Li sites.
  A 1 means occupied and a 0 means vacant. We require exactly $n$ ones.
  In the main 24-site study, $n=12$. The model produces the occupancies.
  Atomic coordinates used for energy scoring come from the structures
  associated with those occupancies.
- **Physical identity.** The simulation cell repeats periodically. A
  translation that preserves the parent lattice may shift the bit string
  while representing the same arrangement. For example, on a four-site
  periodic ring, `1100` and `0110` describe adjacent occupied sites and
  belong to the same symmetry orbit. The alternating pattern `1010` is a
  different orbit. We give each orbit one canonical identity.
- **Energy label.** UMA and MACE are machine-learned interatomic potentials
  that predict the energy of a structure. For the 24-site comparison, the
  atoms have been moved by a specified potential toward a nearby energy
  minimum while keeping the cell fixed. At these relaxed endpoints, the
  three references are **UMA on MACE-relaxed geometries**, **UMA on
  UMA-relaxed geometries**, and **MACE on MACE-relaxed geometries**. The same
  vacancy masks are used across references. In the earlier 48-site study,
  we scored vacancy structures at the fixed parent coordinates and tested
  25%, 50% and 75% lithiation. Keep its yields with that protocol.
- **Condition.** A condition $c$ is the request supplied to the generator.
  It specifies the lithium count and an energy target. The main model uses a
  continuous percentile relative to the TRAIN energy distribution under that
  reference. For instance, asking for the median means $q=0.50$. To score
  that request, the generated mask must have an energy between the 44.4th
  and 55.6th TRAIN percentiles. We test nine such windows with 512 draws
  each. A separate comparison gives the generator only three labels, LOW,
  MIDDLE or HIGH, split at the 20th and 80th TRAIN percentiles. It uses the
  same nine windows to score it.

The 24-site experiment fits on 2,048 masks selected from the SEARCH
development catalogue. Once TRAIN is excluded, 7,808 SEARCH orbits can
qualify for novelty. VAL is used for validation diagnostics, and the separate
TEST partition is protected. TRAIN also sets the energy windows, so the
percentile refers to an explicit sample of vacancy patterns. It expresses
an energy rank in that sample. Equilibrium populations would require their
own physical model.
[Data and geometry protocols](sections/data.tex) · [Assessment boundaries](sections/evaluation.tex) · [Evidence index](../../artifacts/final_paper_20261212/README.md)

## How the generative models work

### AR builds the pattern one site at a time

A generative model learns a probability distribution from examples and then
draws new examples from it. Our conditional model learns $p(o\mid c)$, a
distribution over vacancy masks for the given request. **Autoregressive**
means the model predicts each new site given the sites it has assigned so far.
The probability chain rule gives

$$
p_\theta(o\mid c)=\prod_{i=1}^M p_\theta(o_i\mid o_{<i},c).
$$

Here $o_{<i}$ is the prefix of earlier assignments and $\theta$ denotes the
learned decoder weights. This factorization is exact. A gated recurrent unit
(GRU) learns the individual probabilities. It carries a hidden state from
one step to the next. The radial version also sees occupancy summaries of
nearby sites grouped by distance, along with the remaining Li count.
The summaries are **causal** in the generation order. They use previous
assignments and the known lattice while marking future assignments as unknown.

During training, the decoder sees the **true** prefix from a TRAIN mask
and learns to predict the next bit. This is called **teacher forcing**.
During generation it uses the bits it sampled itself. If it has already placed
all $n$ lithium atoms, the remaining sites must be vacant. If it has two
lithium atoms left and two sites left, both must be occupied. At other
steps, we draw a Bernoulli outcome from the predicted probability of
occupancy. The count rule keeps the result valid even though the sequence is
random.

**Maximum likelihood** fits the AR by making the observed masks more
probable. Minimizing negative log likelihood gives the sum of binary
cross-entropies over the free site decisions. A forced decision has
probability one and contributes zero loss. The uniform and mutation
baselines also obey the count. Uniform chooses $n$ labeled sites at random.
Mutation takes a TRAIN pattern in the requested interval and swaps an
occupied site with a vacancy. [Model section](sections/model_varad.tex) · [Training recipe](../../scripts/final_paper_20261212/README.md)

### The CVAE gives that decoder a latent vector

A **latent** variable is an internal variable we introduce to explain
variation across examples. It comes without a measured target in the
standard CVAE. Our main CVAE uses a two-dimensional vector $z$. The request
$c$ says what we asked for. The vector $z$ can carry extra information about
how an entire pattern is arranged at that request. For instance, configurations
at similar energies could have different ways of distributing Li across layers.
Whether $z$ actually captures such variation is an experimental question.

**Training.** The encoder gets the full training mask and request. It produces
a Gaussian mean $\mu_\phi(o,c)$ and standard deviation $\sigma_\phi(o,c)$.
Together these define $q_\phi(z\mid o,c)$, the encoder's approximation to
the posterior distribution of $z$ given a mask. We draw
$\epsilon\sim\mathcal N(0,I)$ and compute
$z=\mu_\phi+\sigma_\phi\odot\epsilon$, where $\odot$ multiplies components
element by element. This is **reparameterization**. Keeping the random draw
separate lets gradients reach the encoder's mean and scale. The decoder
then uses the same chain rule as AR for $p_	heta(o\mid z,c)$, with the
same $z$ supplied at every site.

**Generation.** A full mask is unavailable at the start. We draw $z$ from
the prior $p(z)=\mathcal N(0,I)$, meaning each component starts as an
independent normal draw with mean zero and variance one. We give that draw
to the decoder with the request. The decoder then draws the occupancy
decisions one by one. The AR
control has the same site-by-site sampling procedure with the latent input
omitted. At the decoder level, the trained CVAE also generates
autoregressively.

**Loss.** The CVAE must reconstruct training masks while encoding them in a
way that makes prior samples useful. The minimized objective is

$$
\mathbb E_{q_\phi(z\mid o,c)}[-\log p_\theta(o\mid z,c)]
+\beta\,D_{\mathrm{KL}}\big(q_\phi(z\mid o,c)\,\Vert\,p(z)\big).
$$

The first term is the same kind of sitewise reconstruction loss as in AR,
averaged over encoder draws. The second term is the **Kullback–Leibler
divergence**, or KL, which penalizes moving the encoded distribution away
from the prior. $\beta$ sets its weight. The main CVAE warms up to 0.1.
At $\beta=1$, the negative of this loss is the standard **evidence lower
bound** (ELBO) on the log probability of the mask. Computing
$p_\theta(o\mid c)$ exactly would require averaging the decoder probability
over all $z$ under the prior. Variational inference replaces that computation
with a tractable training objective using the encoder. The gap from the ELBO to the
true log probability is the KL divergence from the encoder's approximation
to the model's exact posterior. The gap is nonnegative, which makes the
ELBO a lower bound. With $\beta=0.1$, we use a weighted version of that
objective.

Reconstruction and generation answer separate questions. Reconstruction
can use a latent drawn by an encoder that has already observed the answer.
The proposal test draws a latent from the prior, samples a fresh mask
and asks whether the result earns credit.
[Model section](sections/model_varad.tex) · [VAE and CVAE references](references.bib)

### Why a latent can be easy to ignore

If the encoder returns the same distribution as the prior for every mask,
its KL is zero and $z$ carries no information about which mask was encoded.
This is **posterior collapse**. In a powerful AR decoder, the prefix, Li
count, energy request and neighbors already help predict the next site.
The KL term then makes encoding extra information costly. This explains why
collapse is plausible and motivates measuring the effect of changing $z$
directly.

Look at three things together. **Validation KL** indicates how close the
posterior is to the prior. **A paired latent intervention** asks how the
generated masks and yields change when we alter $z$ and keep the request and
site-sampling random draws fixed. **The matched AR control** shows the yield
available with the same decoder inputs except for $z$. A latent can change
individual masks while the number of useful hits stays nearly the same.
The tests answer both questions. [Collapse section](sections/collapse_varad.tex) · [Intervention figure](figures/latent_control.pdf)

### How the ablations probe different ideas

An **ablation** changes one design choice, or a clearly defined group of
choices, then compares with a matched control. Neighbor features give a
decoder local context. Radial shells group neighbors by distance. Angular
features also distinguish directions. **SOAP** features summarize local
atom density around each candidate Li site. They enter the encoder during
training and are computed on pristine-derived vacancy geometries. Their
effect can reach generation through $z$.

For SOAP, we also tested **calibration**. Within each energy window, we fit
a Gaussian to the TRAIN encoder's posterior moments and draw from it with
the trained decoder frozen. This changes which latent values enter the
decoder. A separate intervention moves $z$ along a TRAIN-fitted direction
and measures layer ordering, the strength of a particular periodic
variation in Li occupancy across layers. The **joint** test counts a mask
only if it meets both its requested energy window and its order target.

The local decoder restricts what earlier sites can inform a decision.
The layer-first decoder allocates lithium to layers before filling sites.
The masked denoiser learns to recover deliberately hidden occupancies and
generates by revealing groups of sites under a count constraint.
[Beihao's guide](BEIHAO.md) · [Ablation results](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md)

## What counts as a useful sample

A hit is a valid pattern that is new under our symmetry and exclusion rules
and whose scored energy falls in the requested window. Count each qualifying
orbit once and divide by **all** attempts. For example, if 12 attempts give
five in-window hits but two repeat already counted orbits, the useful yield
is $3/12=25\%$, assuming the three distinct hits are eligible. Novelty alone
uses the same denominator and drops the energy requirement. The 18-request
joint energy-and-order comparison also checks the order target, deduplicates
within each request and averages its request yields.

A $27\%$ yield describes efficiency under the specified proposal budget,
scoring reference and novelty boundary. Separately, the **sample standard
deviation** across paired fits describes how much that result changed with
training and proposal seeds. A difference of 20% to 27% is 7 percentage
points. For a paired contrast, subtract the two methods' yields within each
replicate before summarizing those differences. [Yield definition](sections/evaluation.tex) · [Results and paired contrasts](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md)

## What the results support

On the **24-site development benchmark**, these are the mean percentages of
all attempts that yield a new pattern in the requested energy window. Each
entry averages five paired fits or sampler replicates.

| Sampler | UMA on MACE endpoints | UMA on UMA endpoints | MACE on MACE endpoints |
| --- | ---: | ---: | ---: |
| Uniform fixed count | 7.80% | 7.77% | 8.21% |
| One-swap mutation | 19.91% | 20.57% | 18.80% |
| Percentile-conditioned radial AR | 26.60% | 26.19% | 24.51% |
| Percentile-conditioned radial CVAE | 27.34% | 26.53% | 25.01% |

- **Conditioning matters.** Both spatial generators beat the baselines.
  Using a continuous percentile instead of three broad classes improves
  five-fit CVAE yield by 8.83–10.47 percentage points across the three
  references, using the same nine evaluation windows. The paired radial
  CVAE–AR yield differences are below one point on average, with sample SDs
  of about 1.2–1.4 points. These fits leave a latent-specific yield advantage
  unresolved. The historical 48-site study separately supports using
  distance-resolved context. Keep its coarser requests and novelty boundaries
  with its reported values.
- **The reference matters.** Replaying the original CVAE's fixed proposals
  shifts yield from 27.34% under UMA on MACE to 18.65% under native MACE.
  Training on the same masks with native MACE labels then gives 25.01% when
  generating new proposals and scoring with that reference. Each reference
  uses its own TRAIN boundaries. This shows why rescoring and retraining
  are separate comparisons.
- **The radial latent has little measured effect on yield.** In the mixed
  reference, setting $z=0$ changes the orbit in 13.49% of paired draws but
  changes useful yield by only $-0.048\pm0.351$ percentage points.
- **SOAP gives physical steering, with a yield trade-off.** Sampling the
  latent from another validation mask’s posterior in the same energy window
  increases mixed-reference reconstruction loss by 8.79 ± 0.46 nats per
  mask. This measures its use of mask-specific information. Zeroing the SOAP
  latent cuts yield by roughly 9–10 points. Moving along a direction
  fitted after training changes average layer order by about 1.4–1.5
  TRAIN standard deviations across the
  three references. In the mixed reference, calibrating latent sampling
  improves SOAP energy-only yield from 21.43% to 23.74%. Radial AR gives
  26.60% on that energy-only task. On the separate joint task, original
  SOAP, calibrated SOAP and explicitly order-conditioned AR give 9.38%,
  9.41% and 11.72%, respectively, in the mixed reference.
- **The choice of spatial features and decoder matters.** Splitting radial
  context into three distance shells helped both N48 models in the matched
  comparison. The tested angular features gave no consistent gain. In the
  N24 study, the local and layer-first decoders yielded fewer qualifying
  patterns than their radial controls. These results apply to the tested
  feature and decoder choices.
- **Novelty alone can favor a different method.** On the matched three-fit
  mixed-reference denoising comparison, the denoiser produces 54.73% novel
  patterns versus 49.43% for radial AR. Useful yield is 16.90% versus 26.97%.
  More exploration can come with less control of the requested energy.

Together, these results establish a conditional proposal capability on
MLIP-scored development data. Accuracy against density functional theory
(DFT), equilibrium populations, and improved interatomic-potential training
would each require their own validation. [Full benchmark and SDs](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md) · [Paired intervention data](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_results.csv) · [Historical N48 evidence](../../artifacts/final_paper_20261212/results/n48/frozen_final/)

## Connections to the ECE 285 material

- **Probability and maximum likelihood.** AR applies the probability
  chain rule to a constrained discrete object. Teacher forcing evaluates its
  likelihood using observed prefixes. Generating new outputs replaces those
  prefixes with the model's own draws.
- **Variational inference and VAE learning.** The CVAE uses the
  reparameterization, posterior, prior, reconstruction term and KL penalty
  from the class's VAE material. Here the observation is a binary crystal
  mask and the external condition asks for particular properties. Collapse
  and the latent interventions test what the representation contributes to
  generation.
- **Denoising.** The pilot illustrates learning to recover hidden parts of
  a corrupted example. Its implemented generation rule is a discrete staged
  reveal with exact-count constraints. The course's diffusion models give
  broader context for corruption and recovery.
- **Evaluating generations.** Training loss describes how the model fits
  its data. Sample-level metrics describe what it produces afterward. Here
  the samples are crystal patterns, so we check physical symmetry and
  energy targeting directly. The novelty and yield metrics can rank two
  samplers differently, as the denoising comparison shows.
- **Synthetic training data.** The proposed application is to generate
  candidate structures for follow-up labels. The paper measures the
  quality of those proposals. Testing their value as downstream training
  data is a separate experiment.
