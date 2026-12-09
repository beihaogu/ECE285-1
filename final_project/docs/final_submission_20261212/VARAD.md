# Varad's writing guide

Edit [model](sections/model_varad.tex), [main results](sections/results_varad.tex),
and [posterior collapse](sections/collapse_varad.tex). Aim for about two pages
including the main table. Ricardo covers data, novelty, and the yield definition.
Beihao covers SOAP steering, joint targeting, and other interventions.

## Model and baselines

- Describe how a GRU writes the mask in a fixed order. At site $i$, it sees
  the request, its running state, the remaining Li count, and summaries of
  already assigned neighboring sites. When feasibility forces an occupied
  site or vacancy, the sampling rule enforces it. Explain how this keeps every
  sample at the requested count.
- Introduce the encoder's Gaussian mean and variance, the reparameterized draw
  during fitting, and the standard Gaussian draw used at generation. Explain
  reconstruction as the sum of per-site Bernoulli negative log probabilities
  over unforced decisions. Exact-count constraints give a forced decision
  probability one and zero reconstruction loss. Describe the annealed KL as a penalty for departing from the prior. Add an
  equation with named terms. In the AR control the same site-by-site reasoning
  uses the observed request and prefix, with the latent input omitted.
- Describe uniform sampling of labeled masks at fixed count, followed by
  symmetry reduction for scoring, and a one-swap donor mutation. Each
  mutation moves one Li from an occupied site to an empty site. Donors come from
  TRAIN in the requested interval. Explain early feasibility and symmetry
  evaluation in the experimental setup rather than a second derivation.
- Report the main settings from the saved recipes (two latent dimensions for
  N24, Adam, width 64, batch 512, 4,000 updates, five paired fits). Describe the
  historical N48 settings only if you use that experiment. [Training code and recipes](../../scripts/final_paper_20261212/README.md)

## Main results

Use [Table 1 source](tables/n24_main.tex), the [three-way result table](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_results.csv),
and [paired contrasts](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_contrasts.csv).
The main outcome is percent of all attempts that produce a distinct eligible
mask with an energy in the requested window. The table uses nine windows and
512 attempts per window.

- Start with the four-method comparison. In the mixed reference, yield goes
  from 7.80% uniform to 19.91% mutation, 26.60% radial AR, and 27.34% radial
  CVAE. AR and CVAE also beat mutation under each native reference. When
  reporting mean differences, compute them within each seed before taking the
  mean and sample SD. The radial CVAE minus AR contrasts are
  +0.73 ± 1.35, +0.33 ± 1.40, and +0.51 ± 1.24 percentage points for mixed,
  native UMA, and native MACE. These fits give limited evidence for a
  latent-specific yield gain.
- Explain why a continuous percentile request may be easier to use than a
  broad label. On the **same nine-window assessment**, the CVAE gains
  8.83–10.47 points over three-bin conditioning across the three references.
  The coarse condition groups windows during training. Continuous raw energy
  is an intermediate check. Separate changes in the request representation
  from changes in the score reference.
- Use fixed-proposal replay to interpret the reference sensitivity. The
  original CVAE's 27.34% becomes 26.78% under UMA on UMA and 18.65% under MACE
  on MACE. Each evaluator uses its own TRAIN thresholds. Training under MACE
  and evaluating with that same reference gives 25.01%. The first comparison
  changes scoring for the same masks. The latter changes the training labels
  with the mask cohort held fixed. [Frozen replay and native-training results](../../artifacts/final_paper_20261212/results/n24/three_way/)
- If you add the older N48 result, label its three composition and coarse
  request setting. Its 62–63% values use a different candidate pool, proposal
  protocol, and history. A small radial-context result is enough. [Frozen N48 summaries](../../artifacts/final_paper_20261212/results/n48/frozen_final/)

## Posterior collapse

Explain why reconstructing masked patterns accurately can coexist with weak
latent use. During fitting the powerful decoder already sees the true prefix,
and both training and generation supply composition, energy, and local
context. The KL term charges for departures from the prior. If the prefix and
request already predict most decisions, the decoder gains little by relying on
the encoder. This is a plausible mechanism supported by diagnostics.

State separately what the experiments measured. Compare per-fit KL, generated
orbit changes, yield change after zeroing the latent, and the matched AR yield.
A paired latent change can swap particular configurations while preserving the
rate of correct-window discoveries. Zeroing the radial vector changes mixed
yield by −0.048 ± 0.351 percentage points. Close with a bridge to Beihao's SOAP
case, where intervening on the latent has a much larger effect. [Per-seed diagnostics and comparison](../../artifacts/final_paper_20261212/results/n24/three_way/) · [Latent figure](figures/latent_control.pdf)

Before review, confirm every percentage has a named reference, split, and
denominator. Use percentage points for subtraction and sample SD for
across-fit variability. Keep TEST outside analysis and tuning.
