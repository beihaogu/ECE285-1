# Beihao's writing guide

Read Sections 2–5 of the [reviewed Ricardo–Varad draft](reviews/ricardo_varad_pr2_reviewed.pdf).
It includes Varad’s model, results and posterior-collapse sections from
[PR #2](https://github.com/rsilvabuarque/ECE285-1/pull/2) with Ricardo’s
sections and the review wording corrections. The [project overview](PAPER_OVERVIEW.md)
gives the scientific context. Your deliverable is [Section 6](sections/ablations_beihao.tex),
about two pages including the [existing intervention figure](figures/latent_control.pdf).

Varad ends Section 5 with a specific finding. In the radial CVAE, changing
the latent can change the mask while barely changing energy-window yield.
Your section answers the next question: **Does a richer encoder give us a
way to control the arrangement of Li, and does that help a user who requests
both a particular energy and a particular ordering?** This is the evidence
behind the second half of the abstract and the conclusion.

## The three comparisons to lead with

1. **Change the encoder and measure what the latent controls.** Refer back to
   Ricardo's description of SOAP, the site descriptor that summarizes the
   surrounding atoms. In the baseline graph encoder, sites exchange information
   with neighbors. The network averages Li-site and host features separately
   and combines them with the request to predict the latent mean and variance.
   The SOAP variant adds a learned projection of SOAP features to the Li-site
   inputs at training time. The decoder still sees the request, the sampled
   latent, and previous site decisions. The richer encoder also adds parameters.
   If quoting input width, say *390 channels, 146 active after TRAIN scaling*.
   The near-constant channels are set to zero.
   [Encoder implementation](../../scripts/final_paper_20261212/archive/source_project/src/cathode_cvae/learning/soap_graph_encoder.py) · [Feature preparation](../../scripts/final_paper_20261212/archive/source_project/scripts/local_latent_20261124/build_soap_cache.py)

   Interpret the two panels of `fig:latent-control`, Figure 3 in the reviewed
   copy. Panel (a) measures sensitivity. Under the mixed reference, replacing
   the SOAP latent with zero costs **9.75 ± 1.75 percentage points** of
   energy-only yield over five paired fits. Section 5 already supplies the
   radial comparison. Panel (b) measures steering. Define order as the
   power of the first layer-normal Fourier mode of Li occupancy. It measures
   how strongly occupancy varies across layers in that particular pattern.
   Within each TRAIN energy window, center the encoded means and order values.
   Their covariance gives a latent direction associated with the measured
   order. When decoding, move only the projection on this direction from
   the standard-normal 10th to 90th percentile and hold the perpendicular
   component, energy request and site random draws fixed. The measured
   shift is **+1.449 ± 0.136 TRAIN standard deviations** for SOAP under the
   mixed reference. Explain that 1.449 describes a physical response in
   units of the training spread, and 0.136 describes variation across fits.
   [Intervention implementation](../../scripts/final_paper_20261212/archive/source_project/scripts/local_latent_20261124/latent_intervention.py) · [Intervention measurements](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md#latent-interventions)

2. **Change how the trained SOAP model samples its latent.** Compare draws
   from the standard normal with draws from a Gaussian fitted to the TRAIN
   encoder's posterior moments in each energy window. The encoder and decoder
   weights stay fixed. On **energy only**, mixed-reference SOAP yield rises
   from **21.43% to 23.74%**. The paired gain is **2.31 ± 0.81 points**.
   For context, radial AR achieves **26.60%** and radial CVAE **27.34%**
   under the same energy evaluation. This comparison explains what
   calibration buys without attributing the change to model retraining.
   [Energy results and paired contrasts](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md)

3. **Ask whether steering meets a user's joint request.** For each of the
   nine energy windows request low or high layer order. A hit must be a
   distinct eligible SEARCH orbit, in the energy window, and at/below the
   window's TRAIN 25th percentile of order or at/above its 75th, respectively.
   Deduplicate within each request, divide by all 512 draws, then average the
   18 request yields (9,216 draws per fit). The explicit-order AR receives the
   order target directly. The calibrated SOAP comparison preserves the same
   target projection on the steering direction while resampling the remaining
   latent variation. On **energy and order together**, mixed-reference yields
   are **9.38%** for original SOAP, **9.41%** for calibrated SOAP and **11.72%**
   for explicit-order AR. Calibration changes joint yield by **+0.03 ± 0.17
   points** in this reference. Explicit AR has the highest joint yield under
   all three energy references. A compact table can place the three joint
   methods side by side if space permits. [Joint scoring](../../scripts/final_paper_20261212/archive/source_project/scripts/soap_training_20261125/joint_order.py) · [Calibrated joint sampler](../../scripts/final_paper_20261212/archive/scripts/calibrated_joint.py) · [Paired comparisons](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_contrasts.csv)

## Supporting ablations

Use the **masked denoiser** for one short example of why novelty and useful
yield can favor different models. On the three matched mixed-reference seeds,
novelty is 54.73% for the denoiser and 49.43% for radial AR. Correct-window
novel yield is 16.90% and 26.97%, respectively. Other decoder or training
ablations can share one sentence if they help interpret the main result.
[Matched three-seed comparison](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md)

The five-fit 48-site shell comparison can support the abstract's spatial
feature claim in one line. Three distance shells improve balanced UMA yield
over nearest-shell plus distance-decay summaries by 1.96 ± 0.32 points for
CVAE and 2.83 ± 1.46 for AR. Varad already covers the older three-fit result
for adding context. Angular summaries, the separate supervised vacancy-pair
study, and your independent audit are available if a specific observation
helps the argument. Keep the vacancy-pair observable separate from 24-site
layer order. Identify proposed follow-up experiments as proposals.
[Shell effects](../../artifacts/final_paper_20261212/results/n48/frozen_final/static_paired_contrasts.csv) · [Angular study](../../reports/angular_20261110/report.tex) · [Vacancy pairing](../../artifacts/final_paper_20261212/results/n48/anchor_common_pool/) · [Independent audit](https://github.com/rsilvabuarque/ECE285-1/pull/1)

## AI writing handoff

Attach [the reviewed report](reviews/ricardo_varad_pr2_reviewed.pdf), [this guide](BEIHAO.md),
[the paper overview](PAPER_OVERVIEW.md), [your current fragment](sections/ablations_beihao.tex),
[the figure](figures/latent_control.pdf), [the results](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md)
and [paired contrasts](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_contrasts.csv).
For exact intervention values use [the metric table](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_results.csv).
Include [references.bib](references.bib) for citations and the relevant
source table for any optional 48-site comparison. The same prompt works in
ChatGPT or Claude.

> Read the reviewed Ricardo–Varad PDF through Section 5 and draft Section 6
> in my voice using BEIHAO.md. Return one LaTeX fragment for ablations_beihao.tex
> of about two pages including the existing figure. Preserve sec:ablations,
> fig:latent-control, and the figure path. Use cross-references for figure and
> section numbers. Begin with the question left by Varad's radial intervention.
> Explain the single encoder change, what each figure panel measures, and how
> the TRAIN-derived direction was tested. Then compare standard and calibrated
> SOAP on energy alone. Define the 18-request joint test and compare its two
> SOAP samplers with explicit-order AR. Write for readers who understand a
> basic CVAE but have never measured order in a crystal.
>
> Use one matched three-seed denoiser comparison to illustrate the difference
> between novelty and yield. Give any 48-site evidence its own context.
> Distinguish measured outcomes from explanations, distinguish TRAIN units
> from variation across fits, and state the energy reference for reported
> results. Include a separate claim-to-source list giving the metric row,
> comparator, denominator, and fit count. Flag unsupported claims for me
> to verify before including them.

Check the returned numbers against the linked tables, build the paper, and
send the reviewed fragment on a personal writing branch targeting
`project/final-paper-20261208`. [Shared workflow](README.md#ai-assisted-writing) · [Build instructions](README.md#build-and-edit)
