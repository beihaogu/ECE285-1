# Varad's revision guide

[Read the paper overview and DGM primer](PAPER_OVERVIEW.md)

Your three-page preview explains the exact-count decoder clearly and makes the
case for comparing CVAE with AR using paired runs. Keep that structure. The main
revision is to lead with the paper's current 24-site comparison and use the
48-site results as supporting evidence for spatial context and latent behavior.
Aim for about two pages including the existing main table. Ricardo covers data,
symmetry, and the yield definition. Beihao covers representation and decoder
ablations, SOAP, and attempts to make the latent useful.

## What to keep and change from the preview

| In your preview | For the shared draft |
| --- | --- |
| **Protocol.** Exact Li count, site-by-site GRU, causal neighbor summaries, and a short explanation of the reconstruction and KL terms. | Keep this explanation in [the model section](sections/model_varad.tex). State that the *neural* models use a GRU. Present uniform sampling and one-swap mutation as separate algorithms. Describe the 24-site settings first. |
| **Table 1 and Figure 1.** A clear baseline ladder and individual-fit dots. | Use the existing [24-site main table](tables/n24_main.tex), which includes all three energy references. Your 62.0% UMA / 63.5% MACE result is useful as a short, labeled 48-site example. The preview's full historical table and bar chart would repeat much of the comparison. |
| **Posterior collapse.** The explanation of an AR decoder already having the prefix, and the distinction between reconstruction and generation. | Keep both. Describe small KL and inactive coordinates as diagnostics, then use the matched AR comparison and the intervention on $z$ to assess what the decoder actually uses. |
| **Figure 2 and Table 2.** Learning curves and paired comparisons for $D=1,2,4$. | Keep the idea of looking at trajectory and paired changes. For the main text, reference the [24-site latent intervention figure](figures/latent_control.pdf). The 48-site dimension table can support a short historical note. Its proposal pool and novelty history differ from your first table, so give it its own scope if included. |
| **Takeaway.** Spatial context is the clearest source of the 48-site improvement. | Tie that claim to the matched graph-CVAE context comparison. Phrase the AR result as “the radial CVAE showed little incremental energy-window yield over the matched radial AR.” A richer encoder can give useful latent control, which leads into Beihao's section. |

Your first table uses the frozen 48-site assessment with 12, 24, or 36
occupied Li sites, three energy classes, a 278,382-orbit novelty history, and
three replicates. In that assessment, adding context to the graph CVAE moved
UMA yield from about 34.4% to 62.0%. This version used nearest-shell and
distance-decay weightings for the occupied, vacant, and unassigned fractions.
The later three-shell comparison and your paired dimension table use their own
protocols. MACE scored a prespecified subset of the same historical proposals
using MACE-derived cutoffs, which provides a second surrogate check.
[Historical audit](../../reports/conditioning_20261107/independent_final_metrics/README.md) · [Context implementation and assessment](../CONDITIONING_STUDY.md#measured-spatial-development-result-and-its-latent-limitation) · [Later dimension study](../../artifacts/final_paper_20261212/results/n48/development/dimension_sweep.tex)

## Write the three sections in this order

### 1. Model and baselines

Edit [`sections/model_varad.tex`](sections/model_varad.tex), which is included
under `sec:methods`. Follow Ricardo's notation $o_i$ for occupancy, $M$ for
the number of sites, and $c$ for the request. Factor the conditional probability
into one site decision at a time. Explain how the hidden state, previous
occupancy decisions, remaining Li count, and radial neighbor summaries feed the
GRU. At each site, a zero remaining count forces vacancy. If the remaining
count equals the number of sites left, occupancy is forced. Both cases have
probability one and contribute zero reconstruction NLL.

During CVAE fitting, the encoder takes the complete mask and condition and
outputs the Gaussian mean and variance. Explain the reparameterized draw, the
sum of Bernoulli negative log likelihoods on unforced sites, and the annealed
KL penalty. Sampling starts with $z$ drawn from the standard normal prior. The
matched AR uses the same count-constrained radial decoder without the input $z$
or a KL term. Give the main 24-site settings once: $D=2$ for the CVAE, width 64,
batch 512, Adam, 4,000 updates, and final KL weight 0.1. Introduce uniform
fixed-count draws over labeled masks and mutation of a TRAIN donor in the
requested interval by exchanging one occupied and one vacant site. Link the
model text to Ricardo's existing yield equation, `eq:useful-yield`.
[Exact training recipe](../../scripts/final_paper_20261212/README.md) · [Evaluation subsection](sections/evaluation.tex)

### 2. Main sampling results

Edit [`sections/results_varad.tex`](sections/results_varad.tex). Keep
`sec:results` and the existing table input, `tables/n24_main`. Start with the
four-method comparison on the shared 2,048-mask TRAIN cohort at 12 of 24 Li
sites. The three columns use UMA on MACE-relaxed endpoints, UMA on its own
endpoints, and MACE on its own endpoints. Each reference has its own TRAIN-based
energy boundaries. State which reference you mean when quoting a number.

- **Baseline ladder.** Under UMA-on-MACE, uniform, one-swap mutation,
  percentile radial AR, and percentile radial CVAE yield 7.80%, 19.91%,
  26.60%, and 27.34%. The two neural models also beat mutation under both native
  references. CVAE minus AR is $+0.73\pm1.35$, $+0.33\pm1.40$, and $+0.51\pm1.24$
  percentage points for the mixed, native UMA, and native MACE references.
  These are means and sample SDs of the five within-seed differences.
- **Conditioning.** The headline rows use a continuous scalar giving the
  desired TRAIN energy percentile, for example the median. Scoring uses nine
  TRAIN-derived windows, each with 512 attempts per fit. The separate
  `multibin` run supplies three labels (LOW, MIDDLE, HIGH), split at the
  20th and 80th TRAIN percentiles. Each of the same nine scoring windows gets
  the coarse label of its midpoint. Under UMA-on-MACE, this gives 17.05% AR
  and 16.87% CVAE. The nine-window grid uses the same success criterion for
  all conditioning methods. Use continuous
  energy in eV/atom as an intermediate comparison if space permits.
- **Reference sensitivity.** The original CVAE's saved proposals yield
  27.34% with mixed scoring, 26.78% with native UMA scoring, and 18.65% with
  native MACE scoring. Retraining on MACE labels for the same TRAIN masks
  gives 25.01% under native MACE. Distinguish replay of fixed masks from
  generating new masks after retraining. Keep this about surrogate reference
  sensitivity on the SEARCH development catalogue. Relative to the mixed
  reference, native UMA changes the relaxation model and keeps UMA as scorer.
  Native MACE changes the scorer on the same MACE-relaxed geometries.
- **Historical context.** Use the 48-site result for one concrete example of
  why neighbor summaries help. Put its parent size and three Li counts
  alongside the number. The larger percentages arise under a different yield
  protocol and cannot be used to measure a gain over the 24-site model.

[Three-way results](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md) · [Paired contrasts](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_contrasts.csv) · [Frozen proposal replay](../../artifacts/final_paper_20261212/results/n24/three_way/frozen_proposal_summary.csv)

### 3. Diagnose the radial CVAE's latent behavior

Edit [`sections/collapse_varad.tex`](sections/collapse_varad.tex), preserving
`sec:collapse`. The shared figure in Beihao's section is `fig:latent-control`.
You can refer to panel (a) here. Separate the following observations and the
mechanism that could explain them.

1. **Small KL and inactive coordinates.** In exact posterior collapse, the
   encoder returns the prior regardless of the input mask. Small validation
   KL is evidence that the encoder distributions are close to the prior.
   Where your historical table uses “active,” specify the across-VAL variance
   of the posterior **mean** of each coordinate, with a threshold of
   $10^{-3}$. The mean posterior **variance** (around 0.9 in your paired table)
   instead measures the spread of the distribution around each encoded mean.
   High KL in the dense runs shows a departure from the prior. It does not by
   itself establish what the decoder uses or why the dense runs yield less.
   If you keep a learning curve, label its 48-site VAL scope. Keep that curve
   separate from cross-study plots of yield versus KL.
2. **Intervention and matched AR.** In the mixed 24-site reference, with the
   energy request and site-sampling draws fixed, setting $z=0$ changed the
   generated symmetry orbit in 13.49% of paired draws. It changed the
   novel correct-window yield by only $-0.048\pm0.351$ percentage points.
   That makes “some structures depend on $z$, with little measured yield
   benefit” more precise than “the decoder ignores $z$.” The paired AR
   differences are small compared with their variability. The measurements
   do not establish exact equivalence. Cite the recorded pairing when
   describing shared data order or sampling draws. Matching seed numbers alone
   does not verify either.
3. **Explanation and bridge.** The decoder can already predict much of the
   next decision from the true prefix during fitting, the requested count
   and energy, and nearby sites. The KL penalty then makes reliance on the
   encoder costly. Present this as an explanation consistent with the
   diagnostics. Your dense-CVAE example illustrates that reconstruction with
   encoder samples can improve while generation from the prior shows lower
   yield. Treat a posterior–prior mismatch as a possible explanation. End
   by pointing to Beihao's tests of whether an encoder with more physical
   information can make $z$ useful for steering.

[Latent interventions](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_results.csv) · [Fit-level evidence](../../artifacts/final_paper_20261212/results/n24/three_way/per_seed.csv) · [Existing bibliography](references.bib)

## AI writing handoff

Read the [paper overview and DGM primer](PAPER_OVERVIEW.md) first. It covers
the full paper structure, the shared results, and the relationship between
autoregressive sampling and the CVAE. Paste the prompt below into ChatGPT or
Claude and attach the overview with these files:

- [This guide](VARAD.md), your earlier `section_varad.tex` preview, and the
  current [model](sections/model_varad.tex), [results](sections/results_varad.tex),
  and [collapse](sections/collapse_varad.tex) fragments.
- [The main manuscript](main.tex), [Ricardo's data section](sections/data.tex),
  and [yield definition](sections/evaluation.tex). Include
  [the bibliography](references.bib) if asking for citations.
- [The 24-site results](../../artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md)
  and [paired contrasts](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_contrasts.csv).
  Attach the linked historical audit if carrying a numerical 48-site example forward.

> Revise my ECE 285 paper sections using the attached VARAD.md as the
> assignment. Preserve the clear explanations from my preview. Where evidence
> differs, use the current shared manuscript and the published result tables.
> Lead with the 24-site SEARCH benchmark and continuous percentile
> conditioning. Give the 48-site frozen result its own context if retained.
> Return three separate LaTeX fragments for model_varad.tex, results_varad.tex,
> and collapse_varad.tex, with a combined target of about two pages including
> the existing table. Keep the headings and labels from the current
> fragments, including the table input. Return fragments ready for the shared
> build, with the document preamble in main.tex. Reuse the data and yield definitions
> and point to the shared latent figure in Beihao's section. Explain the decoder,
> conditioning, and latent diagnostics in plain technical language. Distinguish
> changes in individual samples from changes in yield. Give every numerical
> claim its reference, comparison, and sample scope. Use the existing
> bibliography keys where needed. After the LaTeX, give me a short
> claim-to-source list and flag any statement the supplied files do not
> verify. Keep uncertain claims out of the draft until I can verify them.

Review the returned claims against the linked rows. In particular, check
whether a value uses the three-fit historical assessment, a separate
five-fit dimension study, or the five-fit 24-site comparison. Use sample SD
for the published error bars and reserve “confidence interval” for an
interval with a documented calculation. Use the [shared build instructions](README.md#build-and-edit)
to check labels and page length. Open your pull request from a personal
writing branch into `project/final-paper-20261208`. Include the three revised
fragments and any new figure source with the evidence for its caption.
[Shared workflow and review checklist](README.md#ai-assisted-writing)
