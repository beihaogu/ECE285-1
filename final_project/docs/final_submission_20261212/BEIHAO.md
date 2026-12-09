# Beihao's writing guide

Edit [ablations and physical control](sections/ablations_beihao.tex). Aim for
about two pages including the [latent intervention figure](figures/latent_control.pdf).
Your independent audit can corroborate the interpretation of weak latent use.
Use matched generation and physical interventions for the numerical claims.
[Your audit PR](https://github.com/rsilvabuarque/ECE285-1/pull/1)

## Which representation choices help yield?

- Use the N48 comparisons to explain how several distance shells give the
  decoder access to progressively farther assigned neighbors. Using three
  shells instead of a pooled feature improves balanced UMA yield by
  1.96 ± 0.32 points for the CVAE and 2.83 ± 1.46 points for AR across five
  paired fits. Earlier angular summaries had no consistently positive
  matched effect. Keep these numbers with their own N48 protocol.
  [Frozen radial comparisons](../../artifacts/final_paper_20261212/results/n48/frozen_final/) · [Angular report](../../reports/angular_20261110/report.tex)
- Briefly explain the tests that changed where the decoder gets information.
  The local decoder limits the prefix context. The layer-first decoder
  allocates Li across layers before placing sites. The masked denoiser is
  trained to recover deliberately hidden sites and repeatedly reveals groups
  of four under count constraints at generation. Compare each to its matched
  radial control. Include novelty alone for the denoiser, roughly 55% versus
  49% for radial AR, and its lower novel correct-window yield, roughly
  17% versus 25–27% on the same three seeds. Limit the interpretation to the
  tested denoiser and reveal schedule. [Native and mixed results](../../artifacts/final_paper_20261212/results/n24/three_way/)
- If reporting fit changes, use paired rows for 4,000 versus 6,000 updates,
  larger TRAIN, KL weight, and a learned Gaussian prior. Extended training and
  the larger-TRAIN comparison yielded small changes in this benchmark. The
  higher KL weight gave a modest positive shift across the three references.
  Convergence of the optimizer would need separate evidence.
  [Paired contrasts](../../artifacts/final_paper_20261212/results/n24/three_way/three_way_contrasts.csv)

## Did the latent learn physical control?

Describe what is held fixed and what is deliberately changed. SOAP features
summarize the atom environment of each site and enter the encoder. At
generation the decoder still uses a sampled vector and the causal prefix.
The ordering observable is the power of the first layer-normal Fourier
mode, $A(o)=\left|\sum_i(o_i-1/2)e^{2\pi\mathrm{i}f_{iz}}\right|^2/12^2$,
where $f_{iz}$ is the site's fractional coordinate normal to the layers.
It measures the intensity of this particular periodic occupancy modulation.
The evaluation moves the latent along a direction fitted from TRAIN structures
with differing order and holds the energy request and random site draws
fixed. Discuss these three results:

1. **Latent sensitivity and steering.** Setting the SOAP vector to zero costs
   about 9–10 percentage points in correct-window yield. Sweeping along the
   TRAIN ordering direction shifts measured order by roughly 1.4–1.5 TRAIN
   standard deviations. The radial CVAE barely shifts in these tests.
2. **Calibration of prior sampling.** Fit a separate Gaussian to the
   TRAIN encoder's latent distribution in each energy window and sample
   from it with fixed decoder weights. The mixed-reference SOAP rises
   from 21.43% to 23.74%. That yield is below 26.60% for radial AR. This
   tests which latent values to sample under a requested energy.
3. **Simultaneous energy and order.** The joint metric averages yields over
   18 requests and deduplicates within each. Use the exact matched rows for
   original SOAP, calibrated SOAP, and explicit-order AR. For the mixed
   reference they are 9.38%, 9.41%, and 11.72%, respectively. An order
   response when (z) is moved can be real even when explicit conditioning
   yields more qualifying structures.

[Source for all three tests](../../artifacts/final_paper_20261212/results/n24/three_way/) · [Latent intervention figure](figures/latent_control.pdf)

Optional if space allows. The N48 vacancy-pair experiment supervised one
latent coordinate to track nearest-neighbor vacancy pairs. The anchored
two-dimensional CVAE travels 75.83 ± 4.02% of the TRAIN quartile gap. The
explicit AR conditioning travels 85.47 ± 3.45%. Explain that this is a
different cell, observable, and steering protocol from N24 layer order. The
pairing experiment uses a prescribed physical target. Give credit for the
independent audit, and treat recommendations in that PR as proposals where
they go beyond the archived runs. [Matched vacancy-pair evidence](../../artifacts/final_paper_20261212/results/n48/anchor_common_pool/)

Keep zeroing, steering, useful joint yield, and likelihood as distinct tests.
Individual latent predictions or correlations alone give weaker evidence than
matched changes in generated masks. Use the fixed development roles and give
the sample SD and reference with each quantitative comparison.
