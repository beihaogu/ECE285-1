# Final paper writing packet

**Read the [current report PDF](main.pdf).** Its [LaTeX source](main.tex)
combines Ricardo's sections, [Varad's contribution](https://github.com/rsilvabuarque/ECE285-1/pull/2)
with the review corrections, and a working Section 6 for Beihao to review
and revise. The [earlier review PDF](reviews/ricardo_varad_pr2_reviewed.pdf)
records the version before the Section 6 additions.

**Start with the [paper overview and DGM primer](PAPER_OVERVIEW.md).** It maps
the sections to their authors, explains how AR and CVAE work on vacancy
masks, and summarizes the evidence behind the paper's claims.

**Beihao's section starts where Varad's ends.** Use the [updated guide](BEIHAO.md)
for the SOAP steering experiment, calibration, joint energy-and-order scoring,
and supporting ablations.

| Writer | Sections | Start here |
| --- | --- | --- |
| Ricardo | Abstract, introduction and related work, data and featurization, yield, discussion and conclusion | [Abstract](sections/abstract.tex), [introduction](sections/introduction.tex), [data](sections/data.tex), [evaluation](sections/evaluation.tex), [conclusion](sections/conclusion.tex) |
| Varad | Model and baselines, main results, posterior collapse | [Varad's guide](VARAD.md) · [AI handoff](VARAD.md#ai-writing-handoff) |
| Beihao | Feature, latent and decoder ablations, joint energy and order | [Beihao's guide](BEIHAO.md) · [AI handoff](BEIHAO.md#ai-writing-handoff) |

## Paper structure

1. Motivate energy-conditioned generation of Li-vacancy arrangements and place the work alongside conditional generation in alloys.
2. Explain the occupancy mask, periodic symmetry, geometric features, and the two data protocols.
3. Describe the generative models, exact-count sampling, and equal-attempt evaluation.
4. Present the 24-site main comparison across all three energy references. Use the 48-site experiment to show what spatial information contributed.
5. Diagnose weak use of the radial CVAE's latent vector during reconstruction and generation.
6. Test mask-specific information and layer-order steering with a richer encoder. Compare energy-only yield and joint energy-and-order yield against their respective controls.
7. Discuss generality, assessment limitations, and downstream validation.

Budget eight body pages plus room for a ninth page of ablations. The final-report
announcement gives nine pages excluding references, and an earlier guideline gave
eight. The abstract and most of the introduction should fit on the first page.
Beihao has about two body pages for the ablations, figure and joint table. The available
generative evidence supports this paper. An MLIP fine-tuning test with new DFT
labels belongs in a follow-up with a separately held-out physical reference.

## AI-assisted writing

Read or attach the [paper overview and DGM primer](PAPER_OVERVIEW.md) for
the full story before drafting your assigned section. The main result is that
both spatial generators improve energy-window yield over simple samplers.
The radial models have similar yields, and the SOAP experiment shows how a
latent can provide physical steering. The overview explains the evidence
and why the two findings belong in different parts of the paper.

For Section 6, give the writing assistant the [current report](main.pdf) and
[current Section 6 source](sections/ablations_beihao.tex) alongside Beihao's
own prose. His guide identifies the exact result tables, what each test
measures, and which definitions are already in Section 3.2.
[Varad's handoff](VARAD.md#ai-writing-handoff) · [Beihao's handoff](BEIHAO.md#ai-writing-handoff)

1. Give ChatGPT or Claude your guide, the current LaTeX fragments, and the
   linked result tables. Include earlier prose as drafting context. Use the
   shared manuscript for definitions and the checked-in evidence for numbers.
   The compact summaries are enough for the writing task. Keep protected
   TEST material and unpublished raw files in the project workspace.
2. Ask for LaTeX that fits the existing manuscript and a separate claim-to-source
   list. Keep the section labels, shared tables, figure paths, and bibliography
   keys so collaborators can reference them across sections. Flag gaps where
   the supplied files cannot support a claim.
3. Verify each result against its source before retaining it. Check the cell
   size, scoring reference, request protocol, yield denominator, and paired
   fit count. Confirm that error bars described as sample SDs come from the
   paired fits. Build the paper and submit the reviewed fragments from your
   writing branch. [Build and branch instructions](#build-and-edit)

## Build and edit

Use a TeX distribution with `pdflatex`, `bibtex`, and the standard packages
loaded by `main.tex`. From the repository root:

```bash
bash final_project/docs/final_submission_20261212/build.sh
```

The tracked tables and figures let LaTeX build on its own. To regenerate the
paper's figures and tables from the checked-in evidence, install Matplotlib and run:

```bash
python final_project/docs/final_submission_20261212/make_figures.py
python final_project/docs/final_submission_20261212/make_varad_figure.py
```

Branch from the shared writing branch. Use your own branch name and submit a
pull request into the shared writing branch. Commit your assigned `.tex` sources
and any added figures with evidence. Ricardo can rebuild the PDF after integrating
the prose.

```bash
git fetch origin project/final-paper-20261208
git switch -c paper/your-name origin/project/final-paper-20261208
```

## Results and code

- [Experiment index and provenance](../../artifacts/final_paper_20261212/README.md)
- [Three-endpoint readout and paired metrics](../../artifacts/final_paper_20261212/results/n24/three_way/)
- [Portable replay, archived training source, and reproduction recipes](../../scripts/final_paper_20261212/README.md)
- [Earlier midterm paper](../midterm_submission_20261109/main.tex)
- [Beihao's independent CVAE audit](https://github.com/rsilvabuarque/ECE285-1/pull/1)
- [Varad's independent final-audit branch](https://github.com/rsilvabuarque/ECE285-1/tree/varad/final-audit)

The main paper uses paired-fit summaries. Keep the split, energy reference,
requested conditions, and denominator with any number copied from an older
report. The staged reference caches cover development roles.
