# Final paper writing packet

[Read the compiled collaboration draft](main.pdf) or edit [the LaTeX source](main.tex).
The draft contains Ricardo's sections, the shared main results table, and two figures.
Varad and Beihao have their own section files and guides, with links to
the evidence for each section.

**Varad's revision starts here.** The [updated guide](VARAD.md#what-to-keep-and-change-from-the-preview)
reviews the three-page preview and Overleaf bundle. It shows what to reuse
from the 48-site analysis and how to lead with the 24-site results in this draft.
The [AI writing handoff](VARAD.md#ai-writing-handoff) has the attachment list,
a paste-ready prompt, and instructions for returning edits to the shared draft.

| Writer | Sections | Start here |
| --- | --- | --- |
| Ricardo | Abstract, introduction and related work, data and featurization, yield, discussion and conclusion | [Abstract](sections/abstract.tex), [introduction](sections/introduction.tex), [data](sections/data.tex), [evaluation](sections/evaluation.tex), [conclusion](sections/conclusion.tex) |
| Varad | Model and baselines, main results, posterior collapse | [Varad's guide](VARAD.md) |
| Beihao | Feature, latent and decoder ablations, joint energy and order | [Beihao's guide](BEIHAO.md) |

## Paper structure

1. Motivate energy-conditioned generation of Li-vacancy arrangements and place the work alongside conditional generation in alloys.
2. Explain the occupancy mask, periodic symmetry, geometric features, and the two data protocols.
3. Describe the generative models, exact-count sampling, and equal-attempt evaluation.
4. Present the 24-site main comparison across all three energy references. Use the 48-site experiment to show what spatial information contributed.
5. Diagnose weak use of the radial CVAE's latent vector. Show when the latent does control a property, and compare that control against explicit conditioning.
6. Discuss generality, assessment limitations, and downstream validation.

Budget eight body pages plus room for a ninth page of ablations. The final-report
announcement gives nine pages excluding references, and an earlier guideline gave
eight. The abstract and most of the introduction should fit on the first page.
Aim for about two pages each for Varad's and Beihao's first drafts. The available
generative evidence supports this paper. An MLIP fine-tuning test with new DFT
labels belongs in a follow-up with a separately held-out physical reference.

## Build and edit

Use a TeX distribution with `pdflatex`, `bibtex`, and the standard packages
loaded by `main.tex`. From the repository root:

```bash
bash final_project/docs/final_submission_20261212/build.sh
```

The tracked table and figures let LaTeX build on its own. To regenerate just the
paper's figures and table from the checked-in summary, install Matplotlib and run:

```bash
python final_project/docs/final_submission_20261212/make_figures.py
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
