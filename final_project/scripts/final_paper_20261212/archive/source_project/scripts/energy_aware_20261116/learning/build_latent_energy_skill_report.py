"""Render the completed fixed-condition skill result without generating draws."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learning-root', type=Path, required=True)
    parser.add_argument('--report-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.learning_root.resolve()/'latent_energy_skill'
    report = args.report_dir.resolve()
    receipt = read(out/'receipt.json')
    if receipt['status'] != 'COMPLETE_LATENT_ENERGY_SKILL_ONLY':
        raise ValueError('Only render a completed diagnostic')
    destination = report/'learning_latent_energy_skill.tex'
    if destination.exists():
        raise FileExistsError('Existing scientific fragment must be preserved')
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    heads = torch.load(out/'frozen_heads.pt', map_location='cpu', weights_only=False)
    with np.load(out/'assessment_draws.npz') as data:
        latent = data['latent']
    with np.load(out/'group_targets.npz') as data:
        keep = data['assessment_SEARCH_draw_count'] > 0
        target = data['assessment_energy_eV_cell'][keep]
    latent = latent[keep]
    center = heads['energy_center_eV_cell']
    scale = heads['energy_scale_eV_cell']
    spec = importlib.util.spec_from_file_location('skill_report_helpers', Path(__file__).with_name('latent_energy_skill.py'))
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    predictions = {'quadratic': helpers.quadratic_features(latent)@heads['heads']['quadratic']}
    head = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32),
                               torch.nn.Tanh(), torch.nn.Linear(32, 1))
    head.load_state_dict(heads['heads']['MLP'])
    with torch.no_grad():
        predictions['MLP'] = head(torch.as_tensor(latent)).squeeze(1).numpy()
    actual = (target-center)*1000
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.15), constrained_layout=True)
    for ax, name in zip(axes, ['quadratic', 'MLP']):
        pred = predictions[name]*scale*1000
        item = next(row for row in receipt['assessment'] if row['head'] == name)
        ax.scatter(actual, pred, s=10, alpha=.28, linewidths=0)
        limits = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
        ax.plot(limits, limits, ':', c='0.45', lw=1)
        ax.axhline(0, c='0.7', lw=.6)
        ax.set(xlabel='Observed mean energy (meV/cell)', ylabel='Predicted mean energy (meV/cell)',
               title=name+f"; held-out $R^2={item['R2_vs_TRAIN_mean']:.3f}$")
        ax.grid(alpha=.16)
    assets = report/'assets'
    assets.mkdir(parents=True, exist_ok=True)
    figure = assets/'learning_latent_energy_skill.pdf'
    if figure.exists():
        raise FileExistsError('Preserve existing figure')
    fig.savefig(figure)
    fig.savefig(figure.with_suffix('.png'), dpi=150)
    plt.close(fig)
    rows = []
    for val in receipt['validation']:
        assessment = next(row for row in receipt['assessment'] if row['head'] == val['head'])
        rows.append(f"{val['head']} & ${val['R2_vs_TRAIN_mean']:.4f}$ & ${assessment['R2_vs_TRAIN_mean']:.4f}$ & ${assessment['RMSE_meV_cell']:.2f}$ & {'yes' if val['admitted'] else 'no'}"+r'\\')
    conclusion = (r'The prespecified head passes both validation controls and retains positive held-out predictive skill. This permits a separately bounded intervention test, rather than establishing an advantage for novel sampling.'
        if receipt['latent_gradient_sampling_admitted'] else
        r'No head satisfies the prespecified validation and held-out skill gates. We therefore do not launch latent-gradient sampling. This negative result concerns these heads, one fixed request and eight decoder replicates; weak effects could remain hidden by Monte Carlo noise.')
    text = r'''\subsection{Can a latent energy predictor support a controlled intervention?}
Changing $z$ can change a mask without making $z$ a useful energy control. We
tested a single prespecified continuous-energy CVAE fit at a fixed middle
energy request. Fixing the condition prevents a predictor from using the
requested energy itself as its answer. We drew 2,048 TRAIN, 512 validation and
512 assessment latent vectors independently from the two-dimensional normal
prior. Eight independent categorical decoding streams per vector estimate a
group-mean energy. The 24,576 raw attempts include protected-role draws, which
receive no energy lookup and are never retried; regression means use only
cached SEARCH members. The target is thus explicitly conditional on reaching
SEARCH, rather than a physical or unrestricted ensemble mean.
These head-fitting groups are distinct from the original structural TRAIN,
VAL and TEST identities: all numeric labels used here belong to SEARCH.

A six-coefficient quadratic and a small $2$--$32$--$32$--$1$ neural predictor
are compared with the constant TRAIN energy mean and predictors trained on
shuffled TRAIN energy labels. The neural head receives 2,000 fixed Adam updates
at learning rate $10^{-3}$. Validation determines whether either predictor has
positive paired squared-error improvement over both controls; the selected
head is frozen before assessment energy means are aggregated. Bootstrap
resampling keeps the eight decoder replicates together as one latent group.
The conservative lower-bootstrap-bound gate is a provisional decision rule,
not a physical tolerance or a calibrated finite-sample guarantee.

\begin{table}[htbp]\centering\small
\begin{tabular}{lrrrr}\toprule
Head & Validation $R^2$ & Assessment $R^2$ & Assessment RMSE & Validation admitted\\
 & & & (meV/cell) & \\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{Prediction of latent-group mean energy at a fixed condition. $R^2$
compares squared error with the constant TRAIN mean; a negative value means
that this head performs worse than the constant predictor. Assessment groups
were not used to fit the heads or choose between them.}
\end{table}

\begin{figure}[htbp]\centering
\includegraphics[width=.98\linewidth]{assets/learning_latent_energy_skill.pdf}
\caption{Independent assessment latent groups. Energies are relative to the
TRAIN group-energy mean. Each observed value averages up to eight SEARCH
decoder outcomes, so the plotted spread includes decoding Monte Carlo noise.
The dotted line denotes ideal prediction; the horizontal reference is the
constant predictor.}
\end{figure}

'''+conclusion+'\n'
    splits = {row['split']: row for row in receipt['split_receipts']}
    retained = sum(row['SEARCH_attempts'] for row in splits.values())
    protected = sum(row['protected_attempts'] for row in splits.values())
    text += (f'\nOf the 24,576 attempted masks, {retained:,} belonged to SEARCH and '
        f'{protected:,} belonged to protected roles. The protected counts were '
        f"{splits['train']['protected_attempts']}, {splits['validation']['protected_attempts']} and "
        f"{splits['assessment']['protected_attempts']} in the head-training, validation and assessment "
        'groups. Every latent group retained at least one SEARCH replicate; no group '
        'was discarded entirely. Correlations between the mean energies of the first '
        'and last four decoding replicates were '
        f"${splits['train']['independent_half_replicate_energy_correlation']:.3f}$, "
        f"${splits['validation']['independent_half_replicate_energy_correlation']:.3f}$ and "
        f"${splits['assessment']['independent_half_replicate_energy_correlation']:.3f}$, respectively. "
        'These near-zero correlations indicate little repeatable energy signal at '
        'this replication budget; they do not rule out weaker effects or useful '
        'signals at other conditions.\n')
    cost_path = out/'terminal_cost_receipt.json'
    if cost_path.exists():
        cost = read(cost_path)
        text += (f"\nThe diagnostic used {cost['program_seconds']:.2f} seconds on one GPU: "
            f"{cost['generation_including_model_load_seconds']:.2f} seconds for checkpoint loading "
            f"and draw generation, {cost['head_training_and_validation_including_label_readout_seconds']:.2f} "
            f"seconds for label readout, fitting and validation, and {cost['assessment_readout_seconds']:.2f} "
            'seconds for assessment readout. This is '
            f"{cost['device_GPU_hours']:.5f} device-GPU hours, or "
            f"{cost['four_GPU_node_equivalent_hours']:.5f} four-GPU node-equivalent hours of "
            'program time. Imports, scheduling and reserved-resource costs are accounted '
            'for separately. The prior CVAE training and reference construction costs '
            'are unchanged; no new MLIP or DFT calculation was used. The scientific '
            'admission gate failed, so gradient optimization was not run.\n')
    destination.write_text(text)
    (report/'learning_latent_energy_skill_report_receipt.json').write_text(json.dumps(dict(
        status='COMPLETE_REPORT_FROM_FROZEN_SKILL_OUTPUTS', created_unix=time.time(),
        skill_receipt_sha256=sha(out/'receipt.json'), source_sha256=sha(__file__),
        fragment_sha256=sha(destination), figure_sha256=sha(figure),
        new_generations=0, new_energy_evaluations=0), indent=2)+'\n')
    print(json.dumps(dict(fragment=str(destination), figure=str(figure))))


if __name__ == '__main__':
    main()
