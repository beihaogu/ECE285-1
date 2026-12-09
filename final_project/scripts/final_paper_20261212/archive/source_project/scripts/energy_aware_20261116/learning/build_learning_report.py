"""Build readable report fragments and derivative figures from frozen CSVs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from cathode_cvae.runtime import require_compute_allocation


LABELS={'AR_multibin':'AR, three bins','AR_continuous_energy':'AR, energy',
 'AR_continuous_percentile':'AR, percentile','CVAE_D2_multibin':'CVAE, three bins',
 'CVAE_D2_continuous_energy':'CVAE, energy','CVAE_D2_continuous_percentile':'CVAE, percentile',
 'uniform_fixed_count':'Uniform masks','training_interval_one_swap':'Interval-aware mutation'}


def rows(p):return list(csv.DictReader(Path(p).open()))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def value(row,key):return float(row[key])
def pm(row,key,factor=1,precision=2):
    return f"${factor*value(row,key+'_mean'):.{precision}f}\\pm{factor*value(row,key+'_SD'):.{precision}f}$"


def table(data,caption,label):
    text=[r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{lrrr}\toprule',
          r'Method & Novel interval yield (\%) & Mean miss (meV/cell) & Orbit coverage (\%)\\\midrule']
    for row in data:
        text.append(LABELS[row['method']]+' & '+pm(row,'novel_correct_interval_yield',100)+' & '+
                    pm(row,'SEARCH_mean_interval_miss_meV_cell',precision=1)+' & '+pm(row,'eligible_orbit_coverage',100)+r'\\')
    return '\n'.join(text+[r'\bottomrule\end{tabular}',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\end{table}'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--learning-root',type=Path,required=True);p.add_argument('--report-dir',type=Path,required=True);a=p.parse_args()
    require_compute_allocation();r=a.learning_root.resolve();out=a.report_dir.resolve()
    receipt=json.loads((r/'analysis/receipt.json').read_text())
    if receipt['status']!='COMPLETE_FRESH_DEVELOPMENT_COMPARISON':raise ValueError('Frozen completed analysis required')
    out.mkdir(parents=True,exist_ok=True);assets=out/'assets';assets.mkdir(exist_ok=True)
    for name in ['learning_results.tex','learning_primary_three_fit_results.tex']:
        if (out/name).exists():raise FileExistsError(out/name)
    summary=rows(r/'analysis/method_summary.csv');original=rows(r/'analysis/original_three_fit_summary.csv')
    perfit=rows(r/'analysis/per_fit_metrics.csv');perrequest=rows(r/'analysis/per_request_metrics.csv');latent=rows(r/'analysis/latent_diagnostics.csv')
    methods=[x['method'] for x in summary]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9})
    short=['AR\nbins','AR\nenergy','AR\npercentile','CVAE\nbins','CVAE\nenergy','CVAE\npercentile','Uniform','Mutation']
    colors=['#4779AB']*3+['#DD922F']*3+['#777777']*2
    fig,ax=plt.subplots(figsize=(7.2,3.6),constrained_layout=True)
    ax.bar(range(8),[value(x,'novel_correct_interval_yield_mean')*100 for x in summary],
        yerr=[value(x,'novel_correct_interval_yield_SD')*100 for x in summary],color=colors,alpha=.85)
    for i,method in enumerate(methods):
        y=[value(x,'novel_correct_interval_yield')*100 for x in perfit if x['method']==method]
        ax.scatter(i+np.linspace(-.15,.15,5),y,c='black',s=13,zorder=3)
    ax.set(xticks=range(8),xticklabels=short,ylabel='Novel correct-interval orbits / attempts (%)',title='Continuous conditions improve energy-targeted novel sampling')
    ax.grid(axis='y',alpha=.2);fig.savefig(assets/'learning_interval_yield.pdf');fig.savefig(assets/'learning_interval_yield.png',dpi=160)
    fig,ax=plt.subplots(figsize=(7.2,4.6),constrained_layout=True)
    for i,method in enumerate(methods[:6]):
        x=sorted({value(z,'q_mid') for z in perrequest if z['method']==method})
        y=[np.mean([value(z,'SEARCH_mean_observed_percentile') for z in perrequest if z['method']==method and value(z,'q_mid')==q]) for q in x]
        ax.plot(x,y,marker='o' if i<3 else '^',linestyle='-' if i<3 else '--',color=['#4C78A8','#E28E2C','#4E9B58'][i%3],label=LABELS[method])
    ax.plot([0,1],[0,1],'k:',label='Requested = generated mean')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Requested TRAIN-survey energy percentile',ylabel='Mean generated percentile (SEARCH draws)',title='Continuous requests resolve variation within coarse energy classes')
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.savefig(assets/'learning_control_response.pdf');fig.savefig(assets/'learning_control_response.png',dpi=160)
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.5),constrained_layout=True)
    latent_methods=methods[3:6]
    kl=[];kl_sd=[];variance=[];variance_sd=[]
    for method in latent_methods:
        ls=[z for z in latent if z['method']==method]
        vals=[value(z,'total_KL_nats') for z in ls];kl.append(np.mean(vals));kl_sd.append(np.std(vals,ddof=1))
        vals=[.5*(value(z,'mean_variance_z0')+value(z,'mean_variance_z1')) for z in ls];variance.append(np.mean(vals));variance_sd.append(np.std(vals,ddof=1))
    axes[0].bar(range(3),kl,yerr=kl_sd,color='#DD922F',alpha=.85)
    axes[1].bar(range(3),variance,yerr=variance_sd,color='#DD922F',alpha=.85)
    axes[1].axhline(.001,color='black',ls='--',lw=1,label='Descriptive cutoff')
    axes[0].set(ylabel='Terminal VAL KL (nats)',title='A. Encoder distribution near prior')
    axes[1].set(ylabel='Mean variance of posterior means',title='B. Little variation across masks',yscale='log')
    for ax in axes:ax.set(xticks=range(3),xticklabels=['Three bins','Energy','Percentile']);ax.grid(axis='y',alpha=.2)
    axes[1].legend(fontsize=7);fig.savefig(assets/'learning_latent_diagnostics.pdf');fig.savefig(assets/'learning_latent_diagnostics.png',dpi=160)
    for source,name in [('energy_resolution_sweep.pdf','learning_energy_resolution.pdf'),('learning_diagnostics.pdf','learning_training_traces.pdf')]:
        shutil.copy2(r/'analysis'/source,assets/name)
    main_table=table(summary,
        'Means $\\pm$ sample SD over five paired fits. Every method attempts 4,608 proposals; yield credits each novel, correct-interval orbit once. Mean energy miss uses SEARCH-member draws only, with excluded protected draws reported separately. Coverage counts any untrained SEARCH orbit reached, irrespective of the requested energy. Uniform and mutation variation comes from sampling streams rather than neural fitting.',
        'tab:learning-five-fits')
    text=r'''\section{Energy conditioning and the role of a latent variable}
\paragraph{What the generator represents.}
We tested whether specifying a numeric energy target improves sampling beyond
three broad energy classes, and whether a two-dimensional latent variable adds
value beyond an autoregressive model. A structure is a 24-entry binary vector:
one indicates a lithium atom on that parent site and zero a vacancy. Exactly
12 entries remain occupied. This study therefore concerns vacancy arrangements
at half lithiation in an O3-derived periodic parent, rather than generation of
atomic coordinates or prediction of a stable crystal phase.

Each label is the frozen UMA-S-1.2.1/\texttt{omat} energy at that configuration's
fixed-cell MACE-MH-1/\texttt{omat\_pbe} relaxed endpoint. Generated masks index
this declared relaxation-and-evaluation table; they are not themselves relaxed
geometries. Canonicalization identifies masks related by the parent symmetry.
The neural decoder retains a fixed site order and is not a fully equivariant
generator. Cached canonical energies define a reproducible finite task, rather
than certifying physical symmetry or equilibrium populations of the raw MLIP.

\paragraph{Features, models and training.}
The decoder builds a mask one site at a time. It receives composition, the
requested energy condition, the number of lithium atoms still required, and
the occupied/vacant/unassigned fractions among previously exposed neighboring
sites in three distance shells (2.811, 4.869 and 4.912~\AA). This supplies local
environment information without revealing future occupancies. A count
constraint forces the final vector to contain exactly 12 lithium atoms.
AR models use this conditional chain directly. The CVAE adds a graph encoder
over the fixed chemically labelled parent and a sampled two-dimensional
Gaussian latent $z$. The encoder sees the complete training mask; its means
and variances parameterize $q_\phi(z\mid x,c)$. The decoder uses $z$ and $c$ to
reconstruct the mask. Generation draws $z\sim\mathcal N(0,I)$, with no input
mask. No additional physical-coordinate anchor or auxiliary predictor is used.
Its objective is
\[
 \mathcal L=-\mathbb E_{q_\phi}\log p_\theta(x\mid z,c)
       +\beta D_{\mathrm{KL}}[q_\phi(z\mid x,c)\Vert\mathcal N(0,I)].
\]
AR omits the encoder and KL term. All decoders have width 64. Adam uses a
$10^{-3}$ learning rate, batches of 512 and exactly 4,000 updates. With
zero-based update index $u$, the CVAE weight is
$\beta(u)=0.1\min\{1,[\lfloor u/79\rfloor+1]/20\}$.
The terminal checkpoint is assessed; validation does not choose the stopping
point. Stored best-validation checkpoints are not substituted into this comparison.

All methods share 2,048 geometry-selected, uniformly sampled SEARCH orbits and
the original 128 validation orbits. No protected TEST energy is opened. We use
equal row weights and no class balancing. Energies $e=E/N_{\rm atom}$ are in
eV/atom. The categorical condition is low/middle/high according to TRAIN
20th/80th-percentile edges. Continuous energy uses $(e-\mu_{\rm tr})/s_{\rm tr}$;
continuous percentile uses $2F_{\rm tr}(e)-1$, where the TRAIN mean, standard
deviation and interpolated empirical mid-CDF are fitted separately at each
composition. Equal energies share one percentile. This CDF describes uniformly
weighted observed symmetry orbits, not raw-mask multiplicities, a full density
of states, or a thermal distribution.

\paragraph{Common requests and honest acceptance counts.}
Nine equal TRAIN-percentile intervals define the evaluation requests. Their
extreme endpoints extend to infinity so discoveries beyond the observed TRAIN
range remain assigned to the corresponding tail. Continuous models receive
each interval's midpoint energy; the categorical model receives only the
coarse class containing it. The intended change is therefore the precision of
conditional information. Each method makes 512 attempts per request, or 4,608
per fit. Neural methods share proposal site-uniform draws within each paired
seed. Fixed-count uniform masks and one lithium/vacancy swap of a TRAIN mask
from the requested interval are independent inexpensive controls. No duplicate,
TRAIN or protected-role draw is retried. Novelty means absence from this shared
TRAIN set, not absence from every historical project archive.

Yield is the number of distinct novel SEARCH orbits in their requested interval
divided by all attempts. There are 7,808 eligible SEARCH orbits outside TRAIN.
We also measure the nonnegative energy distance outside the requested interval
(zero inside), and total coverage irrespective of requested energy. Energy
distances use SEARCH-member draws only because protected energies are not
queried. Three paired fit seeds were specified initially. Two further seeds
were fixed from measured runtime before examining proposal outcomes, with all
data and methods unchanged. Tables report sample SD across fits, not a
confidence interval. The original three-fit estimates are retained separately.
SEARCH energies were already opened in earlier work, so this is a fresh
development comparison rather than a new blind assessment.

@TABLE@

\begin{figure}[htbp]\centering
\includegraphics[width=.98\linewidth]{assets/learning_interval_yield.pdf}
\caption{The same nine fine energy requests are used for every method.
Continuous encodings improve targeted novelty compared with coarse classes,
uniform masks and the specified interval-aware one-swap control. Dots are
individual paired fits; bars show their mean and SD. These percentages are
not comparable to earlier experiments scored only on three broad classes.}
\label{fig:learning-interval-yield}
\end{figure}

\paragraph{What improves.}
Continuous percentile conditioning increases accepted novel yield relative to
three bins by $9.55\pm0.50$ percentage points for AR and $10.47\pm0.91$ points
for CVAE, using paired differences. Numeric energy conditioning gives
$8.39\pm0.54$ and $8.17\pm1.22$ points, respectively. Mean interval miss falls
from approximately 112--113 to 41--43~meV per cell. The conditioning signal
therefore resolves energy variation within broad classes, rather than merely
increasing the number of distinct structures. Coarse-class yield remains
approximately 42--43\% for all learned encodings.

\begin{figure}[htbp]\centering
\includegraphics[width=.9\linewidth]{assets/learning_control_response.pdf}
\caption{Mean generated energy percentile versus the requested TRAIN-survey
percentile. Three-bin models produce plateaus because several requests share
one condition. Continuous inputs resolve much of that variation, although
means alone do not characterize output spread; interval miss and accepted
novel yield quantify that spread separately.}
\label{fig:learning-control-response}
\end{figure}

\paragraph{What does not improve.}
The percentile CVAE exceeds percentile AR by only $0.73\pm1.35$ percentage
points in paired fits. The energy-conditioned CVAE is $0.41\pm1.01$ points
below its AR counterpart. These observations do not establish an architecture
winner. Learned models cover approximately 29\% of untrained SEARCH orbits,
versus approximately 35\% for uniform masks and mutation. More precise
targeting is accompanied by less total discovery at this proposal budget.
The mutation baseline uses a single swap; this experiment does not establish
superiority over every mutation/search policy. Minimum-energy discovery and
thermal sampling remain different objectives from the nine-interval metric.

\paragraph{What the latent summaries establish.}
Across all 15 CVAE fits, terminal VAL KL is 0.0024--0.0105~nats and posterior
means vary little across configurations. Both coordinates fall below the
descriptive variance cutoff $10^{-3}$ in every fit; their posterior variances
are approximately 0.85--0.95. These are encoder distributions near the prior,
consistent with a weak latent bottleneck. They do not by themselves prove that
the prior decoder ignores $z$, or that latent coordinates encode physical
information. A direct decoder intervention holding the condition and
categorical random draws fixed is the discriminating test.

\begin{figure}[htbp]\centering
\includegraphics[width=.95\linewidth]{assets/learning_latent_diagnostics.pdf}
\caption{Terminal encoder diagnostics across five fits. Left: KL to the
standard-normal prior. Right: posterior-mean variance averaged across two
coordinates, with the illustrative $10^{-3}$ reference cutoff. That cutoff
is a descriptive sensitivity convention, not a physical criterion or proof
of decoder inactivity.}
\label{fig:learning-latent-diagnostics}
\end{figure}

\paragraph{Cost and interpretation.}
The three-fit controllers used 3,014.1~s and the two-seed confirmation
1,602.7~s on one GPU, approximately 1.282 device-GPU hours combined. These
program times exclude scheduler/program-import overhead; allocation receipts
account for reserved resources separately. Current recorded fit means range
from 103--123~s for AR to 128--132~s for CVAE, including setup and validation.
The 2,048-row dataset has four minibatches per epoch, hence 1,000 validation
passes in 4,000 updates. Earlier N48 timings used about 79 minibatches per epoch
and roughly 51 validation passes, so their shorter runtimes are not portable
estimates for this experiment. The continuous AR has 15,809 parameters versus
37,369 for its CVAE counterpart. Cached reference energies make the 184,320
proposal evaluations inexpensive; the earlier catalogue construction cost is
not erased. This is evidence about conditional proposal quality, rather than
an end-to-end DFT or relaxation speedup.

Energy-window sensitivities at 10, 25, 50, 100 and 200~meV per cell are retained
without selecting a favorable tolerance. These are illustrative resolutions,
not calibrated MLIP error bars. The next physical criterion is improvement of
held-out DFT energies, forces and stress at a fixed accepted-label budget.
'''.replace('@TABLE@',main_table)
    (out/'learning_results.tex').write_text(text)
    primary=r'''\section{Original three-fit comparison}
The initial three paired fits used exactly the same data, condition encodings,
requests and acceptance rules as the five-fit comparison. Two additional seeds
were admitted from measured execution costs before examining proposal outcomes.
The table preserves the originally specified three-fit estimates; it is not a
different energy partition or an independently sampled training dataset.
'''+table(original,'Original three fits only: mean $\\pm$ sample SD. All-attempt novelty yield and SEARCH-conditional energy miss retain their original denominators.','tab:learning-original-three')
    (out/'learning_primary_three_fit_results.tex').write_text(primary)
    manifest=dict(status='COMPLETE_LEARNING_REPORT_FRAGMENT',analysis_receipt_sha256=sha(r/'analysis/receipt.json'),
        source_sha256=sha(__file__),inputs={p.name:sha(p) for p in (r/'analysis').iterdir() if p.suffix=='.csv'},
        outputs={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()},
        scope='Human-readable report and derivative figures; no refitting, new label queries or method selection')
    (out/'learning_report_receipt.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status=manifest['status'],report=str(out/'learning_results.tex'))))


if __name__=='__main__':main()
