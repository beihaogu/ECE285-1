"""Report the frozen paired decoder intervention without refitting anything."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from cathode_cvae.runtime import require_compute_allocation


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--learning-root',type=Path,required=True);p.add_argument('--report-dir',type=Path,required=True);a=p.parse_args()
    require_compute_allocation();raw=a.learning_root/'latent_intervention';out=a.report_dir
    receipt=json.loads((raw/'receipt.json').read_text())
    if receipt['exact_prior_replays']!=15:raise ValueError('Every frozen prior replay must pass')
    data={row['method']:row for row in csv.DictReader((raw/'summary.csv').open())}
    methods=['CVAE_D2_multibin','CVAE_D2_continuous_energy','CVAE_D2_continuous_percentile']
    def v(method,name):return float(data[method][name])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8.5})
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.3),constrained_layout=True)
    for ax,key,factor,title,ylabel in [
        (axes[0],'raw_mask_change_fraction',100,'A. Decoder depends on z','Raw masks changed (%)'),
        (axes[1],'prior_minus_zero_RMS_energy_meV_cell',1,'B. Energy response','RMS difference (meV/cell)'),
        (axes[2],'zero_minus_prior_yield',100,'C. Small yield changes','Zero minus prior yield (pp)')]:
        ax.bar(range(3),[v(m,key+'_mean')*factor for m in methods],
               yerr=[v(m,key+'_SD')*factor for m in methods],color='#DD922F',alpha=.85)
        ax.set(xticks=range(3),xticklabels=['Three bins','Energy','Percentile'],title=title,ylabel=ylabel)
        ax.grid(axis='y',alpha=.2)
    axes[2].axhline(0,color='black',lw=1)
    asset=out/'assets/learning_direct_latent_intervention.pdf'
    fig.savefig(asset);fig.savefig(asset.with_suffix('.png'),dpi=160)
    def pm(method,key,factor=1,precision=2):return '$'+format(v(method,key+'_mean')*factor,f'.{precision}f')+r'\pm'+format(v(method,key+'_SD')*factor,f'.{precision}f')+'$'
    table=[r'\begin{table}[htbp]\centering\small',r'\begin{tabular}{lrrr}\toprule',
        r'Condition & Masks changed (\%) & Prior yield (\%) & Zero-latent yield (\%)\\\midrule']
    for method,label in zip(methods,['Three bins','Energy','Percentile']):
        table.append(label+' & '+pm(method,'raw_mask_change_fraction',100)+' & '+pm(method,'prior_novel_correct_interval_yield',100)+' & '+pm(method,'zero_novel_correct_interval_yield',100)+r'\\')
    table='\n'.join(table+[r'\bottomrule\end{tabular}',r'\caption{Mean $\pm$ sample SD over five fitted models. Every fitted model reuses the same 4,608 primary site-uniform arrays and requests. Yield retains all attempts; protected draws receive zero credit.}',r'\label{tab:learning-direct-intervention}',r'\end{table}'])
    text=r'''\subsection{Does the decoder actually use its latent input?}
\label{sec:learning-latent-intervention}
Small encoder KL does not answer this question by itself. We replayed every
stored prior draw for all 15 CVAE fits, regenerating its original condition,
Gaussian latent and per-site uniform random numbers. All 69,120 raw masks and
canonical orbit codes matched bit-for-bit. We then replaced the latent vector
with zero while keeping the condition and every categorical random draw fixed.
No encoder was updated, and no new MLIP or DFT calculation was required.

@TABLE@

\begin{figure}[htbp]\centering
\includegraphics[width=.99\linewidth]{assets/learning_direct_latent_intervention.pdf}
\caption{A direct intervention after exact prior replay. Replacing $z$ with
zero changes 11--14\% of raw masks, showing sensitivity of the sampling
function to its latent input. Energy RMS uses pairs for which both generated
orbits belong to SEARCH; it includes unchanged pairs and does not query
protected energies. Yield differences retain all attempted draws. Error bars
are fit-level SD, not confidence intervals or independent-sample errors over
the 69,120 replayed per-model attempts.}
\label{fig:learning-direct-intervention}
\end{figure}

The decoder is therefore not simply independent of $z$ on these sampled
inputs. Averaged across all attempts, 0.37--0.47 occupation bits change;
autoregressive feedback can turn a changed early decision into several
different later sites. The resulting paired SEARCH energy differences have
RMS 69--79~meV per cell and mean absolute difference 15.5--17.3~meV per cell,
whereas signed means are approximately $-1.1$ to $+0.3$~meV per cell.
This is measurable stochastic influence without an identified direction of
physical control. Zero-minus-prior yield changes are
$-0.20\pm0.15$, $+0.22\pm0.45$ and $-0.05\pm0.35$ percentage points for
three-bin, energy and percentile conditioning. The small three-bin advantage
of prior sampling does not extend uniformly across conditions, and this
diagnostic does not establish an advantage over the separately trained AR.

\paragraph{Which information is bounded by encoder KL?}
For the explicitly defined validation encoder joint
$q(x,c,z)=\widehat p_{\rm VAL}(x,c)q_\phi(z\mid x,c)$, let
$\bar q_c(z)=\sum_x\widehat p_{\rm VAL}(x\mid c)q_\phi(z\mid x,c)$.
The exact identity
\[
 K=\mathbb E_{\widehat p_{\rm VAL}}D_{\rm KL}(q_\phi\Vert p)
  =I_q(X;Z\mid C)
   +\mathbb E_{\widehat p_{\rm VAL}(c)}D_{\rm KL}(\bar q_c\Vert p)
\]
implies $I_q(X;Z\mid C)\le K$. This bound concerns the chosen validation
\emph{encoder joint}; it does not bound information under prior generation
$p(z)p_\theta(x\mid z,c)$. The finite empirical conditional information is
also limited as a physical diagnostic when few configurations share an exact
continuous condition. Decoder sensitivity must be measured directly, as above.
Neither small encoder KL nor changed sampled masks alone establishes useful,
controllable physical information in a latent coordinate.
'''.replace('@TABLE@',table)
    path=out/'learning_latent_intervention.tex'
    with path.open('x') as f:f.write(text)
    main=out/'learning_results.tex';body=main.read_text()
    if r'\input{learning_latent_intervention}' not in body:
        main.write_text(body+'\n'+r'\input{learning_latent_intervention}'+'\n')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    old=out/'learning_report_receipt.json'
    previous_sha=sha(old)
    backup=out/'learning_report_receipt_before_intervention.json'
    if backup.exists():raise FileExistsError(backup)
    backup.write_bytes(old.read_bytes())
    old.write_text(json.dumps(dict(status='COMPLETE_LEARNING_REPORT_WITH_DIRECT_INTERVENTION',
        previous_report_receipt_sha256=previous_sha,direct_intervention_receipt_sha256=sha(raw/'receipt.json'),
        source_sha256=sha(__file__),outputs={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p!=old}),indent=2)+'\n')
    print(json.dumps(dict(status='COMPLETE_DIRECT_INTERVENTION_REPORT',fragment=str(path))))


if __name__=='__main__':main()
