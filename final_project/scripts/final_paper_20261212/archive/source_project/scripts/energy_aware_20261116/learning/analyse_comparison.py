"""Fresh development readout after all six-arm proposals have been frozen.

The evaluator contains SEARCH energies only. Protected draws receive no yield
credit and remain in attempted denominators; no protected energy is queried.
Continuous energy errors are conditional on SEARCH membership, with the
excluded count reported separately. Orbits are equally weighted unless named.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from cathode_cvae.conditions import fit_schema, classify
from cathode_cvae.continuous_energy import percentiles
from cathode_cvae.runtime import require_compute_allocation


def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    require_compute_allocation();started=time.time();r=a.root.resolve()
    complete=read(r/'generation_complete.json')
    if complete['status']!='COMPLETE_FROZEN_BEFORE_EVALUATION':raise ValueError('All proposals must finish before numerical readout')
    out=r/'analysis';out.mkdir(exist_ok=False)
    protocol=read(r/'protocol.json');requests=read(r/'requests.json');reference=read(r/'continuous_reference.json')
    seeds=protocol['fit_seeds'][:]
    extension=None
    if (r/'extension_protocol.json').exists():
        extension=read(r/'extension_protocol.json')
        if not (r/'extension_generation_complete.json').exists():raise ValueError('Predeclared confirmation proposals must finish before outcome analysis')
        if extension['primary_protocol_sha256']!=digest(r/'protocol.json'):raise ValueError('Primary protocol changed')
        seeds+=extension['additional_fit_seeds']
    with np.load(r/'learning.npz') as z:
        train=z['split'].astype(str)=='train';train_ids=set(z['structure_ids'][train].astype(str))
        train_x=z['occupancy'][train];te=z['energy_eV_atom'][train]
    powers=2**np.arange(23,-1,-1,dtype=np.int64)
    train_codes=set(((1-train_x).astype(np.int64)@powers).tolist())
    schema=fit_schema(np.full(len(te),12),te,np.full(len(te),'train'),n_sites=24)
    source=Path(protocol['SEARCH_reference'])
    with np.load(source) as z:
        ids=z['structure_ids'].astype(str);codes=z['canonical_vacancy_codes'].astype(np.int64)
        energy=z['energy_eV'].astype(float)/84;mult=z['multiplicity']
        assert np.all(z['role'].astype(str)=='search')
    assert len(ids)==9856 and train_ids<=set(ids)
    lookup={int(c):i for i,c in enumerate(codes)}
    eligible=~np.isin(codes,list(train_codes)); eligible_min=energy[eligible].min()
    methods=[kind+'_'+mode for kind in ['AR','CVAE_D2'] for mode in protocol['modes']]
    methods+=['uniform_fixed_count','training_interval_one_swap']
    present={x.name for x in (r/'proposals').iterdir() if x.is_dir()}
    if present!=set(methods):raise ValueError(f'Expected six learned methods and two controls, got {present}')
    intervals=[];overall=[];bindings=[];latent=[];windows=[]
    resolution_spec=read(r/'analysis_specification.json')
    tolerances=resolution_spec['sensitivity_tolerances_meV_cell']
    for method in methods:
        for seed in seeds:
            path=r/'proposals'/method/f'{seed}.npz';receipt=read(path.with_suffix('.json'))
            if receipt['proposal_sha256']!=digest(path):raise ValueError('A frozen proposal file changed')
            bindings.append(dict(path=str(path),sha256=digest(path)))
            with np.load(path) as z:
                pc=z['canonical_vacancy_codes'].astype(np.int64);request=z['request_index'];raw=z['occupancy']
            if len(pc)!=4608 or not np.all(raw.sum(1)==12) or not np.isin(raw,[0,1]).all():raise ValueError('Raw proposal budget/count changed')
            index=np.array([lookup.get(int(c),-1) for c in pc])
            valid=index>=0;novel=valid&~np.isin(pc,list(train_codes))
            ee=np.full(len(pc),np.nan);ee[valid]=energy[index[valid]]
            observed=np.full(len(pc),'',dtype='<U6');observed[valid]=classify(schema,12,ee[valid])
            all_correct=np.zeros(len(pc),bool);all_coarse=np.zeros(len(pc),bool)
            misses=[];percentile_errors=[]
            window_credit={d:set() for d in tolerances}
            for req in requests:
                block=request==req['index'];score=block&valid;new=block&novel
                low=-np.inf if req['lower_eV_atom'] is None else req['lower_eV_atom']
                high=np.inf if req['upper_eV_atom'] is None else req['upper_eV_atom']
                correct=score&(ee>low)&(ee<=high)
                coarse=score&(observed==req['coarse_bin'])
                all_correct|=correct;all_coarse|=coarse
                for tolerance in tolerances:
                    hit=novel&score&(np.abs(ee-req['target_eV_atom'])*84000<=tolerance)
                    window_credit[tolerance].update(pc[hit].tolist())
                miss=np.maximum(0,np.maximum(low-ee[score],ee[score]-high))*84000
                pp=percentiles(reference,12,ee[score])
                misses.extend(miss.tolist());percentile_errors.extend(np.abs(pp-req['q_mid']).tolist())
                pool=eligible&(energy>low)&(energy<=high)
                unique_correct=len(set(pc[correct&novel]))
                intervals.append(dict(method=method,fit_seed=seed,request_index=req['index'],q_mid=req['q_mid'],
                    attempts=int(block.sum()),SEARCH_draws=int(score.sum()),protected_draws=int((block&~valid).sum()),
                    TRAIN_draws=int((score&~novel).sum()),novel_SEARCH_draws=int(new.sum()),
                    unique_novel_orbits=len(set(pc[new])),unique_correct_interval_orbits=unique_correct,
                    novel_correct_interval_yield=unique_correct/int(block.sum()),
                    unique_correct_coarse_orbits=len(set(pc[coarse&novel])),
                    eligible_interval_orbits=int(pool.sum()),interval_recall=unique_correct/int(pool.sum()) if pool.any() else None,
                    SEARCH_mean_interval_miss_meV_cell=float(miss.mean()) if len(miss) else None,
                    SEARCH_mean_target_percentile_error=float(np.abs(pp-req['q_mid']).mean()) if len(pp) else None,
                    SEARCH_mean_observed_percentile=float(pp.mean()) if len(pp) else None,
                    SEARCH_mean_energy_eV_atom=float(ee[score].mean()) if score.any() else None))
            unique=set(pc[novel]); unique_correct=set(pc[novel&all_correct]);unique_coarse=set(pc[novel&all_coarse])
            # Across disjoint requested intervals a correct orbit counts once.
            # Coarse classes repeat across requests; the pooled readout also
            # counts each orbit once, while the per-request rows retain detail.
            indices=np.array([lookup[c] for c in unique],dtype=int)
            row=dict(method=method,fit_seed=seed,attempts=len(pc),SEARCH_draws=int(valid.sum()),
                protected_draws=int((~valid).sum()),TRAIN_draws=int((valid&~novel).sum()),
                unique_novel_orbits=len(unique),unique_correct_interval_orbits=len(unique_correct),
                novel_correct_interval_yield=len(unique_correct)/len(pc),
                novel_correct_coarse_yield=len(unique_coarse)/len(pc),
                novel_unique_yield=len(unique)/len(pc),eligible_orbit_coverage=len(unique)/int(eligible.sum()),
                SEARCH_mean_interval_miss_meV_cell=float(np.mean(misses)),
                SEARCH_mean_target_percentile_error=float(np.mean(percentile_errors)),
                novel_minimum_regret_meV_cell=float((energy[indices].min()-eligible_min)*84000) if len(indices) else None,
                interval_support=sum(x['unique_correct_interval_orbits']>0 for x in intervals if x['method']==method and x['fit_seed']==seed))
            if method.startswith(('AR_','CVAE_')):
                cfg=read(r/'fits'/method/str(seed)/'configuration.json');summary=read(r/'fits'/method/str(seed)/'summary.json')
                row.update(parameters=cfg['parameter_count'],training_seconds=summary['training_seconds'])
                if method.startswith('CVAE_'):
                    diagnostic=read(r/'fits'/method/str(seed)/'last_update.pt.latent.json')['pooled']
                    latent.append(dict(method=method,fit_seed=seed,total_KL_nats=diagnostic['total_KL_nats'],
                        mean_variance_z0=diagnostic['posterior_mean_variance_by_dimension'][0],
                        mean_variance_z1=diagnostic['posterior_mean_variance_by_dimension'][1],
                        posterior_variance_z0=diagnostic['posterior_variance_mean_by_dimension'][0],
                        posterior_variance_z1=diagnostic['posterior_variance_mean_by_dimension'][1],
                        active_dimensions_at_0p001=diagnostic['active_components_by_cutoff']['0.001']))
            else:row.update(parameters=0,training_seconds=0.)
            overall.append(row)
            for tolerance in tolerances:
                windows.append(dict(method=method,fit_seed=seed,tolerance_meV_cell=tolerance,
                    unique_novel_accepted_orbits=len(window_credit[tolerance]),attempts=len(pc),
                    novel_energy_window_yield=len(window_credit[tolerance])/len(pc)))
    write_csv(out/'per_request_metrics.csv',intervals);write_csv(out/'per_fit_metrics.csv',overall)
    write_csv(out/'latent_diagnostics.csv',latent)
    write_csv(out/'energy_resolution_sweep.csv',windows)
    metric_names=['novel_correct_interval_yield','novel_correct_coarse_yield','novel_unique_yield','eligible_orbit_coverage',
                  'SEARCH_mean_interval_miss_meV_cell','SEARCH_mean_target_percentile_error','novel_minimum_regret_meV_cell']
    aggregates=[]
    for method in methods:
        rows=[x for x in overall if x['method']==method]
        result=dict(method=method,fits=len(rows))
        for name in metric_names+['training_seconds','parameters']:
            values=np.array([x[name] for x in rows],float)
            result[name+'_mean']=float(values.mean());result[name+'_SD']=float(values.std(ddof=1))
        aggregates.append(result)
    write_csv(out/'method_summary.csv',aggregates)
    if extension is not None:
        original=[]
        for method in methods:
            rows=[x for x in overall if x['method']==method and x['fit_seed'] in protocol['fit_seeds']]
            result=dict(method=method,fits=len(rows))
            for name in metric_names:
                values=np.array([x[name] for x in rows],float)
                result[name+'_mean']=float(values.mean());result[name+'_SD']=float(values.std(ddof=1))
            original.append(result)
        write_csv(out/'original_three_fit_summary.csv',original)
    paired=[]
    contrasts=[('CVAE_D2_'+m,'AR_'+m) for m in protocol['modes']]
    contrasts +=[(kind+'_'+m,kind+'_multibin') for kind in ['AR','CVAE_D2'] for m in ['continuous_energy','continuous_percentile']]
    for left,right in contrasts:
        for name in metric_names:
            delta=[]
            for seed in seeds:
                x=next(x for x in overall if x['method']==left and x['fit_seed']==seed)
                y=next(x for x in overall if x['method']==right and x['fit_seed']==seed)
                delta.append(x[name]-y[name])
            paired.append(dict(left=left,right=right,metric=name,paired_mean=float(np.mean(delta)),paired_SD=float(np.std(delta,ddof=1))))
    write_csv(out/'paired_contrasts.csv',paired)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8.5})
    fig,axes=plt.subplots(2,2,figsize=(7.2,7.2),constrained_layout=True)
    labels=[('AR' if m.startswith('AR_') else 'CVAE')+'\n'+('3-bin' if m.endswith('multibin') else 'E' if m.endswith('continuous_energy') else 'q')
            if m.startswith(('AR_','CVAE_')) else 'Uniform' if m=='uniform_fixed_count' else 'Mutation' for m in methods]
    for ax,metric,factor,title,ylabel in [
        (axes[0,0],'novel_correct_interval_yield',100,'A. Novel correct-interval yield','Unique accepted / attempts (%)'),
        (axes[0,1],'SEARCH_mean_interval_miss_meV_cell',1,'B. Energy outside requested interval','Mean miss (meV per cell)'),
        (axes[1,0],'eligible_orbit_coverage',100,'C. Coverage of untrained orbits','Eligible SEARCH orbits covered (%)'),
        (axes[1,1],'training_seconds',1,'D. Recorded fitting time','Fit runtime (s; includes setup)')]:
        means=[next(x for x in aggregates if x['method']==m)[metric+'_mean']*factor for m in methods]
        sds=[next(x for x in aggregates if x['method']==m)[metric+'_SD']*factor for m in methods]
        ax.bar(np.arange(len(methods)),means,yerr=sds,color=['#4C78A8' if m.startswith('AR') else '#E28E2C' if m.startswith('CVAE') else '#777777' for m in methods],alpha=.8)
        for i,method in enumerate(methods):
            vals=[x[metric]*factor for x in overall if x['method']==method]
            ax.scatter(i+np.linspace(-.15,.15,len(vals)),vals,c='black',s=12,zorder=3)
        ax.set(xticks=np.arange(len(methods)),xticklabels=labels,title=title,ylabel=ylabel);ax.tick_params(axis='x',labelsize=7);ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'Energy conditioning: paired means and fit-seed SD (n={len(seeds)})\n2048 TRAIN orbits; 4000 updates; 4608 attempts per fit',fontsize=10)
    fig.savefig(out/'continuous_energy_comparison.pdf');fig.savefig(out/'continuous_energy_comparison.png',dpi=150)
    fig,ax=plt.subplots(figsize=(7.2,3.6),constrained_layout=True)
    metric='novel_correct_interval_yield'
    ax.bar(np.arange(len(methods)),[next(x for x in aggregates if x['method']==m)[metric+'_mean']*100 for m in methods],
        yerr=[next(x for x in aggregates if x['method']==m)[metric+'_SD']*100 for m in methods],
        color=['#4C78A8' if m.startswith('AR') else '#E28E2C' if m.startswith('CVAE') else '#777777' for m in methods],alpha=.8)
    for i,method in enumerate(methods):ax.scatter(i+np.linspace(-.15,.15,len(seeds)),[x[metric]*100 for x in overall if x['method']==method],c='black',s=12,zorder=3)
    ax.set(xticks=np.arange(len(methods)),xticklabels=labels,ylabel='Novel correct-interval orbits / all attempts (%)',title=f'Energy-target fidelity with novelty: mean and fit SD (n={len(seeds)})');ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'novel_interval_yield.pdf');fig.savefig(out/'novel_interval_yield.png',dpi=150)
    fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True)
    for method in methods:
        if not method.startswith(('AR_','CVAE_')):continue
        ys=[]
        for req in requests:
            ys.append(np.mean([x['SEARCH_mean_observed_percentile'] for x in intervals if x['method']==method and x['request_index']==req['index']]))
        ax.plot([x['q_mid'] for x in requests],ys,'o-',label=method.replace('continuous_',''))
    ax.plot([0,1],[0,1],'k--',lw=1,label='Requested = generated mean')
    ax.set(xlabel='Requested TRAIN-survey energy percentile',ylabel='Mean generated TRAIN-survey percentile (SEARCH draws)',title=f'Continuous control response, averaged over {len(seeds)} fits',xlim=(0,1),ylim=(0,1));ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.savefig(out/'continuous_control_response.pdf');fig.savefig(out/'continuous_control_response.png',dpi=150)
    fig,ax=plt.subplots(figsize=(8,5),constrained_layout=True)
    for method in methods:
        values=[];errors=[]
        for tolerance in tolerances:
            v=[x['novel_energy_window_yield']*100 for x in windows if x['method']==method and x['tolerance_meV_cell']==tolerance]
            values.append(np.mean(v));errors.append(np.std(v,ddof=1))
        ax.errorbar(tolerances,values,yerr=errors,marker='o',label=method.replace('continuous_',''))
    ax.set(xlabel='Allowed absolute error from requested energy (meV per cell)',ylabel='Novel accepted orbits / all attempts (%)',
           title='Energy-resolution sensitivity; tolerances are not calibrated model errors')
    ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.savefig(out/'energy_resolution_sweep.pdf');fig.savefig(out/'energy_resolution_sweep.png',dpi=150)
    fig,axes=plt.subplots(2,1,figsize=(7.2,6.5),constrained_layout=True)
    for method in methods:
        if not method.startswith(('AR_','CVAE_')):continue
        histories=[]
        for seed in seeds:
            histories.append(np.genfromtxt(r/'fits'/method/str(seed)/'history.csv',delimiter=',',names=True))
        updates=histories[0]['optimizer_updates']
        if not all(np.array_equal(h['optimizer_updates'],updates) for h in histories):raise ValueError('Training histories have unmatched exposure grids')
        rec=np.stack([h['val_reconstruction'] for h in histories])
        axes[0].plot(updates,rec.mean(0),label=method.replace('continuous_',''))
        if method.startswith('CVAE_'):
            kl=np.stack([h['val_KL'] for h in histories])
            axes[1].plot(updates,kl.mean(0),label=method.replace('CVAE_D2_',''))
    axes[0].set(xlabel='Optimizer updates',ylabel='VAL conditional reconstruction NLL (nats)',title='A. Fitting traces; condition information differs')
    axes[1].set(xlabel='Optimizer updates',ylabel='VAL KL to prior (nats)',title='B. Latent regularization; not proof of decoder use',yscale='log')
    for ax in axes:ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.savefig(out/'learning_diagnostics.pdf');fig.savefig(out/'learning_diagnostics.png',dpi=150)
    receipt=dict(status='COMPLETE_FRESH_DEVELOPMENT_COMPARISON',created_unix=time.time(),elapsed_seconds=time.time()-started,
        protocol_sha256=digest(r/'protocol.json'),proposal_freeze_sha256=digest(r/'generation_complete.json'),
        source_sha256=digest(__file__),SEARCH_reference_sha256=digest(source),proposal_bindings=bindings,
        sealed_TEST_labels_read=0,eligible_SEARCH_orbits=int(eligible.sum()),models=6*len(seeds),methods=8,fit_seeds=seeds,
        primary_fit_seeds=protocol['fit_seeds'],confirmation_extension=extension,
        secondary_analysis_specification_sha256=digest(r/'analysis_specification.json'),
        attempted_draws=sum(x['attempts'] for x in overall),
        uncertainty=f'Sample SD over {len(seeds)} fits. Uniform/mutation controls vary sampling streams, not neural training; no confidence/equivalence claim.',
        interpretation='Retrospective fresh development readout on previously opened SEARCH data; not a new blind DFT assessment or physical entropy.',
        latent_scope='Terminal VAL posterior summaries only; KL and active dimensions do not establish decoder use or controllable physical information.',
        continuous_error_denominator='SEARCH-member raw attempts only, including TRAIN identities; protected count reported separately; yield denominator always all raw attempts')
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(aggregates,indent=2))


if __name__=='__main__':main()
