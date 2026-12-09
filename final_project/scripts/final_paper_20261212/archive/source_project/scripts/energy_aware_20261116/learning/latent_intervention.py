"""Replay every prior CVAE draw, then replace z by zero at fixed c and site U.

This is a paired decoder-use diagnostic, not a new fit or calibrated physical
latent control. Only cached SEARCH energies are read after all replays pass.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np

START=time.time()


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def csv_write(p,data):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)


def replay_check(observed,expected,observed_codes,expected_codes):
    if not np.array_equal(observed,expected) or not np.array_equal(observed_codes,expected_codes):
        raise ValueError('Prior replay is not bit-identical to the frozen primary proposals')


def paired_metrics(prior,zero,pc,zc,request,requests,energy,train_codes,atoms=84):
    """All-draw structural/yield denominators; energy differences only on SEARCH pairs."""
    n=len(pc);hamming=np.count_nonzero(prior!=zero,axis=1)
    def arm(codes):
        scored=np.array([int(c) in energy for c in codes])
        novel=scored&~np.isin(codes,list(train_codes));accepted=set()
        for req in requests:
            lo=-np.inf if req['lower_eV_atom'] is None else req['lower_eV_atom']*atoms
            hi=np.inf if req['upper_eV_atom'] is None else req['upper_eV_atom']*atoms
            for i in np.flatnonzero((request==req['index'])&novel):
                if lo<energy[int(codes[i])]<=hi:accepted.add(int(codes[i]))
        return dict(SEARCH_draws=int(scored.sum()),protected_draws=int((~scored).sum()),
            unique_novel_orbits=len(set(codes[novel])),novel_correct_interval_yield=len(accepted)/n)
    a,b=arm(pc),arm(zc)
    pair=np.array([int(x) in energy and int(y) in energy for x,y in zip(pc,zc)])
    d=np.array([energy[int(x)]-energy[int(y)] for x,y in zip(pc[pair],zc[pair])])*1000
    return dict(attempts=n,raw_mask_change_fraction=float(np.mean(hamming>0)),
        orbit_change_fraction=float(np.mean(pc!=zc)),mean_changed_sites=float(hamming.mean()),
        maximum_changed_sites=int(hamming.max()),paired_SEARCH_energy_rows=int(pair.sum()),
        prior_minus_zero_mean_energy_meV_cell=float(d.mean()) if len(d) else None,
        prior_minus_zero_RMS_energy_meV_cell=float(np.sqrt(np.mean(d*d))) if len(d) else None,
        prior_minus_zero_mean_absolute_energy_meV_cell=float(np.abs(d).mean()) if len(d) else None,
        prior_SEARCH_draws=a['SEARCH_draws'],zero_SEARCH_draws=b['SEARCH_draws'],
        prior_protected_draws=a['protected_draws'],zero_protected_draws=b['protected_draws'],
        prior_unique_novel_orbits=a['unique_novel_orbits'],zero_unique_novel_orbits=b['unique_novel_orbits'],
        prior_novel_correct_interval_yield=a['novel_correct_interval_yield'],
        zero_novel_correct_interval_yield=b['novel_correct_interval_yield'],
        zero_minus_prior_yield=b['novel_correct_interval_yield']-a['novel_correct_interval_yield'])


def prepare(root):
    out=root/'latent_intervention';out.mkdir(exist_ok=False)
    result=read(root/'analysis/receipt.json')
    methods=['CVAE_D2_'+mode for mode in ['multibin','continuous_energy','continuous_percentile']]
    models=[]
    for method in methods:
        for seed in result['fit_seeds']:
            checkpoint=root/'fits'/method/str(seed)/'last_update.pt'
            proposal=root/'proposals'/method/f'{seed}.npz'
            models.append(dict(method=method,fit_seed=seed,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                               prior_proposals=str(proposal),prior_proposals_sha256=sha(proposal)))
    write(out/'protocol.json',dict(status='FROZEN_BEFORE_DIRECT_INTERVENTION',created_unix=time.time(),
        models=models,requests_sha256=sha(root/'requests.json'),parent=read(root/'protocol.json')['parent'],
        data_sha256=sha(root/'learning.npz'),source_sha256=sha(__file__),
        maximum_GPU_device_seconds=600,intervention='Prior z versus all-zero z; same condition and bit-identical site-uniform arrays',
        gate='Every primary raw prior mask and canonical code must replay bit-identically before numerical energy readout',
        metrics='Raw mask/orbit changes, Hamming sites, all-attempt novel interval yield, SEARCH-paired energy response',
        limitations='Changing z can change stochastic decoding without giving useful physical control; zero is a prior intervention, not an encoder update',
        protected='Only SEARCH cached energies; protected draws retain zero yield credit and all-attempt denominators',
        statistical_unit='Five paired fits per encoding. Prior draws are replays, not new independent experiments.'))
    print(json.dumps(dict(status='PREPARED',protocol=str(out/'protocol.json'))))


def run(root):
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch
    from cathode_cvae.learning.generate_mask import load_model,resolve_request
    from cathode_cvae.learning.train_mask import canonicalize
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=root/'latent_intervention';protocol=read(out/'protocol.json')
    if (out/'receipt.json').exists():raise FileExistsError('Completed intervention is immutable')
    count=torch.cuda.device_count()
    if count!=1:raise RuntimeError(f'One GPU is required; found {count}')
    write(out/'launch_receipt.json',dict(status='EXECUTING',created_unix=time.time(),
        job=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID'),
        visible_devices=count,gpu=torch.cuda.get_device_name(),uuid=str(getattr(torch.cuda.get_device_properties(0),'uuid','unavailable')),
        protocol_sha256=sha(out/'protocol.json'),source_sha256=sha(__file__)))
    def budget():
        if time.time()-START>protocol['maximum_GPU_device_seconds']:raise TimeoutError('Direct intervention exceeded600s cap')
    spec=importlib.util.spec_from_file_location('frozen_comparison_streams',Path(__file__).with_name('run_comparison.py'))
    stream_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(stream_module)
    requests=read(root/'requests.json')
    if sha(root/'requests.json')!=protocol['requests_sha256']:raise ValueError('Requests changed')
    with np.load(protocol['parent']) as z:inv=torch.as_tensor(np.argsort(z['permutations'],axis=1),device='cuda')
    records=[]
    for entry in protocol['models']:
        budget();checkpoint=Path(entry['checkpoint']);saved=Path(entry['prior_proposals'])
        if sha(checkpoint)!=entry['checkpoint_sha256'] or sha(saved)!=entry['prior_proposals_sha256']:raise ValueError('Frozen model/proposal changed')
        model,cfg=load_model(checkpoint,'cuda')
        with np.load(saved) as z:expected=z['occupancy'];expected_codes=z['canonical_vacancy_codes'];request_index=z['request_index']
        primary_receipt=read(saved.with_suffix('.json'))
        prior=[];zero=[];pc=[];zc=[]
        for req in requests:
            budget();stream=stream_module.streams(entry['fit_seed'],req['index'])
            if hashlib.sha256(stream['uniform'].tobytes()).hexdigest()!=primary_receipt['uniform_stream_sha256'][req['index']]:raise ValueError('Uniform replay identity differs')
            c=(resolve_request(cfg,12,req['coarse_bin'])[0] if cfg['condition_mode']=='multibin' else
               resolve_request(cfg,12,energy_target_eV_atom=req['target_eV_atom'])[0])
            cc=torch.as_tensor(c,device='cuda').repeat(512,1)
            zz=torch.as_tensor(stream['latent'],device='cuda');uu=torch.as_tensor(stream['uniform'],device='cuda')
            with torch.no_grad():xx=model.sample(cc,12,z=zz,uniforms=uu)
            canon,code=canonicalize(xx,inv)
            block=request_index==req['index']
            replay_check(xx.cpu().numpy().astype(np.uint8),expected[block],code,expected_codes[block])
            prior.append(xx.cpu().numpy().astype(np.uint8));pc.append(code)
            with torch.no_grad():zx=model.sample(cc,12,z=torch.zeros_like(zz),uniforms=uu)
            _,zcode=canonicalize(zx,inv);zero.append(zx.cpu().numpy().astype(np.uint8));zc.append(zcode)
        dest=out/f"{entry['method']}_{entry['fit_seed']}.npz"
        np.savez_compressed(dest,prior_occupancy=np.concatenate(prior),zero_occupancy=np.concatenate(zero),
            prior_codes=np.concatenate(pc),zero_codes=np.concatenate(zc),request_index=request_index)
        records.append(dict(**entry,output=str(dest),output_sha256=sha(dest),raw_prior_replay='BIT_IDENTICAL',canonical_prior_replay='BIT_IDENTICAL'))
        del model;torch.cuda.empty_cache()
    budget();write(out/'generation_complete.json',dict(status='ALL_15_PRIOR_REPLAYS_PASS_ZERO_INTERVENTIONS_FROZEN',records=records,created_unix=time.time()))
    # Numerical SEARCH label readout follows the complete replay gate.
    with np.load(read(root/'protocol.json')['SEARCH_reference']) as z:
        energy=dict(zip(z['canonical_vacancy_codes'].astype(int),z['energy_eV'].astype(float)))
    with np.load(root/'learning.npz') as z:
        tx=z['occupancy'][z['split'].astype(str)=='train']
    powers=2**np.arange(23,-1,-1,dtype=np.int64);train_codes=set(((1-tx).astype(np.int64)@powers).tolist())
    original={(x['method'],int(x['fit_seed'])):x for x in csv.DictReader((root/'analysis/per_fit_metrics.csv').open())}
    metrics=[]
    for entry in records:
        with np.load(entry['output']) as z:
            row=paired_metrics(z['prior_occupancy'],z['zero_occupancy'],z['prior_codes'],z['zero_codes'],z['request_index'],requests,energy,train_codes)
        if abs(row['prior_novel_correct_interval_yield']-float(original[(entry['method'],entry['fit_seed'])]['novel_correct_interval_yield']))>1e-14:raise ValueError('Primary yield definition did not replay')
        metrics.append(dict(method=entry['method'],fit_seed=entry['fit_seed'],**row))
    csv_write(out/'per_fit_metrics.csv',metrics)
    summaries=[]
    for method in sorted({x['method'] for x in metrics}):
        items=[x for x in metrics if x['method']==method];row=dict(method=method,fits=len(items))
        for key in metrics[0]:
            if key in {'method','fit_seed'}:continue
            vals=np.array([x[key] for x in items],float);row[key+'_mean']=float(vals.mean());row[key+'_SD']=float(vals.std(ddof=1))
        summaries.append(row)
    csv_write(out/'summary.csv',summaries)
    write(out/'receipt.json',dict(status='COMPLETE_DIRECT_LATENT_INTERVENTION',elapsed_seconds=time.time()-START,
        prior_replayed_attempts=15*4608,zero_latent_attempts=15*4608,independent_fit_seeds=5,
        exact_prior_replays=15,sealed_TEST_labels_read=0,new_MLIP_calls=0,new_DFT_calls=0,
        protocol_sha256=sha(out/'protocol.json'),scope='Finite SEARCH-only decoder sensitivity; not meaningful physical latent control or entropy validation'))
    print(json.dumps(summaries,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--learning-root',type=Path,required=True);p.add_argument('--stage',choices=['prepare','run'],required=True);a=p.parse_args()
    (prepare if a.stage=='prepare' else run)(a.learning_root.resolve())


if __name__=='__main__':main()
