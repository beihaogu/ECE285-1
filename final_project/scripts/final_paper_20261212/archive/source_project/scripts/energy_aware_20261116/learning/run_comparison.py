"""Frozen six-arm continuous-energy development experiment; no sealed labels.

Preparation is lightweight. Fits, generation, and numerical analysis require a
compute allocation. All energy labels refer to fixed MACE endpoints evaluated
by UMA; generated occupancy masks do not themselves contain relaxed positions.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cathode_cvae.conditions import fit_schema, classify
from cathode_cvae.continuous_energy import fit_reference, quantiles, encode, percentiles


OLD = Path('/global/cfs/cdirs/m5397/rsb/2026/classes/ECE285/final_project/runs/enumerable_20261114')
PARENT = OLD/'reference/input24/parent.npz'
CATALOGUE = OLD/'reference/input24/half_orbit_representatives.npz'
ROLES = OLD/'coupled/roles/roles.npz'
SEARCH = OLD/'coupled/analysis/core/evaluator_SEARCH_reference.npz'
VAL_POOL = OLD/'coupled/pools/initial415/reference.npz'
SEEDS = [2026111601,2026111602,2026111603]
MODES = ['multibin','continuous_energy','continuous_percentile']


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p,obj):
    Path(p).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def read(p):
    return json.loads(Path(p).read_text())


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    with np.load(CATALOGUE) as z:
        ids=z['structure_ids'].astype(str); x=z['occupancy']; codes=z['canonical_vacancy_codes']; mult=z['multiplicity']
    with np.load(ROLES) as z:
        assert np.array_equal(ids,z['structure_ids'].astype(str)); roles=z['role'].astype(str)
    rng=np.random.default_rng(2026111600)
    train=np.sort(rng.choice(np.flatnonzero(roles=='search'),2048,replace=False))
    val=np.flatnonzero(roles=='val')
    assert len(val)==128 and len(set(ids[train]) & set(ids[val]))==0
    protocol=dict(status='FROZEN_BEFORE_TRAIN_LABEL_SELECTION',created_unix=time.time(),
        hypothesis='Continuous energy control improves interval fidelity/coverage beyond three bins under identical proposal budgets',
        teacher='frozen UMA-S-1.2.1/omat on fixed MACE-MH-1/omat_pbe endpoints',
        geometry_scope='Occupancy requests index frozen relaxed-coordinate labels; generated masks are deletion structures, not relaxed coordinates',
        parent=str(PARENT),catalogue=str(CATALOGUE),roles=str(ROLES),SEARCH_reference=str(SEARCH),VAL_reference=str(VAL_POOL),
        inputs_sha256={str(p):digest(p) for p in [PARENT,CATALOGUE,ROLES,SEARCH,VAL_POOL]},
        source_sha256=digest(__file__),fit_seeds=SEEDS,modes=MODES,kinds=['ar_baseline','ar_cvae'],
        train_selection='2048 uniform SEARCH orbits without replacement; geometry-only RNG2026111600; identical across all arms and fits',
        train_ids=ids[train].tolist(),val_ids=ids[val].tolist(),
        CDF_measure='Uniform-orbit TRAIN survey; not uniform raw masks, full-space DOS, or thermal distribution',
        train_weights='All one; no class balancing; same rows/optimizer exposure across all arms',
        n_sites=24,n_target=12,atoms=84,updates=4000,batch_size=512,hidden_dim=64,latent_dim=2,
        beta=.1,beta_schedule='reference_updates',features='three radial shells plus remaining count; graph encoder for CVAE, no encoder for AR',
        interval_count=9,draws_per_interval=512,total_attempts_per_method_fit=4608,
        requests='Nine equal TRAIN-survey percentile intervals; endpoints extend to infinities; midpoint target shared; three-bin arm receives its coarse class',
        metrics=['unique novel correct-interval orbits / all attempts','SEARCH conditional interval miss meV/cell',
                 'SEARCH conditional percentile target error','novel orbit coverage/diversity','training/protected/duplicate attempts'],
        novelty='Relative to the shared 2048-row TRAIN survey only; previously generated archive structures may count novel here; no claim of global scientific novelty',
        evaluation='Fresh development proposals on already-opened SEARCH data; original sealed TEST labels never opened',
        controls=['uniform_fixed_count','training_interval_one_swap'],
        streams='Independent PCG64(namespace,fitseed,requestindex,purpose). Neural arms share site uniforms and D2 normals.',
        assessment_policy='No model selection on SEARCH outcomes; terminal exact-update checkpoints; no optional intervention changes this primary assessment')
    write(root/'protocol.json',protocol)
    # Label access is limited to the declared TRAIN and original VAL survey.
    # SEARCH was already opened development evidence in the prior goal; sealed
    # TEST labels are absent from both these files, including decompression.
    with np.load(SEARCH) as z:
        search_ids=z['structure_ids'].astype(str)
        lookup={s:i for i,s in enumerate(search_ids)}
        e_train=z['energy_eV'][[lookup[s] for s in ids[train]]]/84
        assert set(search_ids)==set(ids[roles=='search'])
    with np.load(VAL_POOL) as z:
        pi={s:i for i,s in enumerate(z['structure_ids'].astype(str))}
        e_val=z['energy_eV'][[pi[s+'__final'] for s in ids[val]]]/84
    chosen=np.r_[train,val]; energy=np.r_[e_train,e_val]
    split=np.array(['train']*len(train)+['val']*len(val))
    np.savez_compressed(root/'learning.npz',occupancy=x[chosen],structure_ids=ids[chosen],
        n_target=np.full(len(chosen),12),energy_eV_atom=energy,split=split,weight=np.ones(len(chosen)),
        multiplicity=mult[chosen],parent_sha256=np.asarray(digest(PARENT)))
    reference=fit_reference(np.full(len(chosen),12),energy,split,n_sites=24,
        provenance=dict(parent_sha256=digest(PARENT),survey_measure='uniform orbits',training_ids_sha256=hashlib.sha256('\n'.join(ids[train]).encode()).hexdigest()))
    write(root/'continuous_reference.json',reference)
    schema=fit_schema(np.full(len(chosen),12),energy,split,n_sites=24)
    requests=[]
    for i in range(9):
        low,high=i/9,(i+1)/9; mid=(low+high)/2
        target=float(quantiles(reference,12,mid))
        requests.append(dict(index=i,q_low=low,q_high=high,q_mid=mid,
            lower_eV_atom=None if i==0 else float(quantiles(reference,12,low)),
            upper_eV_atom=None if i==8 else float(quantiles(reference,12,high)),
            target_eV_atom=target,coarse_bin=str(classify(schema,12,target).item())))
    write(root/'requests.json',requests)
    write(root/'preparation_receipt.json',dict(status='PREPARED',created_unix=time.time(),
        protocol_sha256=digest(root/'protocol.json'),data_sha256=digest(root/'learning.npz'),
        reference_sha256=digest(root/'continuous_reference.json'),requests_sha256=digest(root/'requests.json'),
        train_rows=len(train),val_rows=len(val),sealed_TEST_labels_read=0))
    print(json.dumps(dict(status='PREPARED',root=str(root))))


def streams(seed,index):
    # Separate purposes avoid architecture-dependent RNG consumption.
    rng=lambda purpose:np.random.default_rng(np.random.SeedSequence([20261116,seed,index,purpose]))
    return dict(uniform=rng(0).random((512,24),dtype=np.float32),
                latent=rng(1).standard_normal((512,2)).astype(np.float32),
                mutation=rng(2),uniform_mask=rng(3))


def generate(root,model,cfg,method,seed):
    import torch
    from cathode_cvae.learning.train_mask import canonicalize
    from cathode_cvae.learning.generate_mask import resolve_request
    requests=read(root/'requests.json')
    with np.load(PARENT) as z: inv=torch.as_tensor(np.argsort(z['permutations'],axis=1),device='cuda')
    with np.load(root/'learning.npz') as z:
        train=z['split'].astype(str)=='train'; tx=z['occupancy'][train];te=z['energy_eV_atom'][train]
    reference=read(root/'continuous_reference.json')
    raw=[];canonical=[];codes=[];request_index=[];uniform_hashes=[]
    for req in requests:
        stream=streams(seed,req['index'])
        uniform_hashes.append(hashlib.sha256(stream['uniform'].tobytes()).hexdigest())
        if method=='uniform_fixed_count':
            v=stream['uniform_mask'].random((512,24));xx=np.zeros((512,24),np.uint8)
            np.put_along_axis(xx,np.argsort(v,axis=1)[:,:12],1,axis=1)
        elif method=='training_interval_one_swap':
            low=-np.inf if req['lower_eV_atom'] is None else req['lower_eV_atom']
            high=np.inf if req['upper_eV_atom'] is None else req['upper_eV_atom']
            bank=np.flatnonzero((te>low)&(te<=high))
            if not len(bank): raise ValueError('Mutation request has no TRAIN support')
            rr=stream['mutation'];xx=tx[rr.choice(bank,512)].copy()
            for row in xx:
                remove=rr.choice(np.flatnonzero(row))
                add=rr.choice(np.flatnonzero(row==0))
                row[remove]=0;row[add]=1
        else:
            mode=cfg['condition_mode']
            if mode=='multibin':c=resolve_request(cfg,12,req['coarse_bin'])[0]
            else:c=resolve_request(cfg,12,energy_target_eV_atom=req['target_eV_atom'])[0]
            cc=torch.as_tensor(c,device='cuda').repeat(512,1)
            zz=torch.as_tensor(stream['latent'] if model.has_latent else np.empty((512,0),np.float32),device='cuda')
            with torch.no_grad():
                xx=model.sample(cc,12,z=zz,uniforms=torch.as_tensor(stream['uniform'],device='cuda')).cpu().numpy().astype(np.uint8)
        if not np.all(xx.sum(1)==12):raise ValueError('Invalid hard count')
        canon,code=canonicalize(torch.as_tensor(xx,dtype=torch.float32,device='cuda'),inv)
        raw.append(xx);canonical.append(canon.cpu().numpy().astype(np.uint8));codes.append(code)
        request_index.extend([req['index']]*len(xx))
    output=root/'proposals'/method/f'{seed}.npz';output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,occupancy=np.concatenate(raw),canonical_occupancy=np.concatenate(canonical),
        canonical_vacancy_codes=np.concatenate(codes),request_index=request_index)
    write(output.with_suffix('.json'),dict(status='ALL_RAW_ATTEMPTS_FROZEN',method=method,fit_seed=seed,
        attempts=4608,proposal_sha256=digest(output),uniform_stream_sha256=uniform_hashes,
        condition_requests_sha256=digest(root/'requests.json'),checkpoint_sha256=None if cfg is None else digest(root/'fits'/method/str(seed)/'last_update.pt')))


def run(root, extension=False):
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    completed_path=root/('extension_generation_complete.json' if extension else 'generation_complete.json')
    if completed_path.exists():
        raise FileExistsError('Completed proposal receipts are immutable: '+str(completed_path))
    import torch
    from cathode_cvae.learning.generate_mask import load_model
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.time(); fits=[]
    seeds=read(root/'protocol.json')['fit_seeds']
    if extension:
        if not (root/'generation_complete.json').exists() or (root/'analysis').exists():
            raise ValueError('Cost-only extension requires completed primary proposals and no outcome analysis')
        spec=read(root/'extension_protocol.json')
        if spec['primary_protocol_sha256']!=digest(root/'protocol.json'):
            raise ValueError('The original protocol changed')
        seeds=spec['additional_fit_seeds']
    start_path=root/('extension_run_start.json' if extension else 'run_start.json')
    if start_path.exists():start_path=root/f'preserved_resume_start_{int(started)}.json'
    write(start_path,dict(status='EXECUTING',created_unix=started,
        job=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID'),
        CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(),
        protocol_sha256=digest(root/'protocol.json'),source_sha256=digest(__file__)))
    for seed in seeds:
        for kind in ['ar_baseline','ar_cvae']:
            for mode in MODES:
                method=('AR' if kind=='ar_baseline' else 'CVAE_D2')+'_'+mode
                out=root/'fits'/method/str(seed)
                if not (out/'summary.json').exists():
                    if out.exists():raise FileExistsError('Incomplete fit retained for review; declare an isolated retry rather than overwriting: '+str(out))
                    remaining=(spec['maximum_additional_GPU_device_hours']*3600-(time.time()-started)
                               if extension else None)
                    if remaining is not None and remaining<=60:
                        raise TimeoutError('Confirmation extension has no remaining bounded fit budget')
                    out.parent.mkdir(parents=True,exist_ok=True)
                    command=[sys.executable,'-m','cathode_cvae.learning.train_mask','--data',str(root/'learning.npz'),
                        '--parent',str(PARENT),'--output-dir',str(out),'--kind',kind,'--condition-mode',mode,
                        '--latent-dim','2','--encoder','dense' if kind=='ar_baseline' else 'graph',
                        '--graph-context','--context-kernel-mode','radial_shells','--remaining-count-features',
                        '--max-updates','4000','--epochs','10000','--minimum-epochs','10000','--patience','10000',
                        '--batch-size','512','--validation-samples','2','--hidden-dim','64','--seed',str(seed),
                        '--beta-final','.1','--beta-schedule','reference_updates','--device','cuda','--threads','4',
                        '--max-seconds','900','--teacher','uma','--teacher-head','omat','--energy-target','endpoint',
                        '--label-energy-protocol','frozen MACE fixed-cell endpoints; frozen UMA-S-1.2.1 omat canonical energies',
                        '--proposal-geometry-protocol','pristine-derived deletion masks; no generated coordinates']
                    begin=time.time()
                    with (out.parent/f'{seed}.log').open('w') as log:
                        try:
                            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=remaining)
                        except subprocess.TimeoutExpired:
                            write(out.parent/f'{seed}.command.json',dict(command=command,status='TIMEOUT_PRESERVED',
                                elapsed_seconds=time.time()-begin,job=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID')))
                            raise
                    write(out.parent/f'{seed}.command.json',dict(command=command,returncode=result.returncode,elapsed_seconds=time.time()-begin,
                        job=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID')))
                    if result.returncode:raise RuntimeError(f'Fit failed: {out}')
                summary=read(out/'summary.json')
                if summary.get('optimizer_updates')!=4000:
                    raise ValueError(f'Incomplete update budget: {out}: {summary}')
                model,cfg=load_model(out/'last_update.pt','cuda')
                proposal=root/'proposals'/method/f'{seed}.npz'
                if not proposal.exists():generate(root,model,cfg,method,seed)
                fits.append(dict(method=method,seed=seed,checkpoint=str(out/'last_update.pt'),
                    training_seconds=summary['training_seconds'],parameters=cfg['parameter_count']))
                del model;torch.cuda.empty_cache()
        for control in ['uniform_fixed_count','training_interval_one_swap']:
            if not (root/'proposals'/control/f'{seed}.npz').exists():generate(root,None,None,control,seed)
    write(root/('extension_generation_complete.json' if extension else 'generation_complete.json'),dict(status='COMPLETE_FROZEN_BEFORE_EVALUATION',created_unix=time.time(),
        elapsed_seconds=time.time()-started,fits=fits,job=os.environ.get('SLURM_JOB_ID'),step=os.environ.get('SLURM_STEP_ID'),
        sealed_TEST_labels_read=0,protocol_sha256=digest(root/'protocol.json')))
    print(json.dumps(dict(status='GENERATION_COMPLETE',elapsed_seconds=time.time()-started)))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['prepare','run','extend'],required=True);a=p.parse_args()
    if a.stage=='prepare':prepare(a.root.resolve())
    else:run(a.root.resolve(),extension=a.stage=='extend')


if __name__=='__main__':main()
