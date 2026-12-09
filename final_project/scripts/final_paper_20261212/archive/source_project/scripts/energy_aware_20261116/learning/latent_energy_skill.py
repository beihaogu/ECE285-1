"""Test whether prior latent coordinates predict energy at one fixed condition.

This does not change the CVAE or optimize a latent vector. Independent decoder
uniforms estimate the mean energy conditional on z and c over cached SEARCH
orbits. Holding c fixed prevents a predictor from merely reading its energy
request. Replicates belonging to one z remain one statistical observation.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data):
    Path(p).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def quadratic_features(z):
    """Six coefficients: intercept, two coordinates, and their quadratic terms."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError('The diagnostic is defined for D=2 only')
    return np.column_stack((np.ones(len(z)), z[:, 0], z[:, 1], z[:, 0]**2,
                            z[:, 0]*z[:, 1], z[:, 1]**2))


def grouped_energy(codes, energy, replicates=8):
    """Keep all draws; targets average only cached SEARCH members within each z.

    The resulting observable is conditional on landing in SEARCH. Its missing
    replicate counts are returned and never silently replaced or retried.
    """
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[1] != replicates:
        raise ValueError('Expected one row per z and one column per decoder replicate')
    values = np.array([[energy.get(int(c), np.nan) for c in row] for row in codes])
    counts = np.isfinite(values).sum(1)
    target = np.full(len(codes), np.nan)
    target[counts > 0] = np.nansum(values[counts > 0], axis=1)/counts[counts > 0]
    return target, counts, values


def paired_mse_gain(target, baseline, prediction, seed=2026111699, bootstrap=2000):
    """Paired squared-error difference; bootstrap entire latent groups, not draws."""
    target = np.asarray(target, float)
    difference = (target-np.asarray(baseline))**2-(target-np.asarray(prediction))**2
    rng = np.random.default_rng(seed)
    means = np.concatenate([difference[rng.integers(0, len(target), (min(100, bootstrap-i), len(target)))].mean(1)
                            for i in range(0, bootstrap, 100)])
    return dict(mean_squared_error_gain=float(difference.mean()),
                lower_one_sided_98_75_percent=float(np.quantile(means, .0125)),
                statistical_unit='latent group; independent U replicates remain grouped')


def prepare(root):
    out = root/'latent_energy_skill'
    out.mkdir(exist_ok=False)
    checkpoint = root/'fits/CVAE_D2_continuous_energy/2026111601/last_update.pt'
    primary = read(root/'protocol.json')
    request = read(root/'requests.json')[4]
    write(out/'protocol.json', dict(status='PREPARED_NOT_AUTHORIZED_TO_LAUNCH', created_unix=time.time(),
        checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
        parent=primary['parent'], parent_sha256=sha(primary['parent']),
        SEARCH_reference=primary['SEARCH_reference'], SEARCH_sha256=sha(primary['SEARCH_reference']),
        request=request, source_sha256=sha(__file__),
        condition='Fixed middle TRAIN-quantile request; same c for every latent vector',
        train_latent_groups=2048, validation_latent_groups=512, assessment_latent_groups=512,
        decoder_replicates_per_latent=8, generation_batch_groups=128,
        random_seed=2026111681, maximum_GPU_device_seconds=600,
        heads=['six-coefficient quadratic least squares', 'MLP 2-32-32-1, tanh, 2000 Adam updates'],
        controls=['constant TRAIN mean', 'same head fitted to independently shuffled TRAIN labels'],
        observable='Mean cached SEARCH energy over eight independent decoder U streams at fixed z,c; not an encoder target',
        missing='All attempts retained; no protected-label lookup/retry. Groups lacking any SEARCH draw are excluded from regression with counts reported.',
        statistical_unit='latent group; never treat its eight decoder replicates as independent z observations',
        admission='On validation, both paired MSE gains over constant and shuffled controls must have positive lower 98.75% bootstrap bounds. Four prespecified comparisons use a Bonferroni-inspired 5% family target; bootstrap coverage is a provisional decision heuristic, not a validated finite-sample guarantee. The selected head must also retain a positive held-out lower bound over constant before any gradient extension.',
        selection='Choose admitted head with smallest validation MSE; freeze selected weights before assessment label aggregation. If none admitted, do not attempt latent-gradient sampling.',
        assessment='One held-out group assessment after freezing the head. SEARCH development labels only; not new external/physical validation.',
        limitations='One prespecified model fit and one middle energy condition; conditional mean does not establish novel-yield skill, meaningful physical order parameters, or global-search benefit. Decoder-noise Monte Carlo error can obscure small real effects.',
        forbidden='No CVAE/encoder update, no new MLIP or DFT calls, no protected VAL/TEST label access'))
    print(json.dumps(dict(status='PREPARED_ONLY', protocol=str(out/'protocol.json'))))


def run(root):
    from cathode_cvae.runtime import require_compute_allocation
    require_compute_allocation()
    import torch
    from cathode_cvae.learning.generate_mask import load_model, resolve_request
    from cathode_cvae.learning.train_mask import canonicalize
    start = time.time()
    out = root/'latent_energy_skill'
    protocol = read(out/'protocol.json')
    if (out/'receipt.json').exists():
        raise FileExistsError('Completed skill diagnostic is immutable')
    for file_key, hash_key in [('checkpoint', 'checkpoint_sha256'), ('parent', 'parent_sha256'),
                               ('SEARCH_reference', 'SEARCH_sha256')]:
        if sha(protocol[file_key]) != protocol[hash_key]:
            raise ValueError(f'Frozen {file_key} changed')
    if sha(__file__) != protocol['source_sha256']:
        raise ValueError('Prepared diagnostic source changed')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one visible GPU is required')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    write(out/'launch_receipt.json', dict(status='EXECUTING', started_unix=start,
        job=os.environ.get('SLURM_JOB_ID'), step=os.environ.get('SLURM_STEP_ID'),
        visible_devices=torch.cuda.device_count(), gpu=torch.cuda.get_device_name(),
        uuid=str(getattr(torch.cuda.get_device_properties(0), 'uuid', 'unavailable')),
        protocol_sha256=sha(out/'protocol.json'), source_sha256=sha(__file__)))
    def budget():
        if time.time()-start > protocol['maximum_GPU_device_seconds']:
            raise TimeoutError('Latent energy-skill diagnostic exceeded its frozen 600-second cap')
    model, cfg = load_model(Path(protocol['checkpoint']), 'cuda')
    if cfg['condition_mode'] != 'continuous_energy' or cfg['latent_dim'] != 2:
        raise ValueError('Expected the prespecified D2 continuous-energy checkpoint')
    condition = resolve_request(cfg, 12, energy_target_eV_atom=protocol['request']['target_eV_atom'])[0]
    with np.load(protocol['parent']) as data:
        inv = torch.as_tensor(np.argsort(data['permutations'], axis=1), device='cuda')
    rng = np.random.default_rng(protocol['random_seed'])
    split_codes = {}
    split_z = {}
    rep = protocol['decoder_replicates_per_latent']
    for split in ['train', 'validation', 'assessment']:
        n = protocol[split+'_latent_groups']
        z = rng.standard_normal((n, 2)).astype(np.float32)
        uniform = rng.random((n, rep, 24), dtype=np.float32)
        codes = []
        for lo in range(0, n, protocol['generation_batch_groups']):
            budget()
            hi = min(n, lo+protocol['generation_batch_groups'])
            zz = torch.as_tensor(np.repeat(z[lo:hi], rep, axis=0), device='cuda')
            uu = torch.as_tensor(uniform[lo:hi].reshape(-1, 24), device='cuda')
            cc = torch.as_tensor(condition, device='cuda').repeat(len(zz), 1)
            with torch.no_grad():
                occupancy = model.sample(cc, 12, z=zz, uniforms=uu)
            _, canonical_codes = canonicalize(occupancy, inv)
            codes.append(canonical_codes.reshape(hi-lo, rep))
        split_codes[split] = np.concatenate(codes)
        split_z[split] = z
        np.savez_compressed(out/f'{split}_draws.npz', latent=z, uniforms=uniform,
                            canonical_vacancy_codes=split_codes[split], condition=condition)
    del model
    torch.cuda.empty_cache()
    write(out/'generation_complete.json', dict(status='ALL_PRIOR_DRAWS_FROZEN_BEFORE_HEAD_TRAINING',
          raw_attempts=sum(len(z) for z in split_z.values())*rep, created_unix=time.time()))
    with np.load(protocol['SEARCH_reference']) as data:
        energy = dict(zip(data['canonical_vacancy_codes'].astype(int), data['energy_eV'].astype(float)))
    # Keep the held-out assessment code->energy aggregation after head selection.
    groups = {}
    for split in ['train', 'validation']:
        y, counts, values = grouped_energy(split_codes[split], energy, rep)
        keep = counts > 0
        groups[split] = dict(z=split_z[split][keep], y=y[keep], counts=counts,
                             values=values, excluded=int((~keep).sum()))
    center = float(groups['train']['y'].mean())
    scale = float(groups['train']['y'].std())
    if scale <= 0:
        raise ValueError('TRAIN group-mean energy variance is zero')
    xtrain = groups['train']['z']
    ytrain = (groups['train']['y']-center)/scale
    xval = groups['validation']['z']
    yval = (groups['validation']['y']-center)/scale
    permutation = np.random.default_rng(protocol['random_seed']+91).permutation(len(ytrain))
    predictions = {}
    head_payloads = {}
    for shuffled in [False, True]:
        target = ytrain[permutation] if shuffled else ytrain
        key = 'quadratic_shuffled' if shuffled else 'quadratic'
        coefficient = np.linalg.lstsq(quadratic_features(xtrain), target, rcond=None)[0]
        predictions[key] = quadratic_features(xval)@coefficient
        head_payloads[key] = coefficient
        torch.manual_seed(protocol['random_seed']+77)
        head = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(),
                                   torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)).cuda()
        optimizer = torch.optim.Adam(head.parameters(), lr=.001)
        x = torch.as_tensor(xtrain, device='cuda')
        y = torch.as_tensor(target, dtype=torch.float32, device='cuda')
        batches = np.random.default_rng(protocol['random_seed']+33)
        for update in range(2000):
            if update % 100 == 0:
                budget()
            idx = torch.as_tensor(batches.integers(0, len(x), 256), device='cuda')
            optimizer.zero_grad()
            loss = torch.mean((head(x[idx]).squeeze(1)-y[idx])**2)
            loss.backward()
            optimizer.step()
        key = 'MLP_shuffled' if shuffled else 'MLP'
        with torch.no_grad():
            predictions[key] = head(torch.as_tensor(xval, device='cuda')).squeeze(1).cpu().numpy()
        head_payloads[key] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
        del head, optimizer
    validation = []
    admitted = []
    for name in ['quadratic', 'MLP']:
        over_constant = paired_mse_gain(yval, np.zeros_like(yval), predictions[name])
        over_shuffle = paired_mse_gain(yval, predictions[name+'_shuffled'], predictions[name])
        accepted = all(x['lower_one_sided_98_75_percent'] > 0 for x in [over_constant, over_shuffle])
        mse = float(np.mean((yval-predictions[name])**2))
        validation.append(dict(head=name, standardized_MSE=mse,
            R2_vs_TRAIN_mean=float(1-mse/np.mean(yval**2)),
            over_constant=over_constant, over_shuffled=over_shuffle, admitted=accepted))
        if accepted:
            admitted.append((mse, name))
    chosen = min(admitted)[1] if admitted else None
    torch.save(dict(heads=head_payloads, selected_head=chosen, energy_center_eV_cell=center,
                    energy_scale_eV_cell=scale), out/'frozen_heads.pt')
    write(out/'head_selection.json', dict(status='FROZEN_BEFORE_ASSESSMENT_GROUP_LABEL_AGGREGATION',
        validation=validation, selected_head=chosen, checkpoint_sha256=sha(out/'frozen_heads.pt'),
        validation_groups=len(yval), created_unix=time.time()))
    target, counts, values = grouped_energy(split_codes['assessment'], energy, rep)
    keep = counts > 0
    xassessment = split_z['assessment'][keep]
    yassessment = (target[keep]-center)/scale
    assessment = []
    for name in ['quadratic', 'MLP']:
        if name == 'quadratic':
            pred = quadratic_features(xassessment)@head_payloads[name]
        else:
            head = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(),
                                       torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)).cuda()
            head.load_state_dict(head_payloads[name])
            with torch.no_grad():
                pred = head(torch.as_tensor(xassessment, device='cuda')).squeeze(1).cpu().numpy()
        mse = float(np.mean((yassessment-pred)**2))
        assessment.append(dict(head=name, selected=name == chosen, standardized_MSE=mse,
            R2_vs_TRAIN_mean=float(1-mse/np.mean(yassessment**2)),
            RMSE_meV_cell=float(np.sqrt(mse)*scale*1000),
            over_constant=paired_mse_gain(yassessment, np.zeros_like(yassessment), pred)))
    np.savez_compressed(out/'group_targets.npz',
        train_energy_eV_cell=groups['train']['y'], validation_energy_eV_cell=groups['validation']['y'],
        assessment_energy_eV_cell=target, assessment_SEARCH_draw_count=counts)
    split_receipts = []
    for split in ['train', 'validation', 'assessment']:
        cnt = counts if split == 'assessment' else groups[split]['counts']
        val = values if split == 'assessment' else groups[split]['values']
        first = np.isfinite(val[:, :4]).sum(1)
        second = np.isfinite(val[:, 4:]).sum(1)
        both = (first > 0)&(second > 0)
        a = np.nansum(val[both, :4], axis=1)/first[both]
        b = np.nansum(val[both, 4:], axis=1)/second[both]
        split_receipts.append(dict(split=split, latent_groups=len(cnt), raw_attempts=int(len(cnt)*rep),
            SEARCH_attempts=int(cnt.sum()), protected_attempts=int(len(cnt)*rep-cnt.sum()),
            excluded_zero_SEARCH_groups=int((cnt == 0).sum()),
            independent_half_replicate_energy_correlation=float(np.corrcoef(a, b)[0, 1])))
    budget()
    selected_assessment = next((row for row in assessment if row['selected']), None)
    admitted_gradient = (selected_assessment is not None and
        selected_assessment['over_constant']['lower_one_sided_98_75_percent'] > 0)
    write(out/'receipt.json', dict(status='COMPLETE_LATENT_ENERGY_SKILL_ONLY', elapsed_seconds=time.time()-start,
        validation=validation, assessment=assessment, selected_head=chosen, split_receipts=split_receipts,
        TRAIN_group_energy_sd_meV_cell=scale*1000,
        latent_gradient_sampling_admitted=admitted_gradient,
        gradient_sampling_status='NOT_EXECUTED_REQUIRES_SEPARATE_ROOT_GATE',
        new_MLIP_calls=0, new_DFT_calls=0, sealed_TEST_labels_read=0,
        protocol_sha256=sha(out/'protocol.json'), source_sha256=sha(__file__)))
    print((out/'receipt.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learning-root', type=Path, required=True)
    parser.add_argument('--stage', choices=['prepare', 'run'], required=True)
    args = parser.parse_args()
    (prepare if args.stage == 'prepare' else run)(args.learning_root.resolve())


if __name__ == '__main__':
    main()
