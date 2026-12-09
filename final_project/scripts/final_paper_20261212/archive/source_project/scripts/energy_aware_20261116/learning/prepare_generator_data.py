"""Prepare fixed-coordinate MACE pseudo-labels for the real DFT-coupled pilot.

Only declared generator TRAIN and original VAL identities are used. Energy
predictions must be accompanied by a hash-bound actual-MLIP inference receipt.
No DFT numerical label or assessment energy is opened.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cathode_cvae.runtime import require_compute_allocation


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['generator-pool-protocol','query-protocol','catalogue','parent','predictions','inference-receipt','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--added-train-ids',type=Path,help='JSON list or {orbit_ids:list}; cumulative acquired IDs beyond initial four')
    a=p.parse_args();require_compute_allocation()
    pool,query,inference=read(a.generator_pool_protocol),read(a.query_protocol),read(a.inference_receipt)
    if pool['query_protocol_sha256']!=digest(a.query_protocol):raise ValueError('Frozen generator/query protocols differ')
    role_path=Path(query['roles_source'])
    if digest(role_path)!=pool['role_sha256'] or digest(role_path)!=query['roles_sha256']:raise ValueError('Frozen parent roles changed')
    if not inference.get('model_sha256',inference.get('checkpoint_sha256')):raise ValueError('Actual MLIP weight hash is required')
    if inference.get('output_sha256')!=digest(a.predictions):raise ValueError('Inference receipt does not bind predictions')
    with np.load(role_path) as z:
        roles=dict(zip(z['structure_ids'].astype(str),z['role'].astype(str)))
        if str(z['parent_sha256'].item())!=digest(a.parent):raise ValueError('Parent/role identity differs')
    train=list(pool['generator_initial_TRAIN_orbits'])+list(pool['initial_DFT_orbits_appended_after_initial_potential_fit'])
    if a.added_train_ids:
        added=read(a.added_train_ids);added=added['orbit_ids'] if isinstance(added,dict) else added
        if not isinstance(added,list) or len(set(added))!=len(added):raise ValueError('Acquired TRAIN manifest must contain unique identities')
        if not set(added)<=set(query['development_candidate_bank']):raise ValueError('Acquired additions are outside candidate policy')
        train+=added
    val=list(pool['validation_orbits']);wanted=train+val
    if len(set(wanted))!=len(wanted):raise ValueError('Generator identities overlap or repeat')
    if any(roles.get(s)!='search' for s in train) or any(roles.get(s)!='val' for s in val):raise ValueError('Generator rows cross protected roles')
    if set(wanted)&set(query['same_domain_TEST_orbits']):raise ValueError('Protected DFT assessment entered generator pool')
    with np.load(a.catalogue) as z:
        ids=z['structure_ids'].astype(str);ci={sid:i for i,sid in enumerate(ids)}
        rows=np.array([ci[s] for s in wanted]);x=z['occupancy'][rows];n=z['n_target'][rows]
        if str(z['parent_sha256'].item())!=digest(a.parent):raise ValueError('Catalogue/parent identity differs')
    with np.load(a.predictions) as z:
        pi=z['orbit_ids'].astype(str) if 'orbit_ids' in z else z['structure_ids'].astype(str)
        kind=z['frame_kind'].astype(str) if 'frame_kind' in z else np.array(['final']*len(pi))
        take=kind=='final';pi=np.array([s.removesuffix('__final') for s in pi[take]])
        if len(set(pi))!=len(pi):raise ValueError('Duplicate final coordinate predictions')
        index={sid:i for i,sid in enumerate(pi)}
        if not set(wanted)<=set(pi):raise ValueError('Prediction pool misses declared generator identities')
        ix=np.array([index[s] for s in wanted]);e=z['energy_eV'][take][ix];nat=z['n_atoms'][take][ix]
    if not np.isfinite(e).all() or np.any(nat<=0):raise ValueError('Invalid prediction energies/atom counts')
    with np.load(a.parent) as z:
        expected_atoms=len(z['numbers'])-len(z['target_indices'])+n
    if not np.array_equal(nat,expected_atoms):raise ValueError('Prediction atom counts disagree with the parent and occupancy masks')
    a.output.mkdir(parents=True,exist_ok=False)
    path=a.output/'learning.npz'
    np.savez_compressed(path,occupancy=x,structure_ids=wanted,n_target=n,energy_eV_atom=e/nat,
        split=np.array(['train']*len(train)+['val']*len(val)),weight=np.ones(len(wanted)),
        parent_sha256=np.asarray(digest(a.parent)),
        generator_pool_protocol_sha256=np.asarray(digest(a.generator_pool_protocol)),
        generator_pool_query_protocol_sha256=np.asarray(digest(a.query_protocol)))
    receipt=dict(status='PREPARED_CURRENT_MACE_FIXED_GEOMETRY_PSEUDO_LABELS',train_rows=len(train),val_rows=len(val),
        train_ids=train,val_ids=val,predictions_sha256=digest(a.predictions),inference_receipt_sha256=digest(a.inference_receipt),
        actual_MLIP_checkpoint_sha256=inference.get('model_sha256',inference.get('checkpoint_sha256')),
        generator_pool_protocol_sha256=digest(a.generator_pool_protocol),query_protocol_sha256=digest(a.query_protocol),
        output_sha256=digest(path),source_sha256=digest(__file__),DFT_labels_read=0,assessment_labels_read=0,
        scope='Unchanged parent/coordinate protocol required by the source inference receipt; occupancy does not prove coordinate equality')
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(status=receipt['status'],train_rows=len(train),val_rows=len(val))))


if __name__=='__main__':main()
