"""Explicit provenance contract for continuing a generator after MLIP relabelling.

This checks label-version lineage; it does not authorize external actions or
prove that an updated potential is more accurate. Fixed occupancy/role identity
prevents a condition update from silently promoting assessment configurations.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


VERSION = 'generator-label-update-v1'
APPEND_VERSION = 'generator-label-update-v2'


def mask_role_index(structure_ids, occupancy, roles):
    ids=np.asarray(structure_ids).astype(str);x=np.asarray(occupancy);roles=np.asarray(roles).astype(str)
    if ids.ndim!=1 or roles.shape!=ids.shape or x.ndim!=2 or len(x)!=len(ids):
        raise ValueError('Fixed-mask lineage requires aligned IDs, roles and masks')
    if len(set(ids.tolist()))!=len(ids) or not np.isin(x,[0,1]).all():
        raise ValueError('Fixed-mask lineage requires unique identities and binary masks')
    order=np.argsort(ids,kind='stable')
    return dict(n_sites=x.shape[1],rows=[dict(id=ids[i],role=roles[i],
        occupancy=''.join(map(str,x[i].astype(int)))) for i in order])


def mask_role_identity(structure_ids, occupancy, roles):
    payload=mask_role_index(structure_ids,occupancy,roles)
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def index_file(path, payload):
    path=Path(path);path.write_text(json.dumps(payload,indent=2)+'\n')
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _bound_json(path, expected):
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Pool-policy/index source hash changed: '+str(path))
    return json.loads(data)


def _read_index(configuration):
    ref=configuration.get('canonical_mask_role_index') or {}
    if not ref.get('path') or not ref.get('sha256'):raise ValueError('Append-only updates require immutable old/new mask-role indexes')
    index=_bound_json(ref['path'],ref['sha256'])
    ids=[row['id'] for row in index['rows']]
    if len(ids)!=len(set(ids)):raise ValueError('Repeated identity in a mask-role index')
    x=np.array([[int(v) for v in row['occupancy']] for row in index['rows']],np.uint8)
    if x.shape!=(len(ids),index['n_sites']):raise ValueError('Mask-role index dimensions differ')
    identity=mask_role_identity(ids,x,[row['role'] for row in index['rows']])
    if identity!=configuration.get('canonical_mask_roles_sha256'):raise ValueError('Mask-role index differs from checkpoint identity')
    return index


def validate_append_only(receipt, previous, current):
    """Verify a TRAIN-only extension against both frozen geometry role policies."""
    if receipt.get('pool_update_mode')!='append_only_train':raise ValueError('Append mode must be explicit')
    old_index,new_index=_read_index(previous),_read_index(current)
    old={r['id']:r for r in old_index['rows']};new={r['id']:r for r in new_index['rows']}
    if old_index['n_sites']!=new_index['n_sites'] or not set(old)<=set(new):
        raise ValueError('Append-only update removed old masks')
    if any(new[sid]!=row for sid,row in old.items()):raise ValueError('Append-only update changed an old mask or protected role')
    added=sorted(set(new)-set(old))
    if not added or any(new[sid]['role']!='train' for sid in added):
        raise ValueError('Append-only update requires new TRAIN rows only')
    if receipt.get('added_train_ids')!=added:raise ValueError('Appended identities differ from explicit index list')
    pool=_bound_json(receipt['generator_pool_protocol_path'],receipt['generator_pool_protocol_sha256'])
    query=_bound_json(receipt['query_protocol_path'],receipt['query_protocol_sha256'])
    for cfg in [previous,current]:
        if cfg.get('generator_pool_protocol_sha256')!=receipt['generator_pool_protocol_sha256']:
            raise ValueError('Generator pool policy differs from checkpoint/data lineage')
        if cfg.get('generator_pool_query_protocol_sha256')!=receipt['query_protocol_sha256']:
            raise ValueError('Query policy differs from checkpoint/data lineage')
    if pool['query_protocol_sha256']!=receipt['query_protocol_sha256']:
        raise ValueError('Generator/query protocols are not bound')
    role_path=Path(query['roles_source']);role_hash=hashlib.sha256(role_path.read_bytes()).hexdigest()
    if role_hash!=query['roles_sha256'] or role_hash!=pool['role_sha256'] or role_hash!=receipt['parent_roles_sha256']:
        raise ValueError('Frozen parent-role identity changed')
    with np.load(role_path) as z:
        if str(z['parent_sha256'].item())!=current['parent_sha256']:raise ValueError('Parent role table belongs to another parent')
        role=dict(zip(z['structure_ids'].astype(str),z['role'].astype(str)))
    protected=set(query['same_domain_TEST_orbits'])
    allowed=set(pool['generator_initial_TRAIN_orbits'])|set(pool['initial_DFT_orbits_appended_after_initial_potential_fit'])|set(query['development_candidate_bank'])
    validation=set(pool['validation_orbits'])
    for sid,row in new.items():
        if sid in protected:raise ValueError('Protected DFT assessment identity entered generator data')
        if row['role']=='train':
            if role.get(sid)!='search' or sid not in allowed:raise ValueError('New TRAIN identity is outside frozen SEARCH acquisition policy')
        elif row['role']=='val':
            if role.get(sid)!='val' or sid not in validation:raise ValueError('Generator VAL identity changed')
        else:raise ValueError('Assessment rows are forbidden in append-only generator data')
    if {sid for sid,row in new.items() if row['role']=='val'}!=validation:
        raise ValueError('Frozen generator validation cohort changed')
    approved=_bound_json(receipt['approved_additions_path'],receipt['approved_additions_sha256'])
    approved_ids=approved.get('orbit_ids') if isinstance(approved,dict) else approved
    if not isinstance(approved_ids,list) or set(approved_ids)!=set(added):raise ValueError('Appended TRAIN rows differ from acquired-query manifest')
    return dict(pool_update_mode='append_only_train',added_train_ids=added,
        old_mask_roles_sha256=previous['canonical_mask_roles_sha256'],new_mask_roles_sha256=current['canonical_mask_roles_sha256'],
        generator_pool_protocol_sha256=receipt['generator_pool_protocol_sha256'],
        query_protocol_sha256=receipt['query_protocol_sha256'],parent_roles_sha256=role_hash,
        old_mask_role_index_sha256=previous['canonical_mask_role_index']['sha256'],
        new_mask_role_index_sha256=current['canonical_mask_role_index']['sha256'])


def validate_update_receipt(receipt, previous, current, *, checkpoint_sha256):
    """Require independently supplied old/new inference/schema/data bindings.

    ``current`` contains the identities already calculated from the new actual
    data and schemas by the trainer. The receipt cannot override them. Model
    architecture, parent, teacher/head and coordinate protocols are checked by
    the caller before loading any weights.
    """
    version=receipt.get('schema_version')
    if version not in {VERSION,APPEND_VERSION}:
        raise ValueError('Unrecognized generator label-update receipt')
    old_inference=previous.get('authoritative_label_inference_receipt') or {}
    new_inference=current.get('authoritative_label_inference_receipt') or {}
    if not old_inference.get('sha256') or not new_inference.get('sha256'):
        raise ValueError('Explicit old and new label-inference receipts are required')
    if not old_inference.get('model_checkpoint_sha256') or not new_inference.get('model_checkpoint_sha256'):
        raise ValueError('Explicit old and new MLIP checkpoint identities are required in the inference receipts')
    old_masks=previous.get('canonical_mask_roles_sha256')
    new_masks=current.get('canonical_mask_roles_sha256')
    append=None
    if version==APPEND_VERSION:
        append=validate_append_only(receipt,previous,current)
    elif not old_masks or old_masks!=new_masks:
        raise ValueError('Label update changed fixed generator masks or protected roles')
    old_reference=(previous.get('continuous_energy_reference') or {}).get('identity')
    new_reference=(current.get('continuous_energy_reference') or {}).get('identity')
    expected=dict(parent_checkpoint_sha256=checkpoint_sha256,parent_sha256=current['parent_sha256'],
        old_data_sha256=previous['data_sha256'],new_data_sha256=current['data_sha256'],
        old_label_inference_receipt_sha256=old_inference['sha256'],
        new_label_inference_receipt_sha256=new_inference['sha256'],
        old_teacher_checkpoint_sha256=old_inference['model_checkpoint_sha256'],
        new_teacher_checkpoint_sha256=new_inference['model_checkpoint_sha256'],
        old_condition_schema_id=previous['condition_schema_id'],
        new_condition_schema_id=current['condition_schema_id'],
        old_continuous_reference_id=old_reference,new_continuous_reference_id=new_reference)
    if append is None:expected['fixed_mask_roles_sha256']=new_masks
    else:expected.update(append)
    for key,value in expected.items():
        if key not in receipt or receipt[key]!=value:
            raise ValueError('Label-update lineage differs: '+key)
    return dict(schema_version=version,verified_bindings=expected,
        semantics='Weights only; optimizer/noise/update schedule restart. Changed labels and TRAIN condition interpretation are explicit; no accuracy guarantee.')
