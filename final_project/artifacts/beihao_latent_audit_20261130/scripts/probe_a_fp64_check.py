"""Precision check for probe A: mu varies by ~1e-7 within a cell, near the float32
step size for |mu|~1. Re-run the 24/middle probe with a float64 forward pass and
count distinct float32 mu rows. TRAIN/VAL only."""
import sys, json, numpy as np, torch
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import probe_a as P
from cathode_cvae.conditions import classify, encode_observations
from cathode_cvae.graph import PeriodicGraph
from cathode_cvae.learning.generate_mask import load_model
from cathode_cvae.learning.models import make_model
from cathode_cvae.learning.train_mask import canonicalize
from cathode_cvae.learning.physical_auxiliary import prepare_targets
torch.set_num_threads(4)
with np.load(P.DATA) as z:
    s = z['split'].astype(str); k = np.flatnonzero(np.isin(s, ['train', 'val']))
    roles, x, n, e = s[k], z['occupancy'][k], z['n_Li'][k].astype(int), z['energy_eV_atom'][k]
with np.load(P.PARENT) as z: perms = z['permutations']
xt, _ = canonicalize(torch.tensor(x, dtype=torch.float32), torch.tensor(np.argsort(perms, axis=1)))
out = []
for seed in map(int, sys.argv[1:]):
    model, cfg = load_model(f'runs/beihao_probe/fits/cvae_{seed}/last_update.pt', 'cpu')
    bins = classify(cfg['condition_schema'], n, e)
    c = torch.tensor(encode_observations(cfg['condition_schema'], n, e, mode='multibin'))
    _, tgt, _, _ = prepare_targets(x, n, bins, roles, PeriodicGraph.from_dict(cfg['graph']), mode='latent', seed=0)
    cell = np.flatnonzero((n == 24) & (bins == 'middle')); tr = cell[roles[cell] == 'train']; va = cell[roles[cell] == 'val']
    torch.manual_seed(seed)
    rnd = make_model(cfg['kind'], n_sites=cfg['n_sites'], condition_dim=cfg['condition_dim'], latent_dim=cfg['latent_dim'],
        hidden_dim=cfg['hidden_dim'], encoder_kind=cfg['encoder_kind'], graph_data=cfg['graph'], graph_context=cfg['graph_context'],
        context_spec=cfg['decoder_context_spec'], remaining_count_features=cfg['remaining_count_features']).eval()
    for stage, m in [('trained', model), ('random_init', rnd)]:
        for dt in [torch.float32, torch.float64]:
            mtr, _ = P.encode(m, xt[tr], c[tr], dt); mva, _ = P.encode(m, xt[va], c[va], dt)
            ctr, sd = mtr.mean(0), mtr.std(0); sc = np.where(sd > 0, sd, 1)
            coef = P.ridge((mtr - ctr) / sc, tgt[tr].astype(float))
            mse = float(np.mean((tgt[va] - P.pred(coef, (mva - ctr) / sc)) ** 2))
            row = dict(seed=seed, stage=stage, forward=str(dt).split('.')[-1], VAL_MSE=mse, mu_TRAIN_SD=sd.tolist(),
                       mu_abs_mean=np.abs(ctr).tolist(), distinct_TRAIN_mu_rows=int(len(np.unique(mtr, axis=0))), TRAIN_rows=len(tr))
            out.append(row); print(row, flush=True)
json.dump(out, open(__import__('os').environ.get('PROBE_OUT', 'runs/beihao_probe/probe_a') + '/fp64_check.json', 'w'), indent=2)
