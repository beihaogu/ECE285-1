"""Distribution of probe-A MSE over many untrained (random-init) graph encoders.

Each seed builds one model with the same configuration as the trained D=2 CVAE
(configuration read from a trained checkpoint; its weights are NOT used or
modified), never trains it, and runs the same 24 Li / middle ridge probe.
TRAIN/VAL only. Primary numbers use a float64 forward pass (see fp64_check).

Usage: python artifacts/beihao_latent_audit_20261130/scripts/random_init_distribution.py --n 50 --out runs/beihao_probe/random_init_dist
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
import probe_a as P
from cathode_cvae.conditions import classify, encode_observations
from cathode_cvae.graph import PeriodicGraph
from cathode_cvae.learning.generate_mask import load_model
from cathode_cvae.learning.models import make_model
from cathode_cvae.learning.train_mask import canonicalize
from cathode_cvae.learning.physical_auxiliary import prepare_targets

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=50)
ap.add_argument('--first-seed', type=int, default=2026120001, help='New namespace, distinct from fit seeds 2026113001-005')
ap.add_argument('--config-from', default='runs/beihao_probe/fits/cvae_2026113001/last_update.pt')
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4)

_, cfg = load_model(a.config_from, 'cpu')  # configuration only
with np.load(P.DATA) as z:
    s = z['split'].astype(str); k = np.flatnonzero(np.isin(s, ['train', 'val']))
    roles, x, n, e = s[k], z['occupancy'][k], z['n_Li'][k].astype(int), z['energy_eV_atom'][k]
with np.load(P.PARENT) as z: perms = z['permutations']
bins = classify(cfg['condition_schema'], n, e)
cell = np.flatnonzero((n == 24) & (bins == 'middle')); tr = cell[roles[cell] == 'train']; va = cell[roles[cell] == 'val']
xt, _ = canonicalize(torch.tensor(x[cell], dtype=torch.float32), torch.tensor(np.argsort(perms, axis=1)))
pos = {j: i for i, j in enumerate(cell)}; itr = [pos[j] for j in tr]; iva = [pos[j] for j in va]
c = torch.tensor(encode_observations(cfg['condition_schema'], n[cell], e[cell], mode='multibin'))
_, tgt, _, _ = prepare_targets(x, n, bins, roles, PeriodicGraph.from_dict(cfg['graph']), mode='latent', seed=0)
y, yv = tgt[tr].astype(float), tgt[va].astype(float)

rows = []
for seed in range(a.first_seed, a.first_seed + a.n):
    torch.manual_seed(seed)
    m = make_model(cfg['kind'], n_sites=cfg['n_sites'], condition_dim=cfg['condition_dim'], latent_dim=cfg['latent_dim'],
        hidden_dim=cfg['hidden_dim'], encoder_kind=cfg['encoder_kind'], graph_data=cfg['graph'], graph_context=cfg['graph_context'],
        context_spec=cfg['decoder_context_spec'], remaining_count_features=cfg['remaining_count_features']).eval()
    row = dict(seed=seed)
    for dt, tag in [(torch.float64, 'fp64'), (torch.float32, 'fp32')]:
        mu, lv = P.encode(m, xt, c, dt)
        mtr, mva = mu[itr], mu[iva]; ctr, sd = mtr.mean(0), mtr.std(0); sc = np.where(sd > 0, sd, 1)
        coef = P.ridge((mtr - ctr) / sc, y)
        row[f'MSE_{tag}'] = float(np.mean((yv - P.pred(coef, (mva - ctr) / sc)) ** 2))
        row[f'distinct_TRAIN_mu_{tag}'] = int(len(np.unique(mtr, axis=0)))
        if tag == 'fp64':
            row['mu_TRAIN_SD_max'] = float(sd.max()); row['mean_posterior_variance'] = float(np.exp(lv[iva]).mean())
    rows.append(row); print(row, flush=True)
df = pd.DataFrame(rows); df.to_csv(a.out / 'random_init_mse.csv', index=False)
(a.out / 'receipt.json').write_text(json.dumps(dict(n_models=a.n, seeds=[a.first_seed, a.first_seed + a.n - 1],
    config_from=a.config_from, trained_weights_used=False, trained_checkpoints_modified=False,
    cell='24 Li / middle (11/7 schema)', TRAIN_rows=len(tr), VAL_rows=len(va), TEST_rows_processed=0,
    primary='MSE_fp64'), indent=2) + '\n')
