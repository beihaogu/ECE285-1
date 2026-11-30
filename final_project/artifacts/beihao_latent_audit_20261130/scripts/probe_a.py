"""Probe A (encoder side), local rewrite of
scripts/adaptive_20261112/latent_conditional_information_audit.py.

Question: within one (Li count x energy bin) cell, does the encoder mean mu of a
real structure predict that structure's own C_s (nearest-shell vacancy-pair
fraction)?  Only TRAIN and VAL rows are read; TEST masks are dropped before any
computation.  No MLIP, no HPC paths, no compute-allocation gate.

Usage:
  python artifacts/beihao_latent_audit_20261130/scripts/probe_a.py --fits runs/beihao_probe/fits \
      --seeds 2026113001 2026113002 2026113003 --out runs/beihao_probe/probe_a
"""
import argparse, hashlib, json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from cathode_cvae.conditions import classify, encode_observations
from cathode_cvae.graph import PeriodicGraph
from cathode_cvae.learning.generate_mask import load_model
from cathode_cvae.learning.models import make_model, gaussian_kl
from cathode_cvae.learning.train_mask import canonicalize
from cathode_cvae.learning.physical_auxiliary import prepare_targets

DATA = Path('artifacts/current/improvement_v1/training_round0.npz')
PARENT = Path('artifacts/current/core/data/parents/O3_N48_pilot.npz')
BINS = ['low', 'middle', 'high']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ridge(f, y, alpha=1.0):
    """Ridge with an unpenalized intercept (same as the reference audit)."""
    X = np.column_stack((np.ones(len(f)), f))
    pen = alpha * np.eye(X.shape[1]); pen[0, 0] = 0
    return np.linalg.solve(X.T @ X + pen, X.T @ y)


def pred(coef, f):
    return np.column_stack((np.ones(len(f)), f)) @ coef


def metrics(y, yp):
    mse = float(np.mean((y - yp) ** 2))
    rho = float(spearmanr(y, yp).statistic) if np.ptp(yp) > 0 and np.ptp(y) > 0 else None
    return dict(MSE=mse, Spearman=rho)


@torch.no_grad()
def encode(model, x, c, dtype=torch.float32):
    model = model.to(dtype)
    mu, lv = [], []
    for s in range(0, len(x), 512):
        m, l = model.encode(x[s:s + 512].to(dtype), c[s:s + 512].to(dtype))
        mu.append(m.double().numpy()); lv.append(l.double().numpy())
    model.to(torch.float32)
    return np.concatenate(mu), np.concatenate(lv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fits', type=Path, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', required=True)
    ap.add_argument('--checkpoints', nargs='+', default=['last_update.pt', 'best_validation_beta_0p1.pt'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--all-cells', action='store_true', help='Also probe all 9 cells (optional)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    # ---- data: drop TEST rows first, before any computation ----
    with np.load(DATA, allow_pickle=False) as z:
        split = z['split'].astype(str)
        keep = np.flatnonzero(np.isin(split, ['train', 'val']))
        roles = split[keep]
        x = z['occupancy'][keep]
        counts = z['n_Li'][keep].astype(int)
        energy = z['energy_eV_atom'][keep]
    del split
    with np.load(PARENT, allow_pickle=False) as z:
        perms = z['permutations']
    xt, _ = canonicalize(torch.tensor(x, dtype=torch.float32), torch.tensor(np.argsort(perms, axis=1)))

    rows, stats = [], []
    cells_wanted = [(24, 'middle')] + ([(n, b) for n in (12, 24, 36) for b in BINS if (n, b) != (24, 'middle')] if a.all_cells else [])
    graph = schema = target = raw = None
    for seed in a.seeds:
        for ck_name in a.checkpoints:
            ck = a.fits / f'cvae_{seed}' / ck_name
            model, cfg = load_model(ck, 'cpu')
            if cfg['data_sha256'] != sha(DATA) or cfg['parent_sha256'] != sha(PARENT):
                raise ValueError('checkpoint lineage differs from local data/parent')
            if schema is None:
                schema = cfg['condition_schema']; graph = PeriodicGraph.from_dict(cfg['graph'])
                bins = classify(schema, counts, energy)
                c = torch.tensor(encode_observations(schema, counts, energy, mode='multibin'))
                raw, target, _, meta = prepare_targets(x, counts, bins, roles, graph, mode='latent', seed=0)
                (a.out / 'target_metadata.json').write_text(json.dumps(meta['observable'], indent=2) + '\n')
            # random-init control: same config, same seed, never trained
            torch.manual_seed(seed)
            rnd = make_model(cfg['kind'], n_sites=cfg['n_sites'], condition_dim=cfg['condition_dim'],
                             latent_dim=cfg['latent_dim'], hidden_dim=cfg['hidden_dim'],
                             encoder_kind=cfg['encoder_kind'], graph_data=cfg['graph'],
                             graph_context=cfg['graph_context'], context_spec=cfg['decoder_context_spec'],
                             remaining_count_features=cfg['remaining_count_features']).eval()
            models = {'trained': model}
            if ck_name == a.checkpoints[0]:
                models['random_init'] = rnd
            for (n, b) in cells_wanted:
                cell = np.flatnonzero((counts == n) & (bins == b))
                tr = cell[roles[cell] == 'train']; va = cell[roles[cell] == 'val']
                y, yv = target[tr].astype(float), target[va].astype(float)
                for stage, m in models.items():
                    mu_tr, lv_tr = encode(m, xt[tr], c[tr])
                    mu_va, lv_va = encode(m, xt[va], c[va])
                    center = mu_tr.mean(0); sd = mu_tr.std(0)       # float64 moments
                    scale = np.where(sd > 0, sd, 1.0)
                    ftr, fva = (mu_tr - center) / scale, (mu_va - center) / scale
                    coef = ridge(ftr, y)
                    rng = np.random.default_rng(seed * 100 + n * 3 + BINS.index(b))
                    coef_null = ridge(ftr, y[rng.permutation(len(y))])
                    eps = rng.standard_normal(mu_va.shape)
                    zpost = mu_va + np.exp(0.5 * lv_va) * eps
                    preds = {'mu_probe': pred(coef, fva),
                             'shuffled_TRAIN_labels': pred(coef_null, fva),
                             'guess_TRAIN_mean': np.full(len(yv), y.mean())}
                    if stage == 'trained':
                        preds['mu_probe_on_sampled_z'] = pred(coef, (zpost - center) / scale)
                    for k, v in preds.items():
                        rows.append(dict(seed=seed, checkpoint=ck_name, stage=stage, n_Li=n, bin=b,
                                         probe=k, TRAIN_rows=len(tr), VAL_rows=len(va), **metrics(yv, v)))
                    kl_va = 0.5 * (mu_va ** 2 + np.exp(lv_va) - 1 - lv_va).sum(1).mean()
                    stats.append(dict(seed=seed, checkpoint=ck_name, stage=stage, n_Li=n, bin=b,
                        mu_TRAIN_SD=sd.tolist(), mu_TRAIN_mean=center.tolist(),
                        mean_posterior_variance=float(np.exp(lv_va).mean()),
                        VAL_cell_KL_nats=float(kl_va),
                        mu_Cs_Pearson_VAL=[float(np.corrcoef(mu_va[:, j], raw[va])[0, 1]) if np.ptp(mu_va[:, j]) > 0 else None for j in range(mu_va.shape[1])],
                        ridge_coef=coef.tolist()))
            print('probed', seed, ck_name, flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.out / 'probe_rows.csv', index=False)
    (a.out / 'latent_stats.json').write_text(json.dumps(stats, indent=2) + '\n')
    main_cell = df[(df.n_Li == 24) & (df.bin == 'middle')]
    agg = main_cell.groupby(['checkpoint', 'stage', 'probe']).MSE.agg(['mean', 'std', 'count']).reset_index()
    agg.to_csv(a.out / 'probe_summary_24_middle.csv', index=False)
    print(agg.to_string(index=False))
    (a.out / 'receipt.json').write_text(json.dumps(dict(
        data_sha256=sha(DATA), parent_sha256=sha(PARENT), seeds=a.seeds, checkpoints=a.checkpoints,
        TEST_rows_processed=0, TRAIN_rows=int((roles == 'train').sum()), VAL_rows=int((roles == 'val').sum()),
        condition_schema='copied into each checkpoint from artifacts/overnight_20261107/data/condition_schema_uma.json',
        script_sha256=sha(__file__)), indent=2) + '\n')


if __name__ == '__main__':
    main()
