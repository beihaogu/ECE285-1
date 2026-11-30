"""Intervention B (generation side): fix condition (24 Li / middle) and the AR
uniform random numbers, change only z, and measure C_s of generated masks.

model.sample(c, n, z=..., uniforms=...) already accepts an explicit z and a
(batch, 48) table of uniforms, so no model internals are modified. No encoder,
no MLIP, no energies; only C_s is reported. No data rows are read except
TRAIN/VAL C_s to express effects in units of the TRAIN cell SD.

Noise floor: the same model sampled with a second, independent uniform table
(U2). A z effect must clearly exceed the change caused by redrawing uniforms.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).parent))
import probe_a as P
from cathode_cvae.conditions import classify
from cathode_cvae.graph import PeriodicGraph
from cathode_cvae.learning.generate_mask import load_model, resolve_request
from cathode_cvae.learning.physical_auxiliary import vacancy_pair_values, prepare_targets

ap = argparse.ArgumentParser()
ap.add_argument('--fits', type=Path, default=Path('runs/beihao_probe/fits'))
ap.add_argument('--seeds', type=int, nargs='+', required=True)
ap.add_argument('--count', type=int, default=500)
ap.add_argument('--uniform-seed', type=int, default=2026120101)
ap.add_argument('--uniform-seed-2', type=int, default=2026120102)
ap.add_argument('--grid', type=float, nargs='+', default=[-2, -1, 0, 1, 2])
ap.add_argument('--n-li', type=int, default=24)
ap.add_argument('--bin', default='middle')
ap.add_argument('--bootstrap', type=int, default=2000)
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); torch.set_num_threads(4)


def uniforms(seed):
    u = np.random.default_rng(seed).random((a.count, 48)).astype(np.float32)
    return torch.tensor(np.minimum(u, np.nextafter(np.float32(1), np.float32(0))))


U1, U2 = uniforms(a.uniform_seed), uniforms(a.uniform_seed_2)
graph = cell_mean = cell_sd = None
samples, summary = [], []


def gen(model, cfg, z, U):
    c_vec = resolve_request(cfg, a.n_li, a.bin)[0]
    c = torch.tensor(c_vec).repeat(a.count, 1)
    zt = None if z is None else torch.tensor(np.tile(z, (a.count, 1)), dtype=torch.float32)
    occ = model.sample(c, a.n_li, z=zt, uniforms=U).numpy().astype(np.uint8)
    assert (occ.sum(1) == a.n_li).all() and np.isin(occ, [0, 1]).all()
    cs, _ = vacancy_pair_values(occ, graph)
    return occ, cs


for seed in a.seeds:
    for kind in ['cvae', 'ar']:
        model, cfg = load_model(a.fits / f'{kind}_{seed}' / 'last_update.pt', 'cpu')
        if graph is None:
            graph = PeriodicGraph.from_dict(cfg['graph'])
            with np.load(P.DATA) as zf:
                s = zf['split'].astype(str); k = np.flatnonzero(np.isin(s, ['train', 'val']))
                roles, x, n, e = s[k], zf['occupancy'][k], zf['n_Li'][k].astype(int), zf['energy_eV_atom'][k]
            bins = classify(cfg['condition_schema'], n, e)
            _, _, _, meta = prepare_targets(x, n, bins, roles, graph, mode='latent', seed=0)
            cell_mean, cell_sd = meta['cells'][f'{a.n_li}:{a.bin}']['mean'], meta['cells'][f'{a.n_li}:{a.bin}']['scale']
            spec = vacancy_pair_values(x[:1], graph)[1]
        if kind == 'ar':
            settings = [('none', None, None)]
        else:
            settings = [(f'z{j}', j, v) for j in range(cfg['latent_dim']) for v in a.grid]
        base = {}
        for tag, j, v in settings:
            z = None
            if j is not None:
                z = np.zeros(cfg['latent_dim'], np.float32); z[j] = v
            for utag, U in [('U1', U1), ('U2', U2)]:
                if utag == 'U2' and j is not None and v != 0:
                    continue  # noise floor only needed at z=0 and for AR
                occ, cs = gen(model, cfg, z, U)
                key = (tag, v, utag)
                base[key] = (occ, cs)
                for i in range(a.count):
                    samples.append(dict(seed=seed, model=kind, axis=tag, z_value=v, uniforms=utag, row=i, C_s=cs[i]))
        # summaries
        if kind == 'ar':
            o1, c1 = base[('none', None, 'U1')]; o2, c2 = base[('none', None, 'U2')]
            summary.append(dict(seed=seed, model='ar', axis='none', mean_Cs_U1=c1.mean(), mean_Cs_U2=c2.mean(),
                SD_Cs_U1=c1.std(ddof=1), SE_mean_U1=c1.std(ddof=1) / np.sqrt(a.count),
                noise_floor_abs_diff_means=abs(c1.mean() - c2.mean())))
        else:
            for j in range(cfg['latent_dim']):
                tag = f'z{j}'
                grid = np.array(a.grid); C = np.stack([base[(tag, v, 'U1')][1] for v in grid])  # (grid, count)
                O = np.stack([base[(tag, v, 'U1')][0] for v in grid])
                zz = np.repeat(grid, a.count); slope = np.polyfit(zz, C.ravel(), 1)[0]
                rng = np.random.default_rng(seed + j)
                boots = []
                for _ in range(a.bootstrap):  # resample uniform rows (paired across z)
                    idx = rng.integers(0, a.count, a.count)
                    boots.append(np.polyfit(zz, C[:, idx].ravel(), 1)[0])
                lo, hi = np.quantile(boots, [.025, .975])
                r = np.corrcoef(zz, C.ravel())[0, 1] if C.std() > 0 else np.nan
                ends = (O[0] != O[-1]).any(1)
                c0a, c0b = base[(tag, 0.0, 'U1')][1], base[(tag, 0.0, 'U2')][1]
                summary.append(dict(seed=seed, model='cvae', axis=tag,
                    mean_Cs_by_z=dict(zip(map(float, grid), C.mean(1).round(6).tolist())),
                    slope_Cs_per_unit_z=slope, slope_CI95=[lo, hi], slope_in_TRAIN_SD=slope / cell_sd,
                    pearson_r_z_Cs=r, change_mean_Cs_z2_minus_zm2=C[-1].mean() - C[0].mean(),
                    frac_masks_changed_z_m2_vs_p2=float(ends.mean()),
                    mean_abs_paired_dCs_z_m2_vs_p2=float(np.abs(C[-1] - C[0]).mean()),
                    SD_Cs_at_z0=c0a.std(ddof=1), SE_mean_at_z0=c0a.std(ddof=1) / np.sqrt(a.count),
                    noise_floor_abs_diff_means_z0=abs(c0a.mean() - c0b.mean())))
        print('done', kind, seed, flush=True)

pd.DataFrame(samples).to_csv(a.out / 'samples_Cs.csv', index=False)
conv = lambda o: o.item() if hasattr(o, 'item') else str(o)
(a.out / 'summary.json').write_text(json.dumps(dict(summary=summary, TRAIN_cell_Cs_mean=cell_mean, TRAIN_cell_Cs_SD=cell_sd,
    observable=spec, condition=f'{a.n_li} Li / {a.bin} (11/7 schema)', count_per_setting=a.count,
    uniform_seeds=[a.uniform_seed, a.uniform_seed_2], grid=a.grid, checkpoint='last_update.pt (terminal)',
    no_energy_or_yield=True, TEST_rows_processed=0), indent=2, default=conv) + '\n')
