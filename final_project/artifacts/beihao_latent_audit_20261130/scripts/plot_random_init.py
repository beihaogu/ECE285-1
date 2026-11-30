"""Histogram of random-init probe MSE (50 new seeds) with the 5 trained encoders marked."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = 'runs/beihao_probe/'
r = pd.read_csv(d + 'random_init_dist/random_init_mse.csv')
t = pd.read_csv(d + 'probe_a/probe_table_24_middle.csv')
out = {}
for tag in ['fp64', 'fp32']:
    v = np.sort(r[f'MSE_{tag}'].values); tv = t[f'trained_{tag}'].values
    out[tag] = dict(n=len(v), sorted=v.round(5).tolist(), median=float(np.median(v)),
        q10=float(np.quantile(v, .1)), q90=float(np.quantile(v, .9)),
        frac_0p2_to_0p4=float(((v >= .2) & (v <= .4)).mean()), n_0p2_to_0p4=int(((v >= .2) & (v <= .4)).sum()),
        frac_ge_0p2=float((v >= .2).mean()), frac_below_0p01=float((v < .01).mean()),
        trained=tv.round(5).tolist(),
        trained_percentile_in_random=[float((v < x).mean()) for x in tv],
        trained_median=float(np.median(tv)))
json.dump(out, open(d + 'random_init_dist/summary.json', 'w'), indent=2)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
bins = np.logspace(-5, 0.3, 32)
for ax, tag, title in [(axes[0], 'fp64', 'float64 forward (primary)'), (axes[1], 'fp32', 'float32 forward (reference)')]:
    ax.hist(r[f'MSE_{tag}'], bins=bins, color='#9aa5b1', edgecolor='white', label=f'untrained encoders (n={len(r)})')
    for i, x in enumerate(t[f'trained_{tag}']):
        ax.axvline(x, color='#c0392b', lw=1.6, label='trained encoders (n=5)' if i == 0 else None)
    ax.axvline(1.02, color='black', ls='--', lw=1, label='guess TRAIN mean (1.02)')
    ax.axvspan(.2, .4, color='#f1c40f', alpha=.18, label='0.2-0.4 band')
    ax.set_xscale('log'); ax.set_xlabel('VAL MSE of mu -> C_s probe (log scale; lower = more info)'); ax.set_title(title)
axes[0].set_ylabel('number of encoders'); axes[0].legend(fontsize=8, loc='upper left')
fig.suptitle('Probe A, 24 Li / middle cell: untrained vs trained D=2 graph encoder (own fits, 11/7 schema)', fontsize=10)
fig.tight_layout(); fig.savefig(d + 'random_init_dist/random_vs_trained_mse.png', dpi=150)
for tag in out: print(tag, {k: v for k, v in out[tag].items() if k != 'sorted'}); print('  sorted:', out[tag]['sorted'])
