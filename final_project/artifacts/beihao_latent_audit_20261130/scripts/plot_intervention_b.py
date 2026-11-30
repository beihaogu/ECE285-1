"""C_s vs z figure for intervention B."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = 'runs/beihao_probe/intervention_b/'
S = json.load(open(d + 'summary.json')); sd_train = S['TRAIN_cell_Cs_SD']
df = pd.read_csv(d + 'samples_Cs.csv')
cv = [s for s in S['summary'] if s['model'] == 'cvae']; ar = [s for s in S['summary'] if s['model'] == 'ar']
floor = max(s['noise_floor_abs_diff_means'] for s in ar); se = np.mean([s['SE_mean_U1'] for s in ar])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.3, 1]))
colors = plt.cm.tab10(np.arange(5)); seeds = sorted({s['seed'] for s in cv})
for i, seed in enumerate(seeds):
    for s in [x for x in cv if x['seed'] == seed]:
        g = np.array(sorted(map(float, s['mean_Cs_by_z']))); m = np.array([s['mean_Cs_by_z'][str(v)] for v in g])
        a1.plot(g, (m - s['mean_Cs_by_z']['0.0']) / sd_train, '-o' if s['axis'] == 'z0' else '--s', color=colors[i], ms=4,
                label=f"seed ..{str(seed)[-3:]} {s['axis']} (slope {s['slope_Cs_per_unit_z']/sd_train:+.3f} SD/unit z)")
a1.axhspan(-floor / sd_train, floor / sd_train, color='grey', alpha=.25, label=f'AR noise floor: redraw uniforms (max {floor:.4f})')
a1.axhspan(-2 * se / sd_train, 2 * se / sd_train, color='grey', alpha=.10, label=f'+-2 SE of a 500-sample mean ({2*se:.4f})')
a1.axhline(0, color='k', lw=.6); a1.set_ylim(-1, 1)
a1.set_xlabel('value of one z coordinate (other coordinate = 0); prior N(0,1)'); a1.set_ylabel('change in mean C_s vs z=0  [TRAIN-cell SD units]')
a1.set_title('Mean C_s of 500 generated masks, same uniforms for every z', fontsize=10); a1.legend(fontsize=6.5, loc='lower left', ncol=2)
seed = seeds[0]; bins = np.linspace(.14, .34, 31)
for lab, sel, col in [('CVAE z0=-2', (df.model == 'cvae') & (df.axis == 'z0') & (df.z_value == -2), 'tab:blue'),
                      ('CVAE z0=+2', (df.model == 'cvae') & (df.axis == 'z0') & (df.z_value == 2), 'tab:red'),
                      ('AR (no z)', (df.model == 'ar') & (df.uniforms == 'U1'), 'k')]:
    v = df[sel & (df.seed == seed)].C_s
    a2.hist(v, bins=bins, histtype='step', lw=1.6, color=col, label=f'{lab}: mean {v.mean():.4f}, SD {v.std():.4f}')
a2.set_xlabel('C_s of each generated mask'); a2.set_ylabel('count (of 500)')
a2.set_title(f'Per-mask spread, seed {seed} (24 Li / middle)', fontsize=10); a2.legend(fontsize=7)
fig.suptitle('Intervention B: change only z, fixed condition and uniforms (own fits, terminal checkpoints, no energies)', fontsize=10)
fig.tight_layout(); fig.savefig(d + 'Cs_vs_z.png', dpi=150)
