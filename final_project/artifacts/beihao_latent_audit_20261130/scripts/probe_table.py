"""Build the per-seed probe-A table (24 Li / middle) from probe_a.py and probe_a_fp64_check.py outputs.

Usage (from final_project/): python artifacts/beihao_latent_audit_20261130/scripts/probe_table.py runs/beihao_probe/probe_a
Writes probe_table_24_middle.csv/.md into that directory.
"""
import json, sys
import pandas as pd

d = sys.argv[1].rstrip('/') + '/'
df = pd.read_csv(d + 'probe_rows.csv'); df = df[(df.n_Li == 24) & (df.bin == 'middle')]
fp = pd.DataFrame(json.load(open(d + 'fp64_check.json')))
st = json.load(open(d + 'latent_stats.json'))
rows = []
for s in sorted(df.seed.unique()):
    g = lambda ck, stg, pr: df[(df.seed == s) & (df.checkpoint == ck) & (df.stage == stg) & (df.probe == pr)].MSE.item()
    f = lambda stg, fw: fp[(fp.seed == s) & (fp.stage == stg) & (fp.forward == fw)].VAL_MSE.item()
    dr = lambda stg: fp[(fp.seed == s) & (fp.stage == stg) & (fp.forward == 'float32')].distinct_TRAIN_mu_rows.item()
    tr = [x for x in st if x['seed'] == s and x['checkpoint'] == 'last_update.pt' and x['stage'] == 'trained'][0]
    rows.append(dict(seed=s, guess_mean=g('last_update.pt', 'trained', 'guess_TRAIN_mean'),
        shuffled=g('last_update.pt', 'trained', 'shuffled_TRAIN_labels'),
        trained_fp32=f('trained', 'float32'), trained_fp64=f('trained', 'float64'),
        random_fp32=f('random_init', 'float32'), random_fp64=f('random_init', 'float64'),
        sampled_z=g('last_update.pt', 'trained', 'mu_probe_on_sampled_z'),
        bestval_trained_fp32=g('best_validation_beta_0p1.pt', 'trained', 'mu_probe'),
        mu_SD_max=max(tr['mu_TRAIN_SD']), post_var=tr['mean_posterior_variance'], cell_KL=tr['VAL_cell_KL_nats'],
        distinct_mu_fp32_trained=dr('trained'), distinct_mu_fp32_random=dr('random_init')))
t = pd.DataFrame(rows); t.to_csv(d + 'probe_table_24_middle.csv', index=False)
m = t.drop(columns='seed').agg(['mean', 'std'])
cols = ['seed', 'guess_mean', 'shuffled', 'trained_fp32', 'trained_fp64', 'random_fp32', 'random_fp64', 'sampled_z', 'bestval_trained_fp32']
md = ('VAL MSE for standardized C_s, cell 24 Li / middle, terminal last_update.pt unless noted.\n\n| ' + ' | '.join(cols)
      + ' |\n|' + '---|' * len(cols) + '\n')
for r in rows + [dict(seed='mean', **m.loc['mean']), dict(seed='sample SD', **m.loc['std'])]:
    md += '| ' + ' | '.join([str(r['seed'])] + [f'{r[k]:.3g}' for k in cols[1:]]) + ' |\n'
open(d + 'probe_table_24_middle.md', 'w').write(md)
print(t.to_string())
