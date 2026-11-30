"""Collect training receipts: updates, truncation, params, time, VAL KL, reconstruction."""
import csv, json, sys
from pathlib import Path

fits = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/beihao_probe/fits')
out = []
for d in sorted(fits.iterdir()):
    s = d / 'summary.json'
    if not s.exists():
        continue
    summ = json.loads(s.read_text())
    hist = list(csv.DictReader((d / 'history.csv').open()))
    last = hist[-1]
    lat = json.loads((d / 'last_update.pt.latent.json').read_text()) if (d / 'last_update.pt.latent.json').exists() else {}
    pooled = lat.get('pooled', {})
    sel = summ['selection_checkpoints'].get('0.1', {})
    out.append(dict(run=d.name, status=summ['status'], stop_reason=summ['stop_reason'],
        optimizer_updates=summ['optimizer_updates'], truncated_by_time=summ['stop_reason'].startswith('time_cap'),
        parameter_count=summ['parameter_count'], training_seconds=round(summ['training_seconds'], 1),
        final_beta=float(last['beta']),
        terminal_train_reconstruction=float(last['train_reconstruction']),
        terminal_val_reconstruction=float(last['val_reconstruction']),
        terminal_val_KL_nats=float(last['val_KL']),
        terminal_KL_by_dim=pooled.get('KL_nats_by_dimension'),
        terminal_mu_variance_by_dim=pooled.get('posterior_mean_variance_by_dimension'),
        terminal_posterior_variance_by_dim=pooled.get('posterior_variance_mean_by_dimension'),
        active_dims_cutoff_0p001=pooled.get('active_components_by_cutoff', {}).get('0.001'),
        best_val_beta0p1_epoch=sel.get('epoch')))
json.dump(out, open(fits.parent / 'fit_receipts.json', 'w'), indent=2)
cols = ['run', 'status', 'optimizer_updates', 'truncated_by_time', 'parameter_count', 'training_seconds',
        'terminal_val_reconstruction', 'terminal_val_KL_nats', 'active_dims_cutoff_0p001', 'best_val_beta0p1_epoch']
with open(fits.parent / 'fit_receipts.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for r in out:
    print({k: r[k] for k in cols})
    if r['terminal_KL_by_dim']:
        print('   KL/dim', [round(v, 4) for v in r['terminal_KL_by_dim']],
              'mu var', [f'{v:.2e}' for v in r['terminal_mu_variance_by_dim']],
              'post var', [round(v, 3) for v in r['terminal_posterior_variance_by_dim']])
