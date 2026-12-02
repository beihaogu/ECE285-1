"""Independent check of the temperature budget plans (Varad, task 3).

Does not import cathode_cvae. From the raw reference sample it recomputes, for each
Li count and temperature, the Boltzmann-weighted share of each energy range, the 10%
exploration mix, the integer attempt split, the temperature mixture, the effective
sample size and the largest single weight, then compares with runs/varad_allocation.

Usage (from final_project/):
  python varad_checks/check_allocation.py
"""
import json
from pathlib import Path

import numpy as np

KB = 8.617333262145e-05  # eV/K
REF = Path("artifacts/overnight_20261107/data/reference.npz")
SCHEMA = Path("artifacts/overnight_20261107/data/condition_schema_uma.json")
PLAN = Path("runs/varad_allocation/allocation.json")
BINS = ["low", "middle", "high"]
BUDGET, EXPLORE = 128, 0.1


def largest_remainder(p, budget):
    real = np.asarray(p) * budget
    counts = np.floor(real).astype(int)
    for i in np.argsort(-(real - counts), kind="stable")[: budget - counts.sum()]:
        counts[i] += 1
    return counts


def main():
    z = np.load(REF)
    schema = json.loads(SCHEMA.read_text())
    plans = {p["n_target"]: p for p in json.loads(PLAN.read_text())["plans"]}
    problems, worst = [], 0.0

    def close(a, b, what):
        nonlocal worst
        rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
        worst = max(worst, rel)
        if rel > 1e-9:
            problems.append(f"{what}: mine {a} vs plan {b}")

    # Every raw draw has a scored structure; frequencies are raw counts (no degeneracy factor)
    idx = z["raw_sample_indices"]
    assert idx.min() >= 0 and idx.max() < len(z["energy_eV"]), "raw draw points outside the scored set"
    assert np.array_equal(np.bincount(idx, minlength=len(z["energy_eV"])), z["raw_frequency"]), \
        "raw_frequency is not the plain count of raw draws"

    for n in [12, 24, 36]:
        sel = z["n_target"].astype(int) == n
        e_cell = z["energy_eV"][sel]                          # total cell energy, eV
        n_atoms = z["n_atoms"][sel].astype(int)
        freq = z["raw_frequency"][sel].astype(float)
        assert (n_atoms == 48 + 96 + n).all(), "atom count is not Co48 O96 + Li"
        assert (z["n_Li"][sel].astype(int) == n).all()
        assert np.allclose(e_cell / n_atoms, z["energy_eV_atom"][sel], rtol=0, atol=1e-12)
        lo, hi = schema["compositions"][str(n)]["edges_eV_atom"]
        e_atom = e_cell / n_atoms
        label = np.where(e_atom <= lo, "low", np.where(e_atom <= hi, "middle", "high"))
        plan = plans[n]
        assert plan["energy_units"] == "eV/cell" and plan["temperature_units"] == "K"

        mix_static, mix_explore = {}, {}
        temps = plan["temperatures_K"]
        alpha = np.asarray(plan["mixture_condition_weights"])
        for ti, T in enumerate(temps):
            w = freq * np.exp(-(e_cell - e_cell.min()) / (KB * T))   # Boltzmann weight x raw count
            p = w / w.sum()
            pure = np.array([p[label == b].sum() for b in BINS])
            explore = (1 - EXPLORE) * pure + EXPLORE / 3
            # particle ESS with duplicates kept: each raw draw is one particle of weight w_i/f_i... = exp term
            per_draw = np.exp(-(e_cell - e_cell.min()) / (KB * T))
            ess = (freq @ per_draw) ** 2 / (freq @ per_draw ** 2)
            for policy, probs in [("static", pure), ("static_exploration", explore)]:
                entry = next(x for x in plan["per_temperature"]
                             if x["temperature_K"] == T and x["allocation_policy"] == policy)
                got = {r["requested_bin"]: r for r in entry["requests"]}
                attempts = largest_remainder(probs, BUDGET)
                for b, pb, ab in zip(BINS, probs, attempts):
                    close(pb, got[b]["probability"], f"n={n} T={T} {policy} {b} probability")
                    if ab != got[b]["attempts"]:
                        problems.append(f"n={n} T={T} {policy} {b}: attempts mine {ab} vs plan {got[b]['attempts']}")
                if sum(r["attempts"] for r in entry["requests"]) != BUDGET:
                    problems.append(f"n={n} T={T} {policy}: attempts don't sum to {BUDGET}")
                d = entry["reference_diagnostics"]
                close(ess, d["representative_ess"], f"n={n} T={T} ESS")
                close(float(p.max()), d["maximum_representative_mass"], f"n={n} T={T} max mass")
            for b, pb in zip(BINS, pure):
                mix_static[ti, b] = alpha[ti] * pb
            for b, pb in zip(BINS, explore):
                mix_explore[ti, b] = alpha[ti] * pb

        for policy, joint in [("temperature_mixture_static", mix_static),
                              ("temperature_mixture_static_exploration", mix_explore)]:
            entry = next(x for x in plan["temperature_mixtures"] if x["allocation_policy"] == policy)
            keys = list(joint)
            attempts = largest_remainder([joint[k] for k in keys], BUDGET)
            got = {(temps.index(r["temperature_K"]), r["requested_bin"]): r for r in entry["requests"]}
            for k, a in zip(keys, attempts):
                close(joint[k], got[k]["probability"], f"n={n} {policy} {k} probability")
                if a != got[k]["attempts"]:
                    problems.append(f"n={n} {policy} {k}: attempts mine {a} vs plan {got[k]['attempts']}")
            if sum(r["attempts"] for r in entry["requests"]) != BUDGET:
                problems.append(f"n={n} {policy}: mixture attempts don't sum to {BUDGET}")

    # Nested-prefix sensitivity: redo the low/middle/high split using only the first
    # 2048 / 4096 / 8192 raw draws (in the original sampling order) for each Li count.
    sens = json.loads(PLAN.read_text())["reference_pool_sensitivity"]
    prefix_table = []
    for s in sens:
        n, T = s["n_target"], s["temperature_K"]
        draws = idx[z["raw_n_Li"] == n]                     # scored-structure index of each raw draw, in order
        lo, hi = schema["compositions"][str(n)]["edges_eV_atom"]
        full = None
        for row in sorted(s["rows"], key=lambda r: -r["raw_pool_size"]):  # full pool first
            d = draws[: row["raw_pool_size"]]
            e = z["energy_eV"][d]
            e_atom = z["energy_eV_atom"][d]
            lab = np.where(e_atom <= lo, "low", np.where(e_atom <= hi, "middle", "high"))
            w = np.exp(-(e - e.min()) / (KB * T))
            p = w / w.sum()
            probs = {b: float(p[lab == b].sum()) for b in BINS}
            full = full or probs
            l1 = sum(abs(probs[b] - full[b]) for b in BINS)
            ess = w.sum() ** 2 / (w ** 2).sum()
            for b in BINS:
                close(probs[b], row["bin_probability"][b], f"prefix n={n} T={T} size={row['raw_pool_size']} {b}")
            close(ess, row["particle_ess"], f"prefix n={n} T={T} size={row['raw_pool_size']} ESS")
            if abs(l1 - row["l1_difference_to_full_pool"]) > 1e-12:
                problems.append(f"prefix n={n} T={T} size={row['raw_pool_size']}: L1 mine {l1} vs plan {row['l1_difference_to_full_pool']}")
            prefix_table.append((n, T, row["raw_pool_size"], probs["low"], l1, ess))

    print(json.dumps(dict(status="PASS" if not problems else "FAIL",
                          worst_relative_difference=worst, problems=problems[:20]), indent=2))
    print("\nNested-prefix sensitivity (low share, change vs full pool, ESS):")
    for n, T, size, low, l1, ess in sorted(prefix_table):
        print(f"  Li={n:2d} T={T:.0f}K draws={size:5d}  low={low:.6f}  L1={l1:.1e}  ESS={ess:.1f}")


if __name__ == "__main__":
    main()
