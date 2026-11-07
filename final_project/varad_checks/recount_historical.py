"""Independent recount of the historical benchmark (Varad's check).

Does not import cathode_cvae. It rebuilds the crystal symmetry from the raw
atom positions with spglib, then recounts the success rates from the raw
proposal table, scores, thresholds and known-key list.

Checks:
  1. Symmetry: the Li-site permutations derived here match the stored ones.
  2. Canonical IDs: every proposal's and known key's ID is the smallest bit
     string among its symmetric copies (so rotated copies share one ID).
  3. Yields: success = distinct canonical ID, not in the known history, with
     energy/atom <= the training q20 cutoff; denominator = every attempt,
     including repeats. Averaged over Li counts, then over seeds.

Usage (from final_project/):
  python varad_checks/recount_historical.py --reference runs/varad_historical_recompute/summary.csv
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import spglib

SNAP = Path("artifacts/current")
BASE = SNAP / "improvement_v1"
WEIGHTS = 2 ** np.arange(47, -1, -1, dtype=np.int64)  # first character = most significant bit


def to_int(masks):
    return masks.astype(np.int64) @ WEIGHTS


def derive_permutations(parent):
    """Space-group operations of the full pristine crystal, as Li-site permutations."""
    cell = (parent["cell_A"], np.linalg.solve(parent["cell_A"].T, parent["positions_A"].T).T, parent["numbers"])
    sym = spglib.get_symmetry(cell, symprec=1e-3)
    frac = cell[1][parent["li_indices"]]
    perms = []
    for R, t in zip(sym["rotations"], sym["translations"]):
        moved = frac @ R.T + t
        d = moved[:, None, :] - frac[None, :, :]
        d -= np.round(d)
        dist = np.linalg.norm(d @ parent["cell_A"], axis=2)
        target = dist.argmin(axis=1)
        assert dist.min(axis=1).max() < 1e-2 and len(set(target)) == 48
        perms.append(target)
    return np.unique(np.array(perms), axis=0)


def canonical_ints(masks, perms, chunk=4096):
    """Smallest integer among all symmetric copies of each mask."""
    out = np.empty(len(masks), np.int64)
    for i in range(0, len(masks), chunk):
        m = masks[i:i + chunk]
        images = np.empty((len(m), len(perms)), np.int64)
        for j, p in enumerate(perms):
            image = np.empty_like(m)
            image[:, p] = m  # site s moves to p[s]
            images[:, j] = to_int(image)
        out[i:i + chunk] = images.min(axis=1)
    return out


def bits(strings):
    return np.array([[c == "1" for c in s] for s in strings], np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True, help="summary.csv to compare against")
    ap.add_argument("--output", type=Path, default=Path("runs/varad_independent_recount.json"))
    a = ap.parse_args()
    report = {}

    # 1. Symmetry
    parent = dict(np.load(SNAP / "core/data/parents/O3_N48_pilot.npz"))
    mine = derive_permutations(parent)
    stored = np.unique(parent["permutations"], axis=0)
    same = len(mine) == len(stored) and {tuple(p) for p in mine} == {tuple(p) for p in stored}
    report["symmetry"] = dict(derived=len(mine), stored=len(stored), identical=bool(same))

    # 2. Canonical IDs
    attempts = list(csv.DictReader(open(BASE / "data/final_attempts.csv")))
    keys = sorted({r["canonical_mask"] for r in attempts})
    known = json.loads((BASE / "known_keys_final.json").read_text())
    if isinstance(known, dict):
        known = next(known[k] for k in ["canonical_masks", "canonical_keys", "keys", "known_keys"] if k in known)
    known = set(map(str, known))
    report["canonical"] = {}
    for name, ks in [("proposal_keys", keys), ("known_keys", sorted(known))]:
        b = bits(ks)
        ok = canonical_ints(b, mine) == to_int(b)
        report["canonical"][name] = dict(checked=len(ks), not_canonical=int((~ok).sum()))

    # Every row's Li count must match its mask ('1' = vacant)
    bad_count = sum(r["canonical_mask"].count("0") != int(r["n_Li"]) for r in attempts)
    report["li_count_mismatches"] = bad_count

    # 3. Yields
    q20 = {(r["teacher"], int(r["n_Li"])): float(r["q20_eV_atom"])
           for r in csv.DictReader(open(SNAP / "reports/generation_thresholds.csv")) if r["source"] == "main_train"}
    groups = defaultdict(list)
    for r in attempts:
        groups[r["method"], r["seed"], int(r["n_Li"])].append(r)
    recount = {}
    for teacher in ["uma", "mace"]:
        z = np.load(BASE / f"data/final_scores_{teacher}.npz")
        n_li = z["n_Li"].astype(int)
        per_atom = z["energy_eV"] / (48 + 96 + n_li)  # Co48 O96 plus Li; independent of stored n_atoms
        assert (z["n_atoms"].astype(int) == 144 + n_li).all()
        energy = dict(zip(z["structure_ids"].astype(str), per_atom))
        by_seed = defaultdict(list)
        for (method, seed, n), rows in groups.items():
            successes = {r["canonical_mask"] for r in rows
                         if r["canonical_mask"] not in known and energy[r["scoring_structure_id"]] <= q20[teacher, n]}
            by_seed[method, seed].append(len(successes) / len(rows))
        per_method = defaultdict(list)
        for (method, seed), ys in by_seed.items():
            per_method[method].append(np.mean(ys))
        for method, ys in per_method.items():
            recount[teacher, method] = float(np.mean(ys))

    ref = {(r["teacher"], r["method"]): float(r["mean_low_yield"]) for r in csv.DictReader(open(a.reference))}
    diffs = {f"{t}/{m}": dict(recount=round(v, 6), reference=round(ref[t, m], 6), diff=abs(v - ref[t, m]))
             for (t, m), v in sorted(recount.items())}
    report["yields"] = diffs
    report["max_yield_diff"] = max(d["diff"] for d in diffs.values())
    report["methods_missing"] = sorted(f"{t}/{m}" for t, m in set(ref) ^ set(recount))

    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "yields"}, indent=2))


if __name__ == "__main__":
    main()
