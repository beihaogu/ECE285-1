"""Score unchanged archived proposals on the native endpoint TRAIN-percentile requests.

Historical generation used the mixed UMA-on-MACE labels. This readout keeps
the proposal stream unchanged and changes the evaluator, not the fit.
"""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import statistics

import numpy as np

from cathode_cvae.conditions import classify, fit_schema
from cathode_cvae.continuous_energy import percentiles, quantiles
from cathode_cvae.learning.explicit_layer_condition import fit_reference as fit_order_reference
from cathode_cvae.runtime import require_compute_allocation
from native_core import RUNS, BASE, SCRATCH, ATOMS, SEEDS, stage_check, load_json, digest, write


def csv_write(path, rows):
    if not rows:
        raise ValueError(f"No results for {path}")
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main_archives():
    roots = {
        "Nov16_radial": BASE / "proposals",
        "Nov24_local": RUNS / "local_latent_20261124/proposals",
        "Nov24_hierarchical_SOAP": RUNS / "hierarchical_soap_20261124/proposals",
        "Nov25_checkpoint_and_SOAP": RUNS / "soap_training_20261125/proposals",
        "Dec1_masked_denoiser": RUNS / "denoising_joint_20261201/proposals",
    }
    for panel, directory in roots.items():
        for family in sorted(directory.iterdir()):
            if not family.is_dir():
                continue
            seeds = SEEDS[:3] if family.name == "Denoiser" else SEEDS
            for seed in seeds:
                p = family / f"{seed}.npz"
                info = load_json(p.with_suffix(".json"))
                yield panel, family.name, seed, p, info["proposal_sha256"]


def intervention_archives():
    descriptions = [
        ("Nov16_zero_latent", BASE / "latent_intervention/generation_complete.json", "records"),
        ("Nov24_local_sweep", RUNS / "local_latent_20261124/interventions/generation_receipt.json", "files"),
        ("Nov24_free_nats_sweep", RUNS / "local_latent_20261124/interventions_free_nats/generation_receipt.json", "files"),
        ("Nov24_hierarchical_SOAP_sweep", RUNS / "hierarchical_soap_20261124/interventions/generation_receipt.json", "files"),
        ("Nov25_posthoc_prior", RUNS / "soap_training_20261125/frozen_prior/generation_receipt.json", "proposal_archives"),
        ("Nov25_SOAP_retention", RUNS / "soap_training_20261125/latent_retention/generation_receipt.json", "samples"),
        ("Dec1_joint_order", RUNS / "denoising_joint_20261201/joint/generation.json", "archive"),
    ]
    for panel, receipt, field in descriptions:
        for r in load_json(receipt)[field]:
            seed = r.get("fit_seed") or r.get("seed")
            family = r.get("method") or "Frozen_SOAP"
            file = r.get("path") or r.get("proposal") or r.get("output")
            expected = r.get("sha256") or r.get("proposal_sha256") or r.get("output_sha256")
            if not isinstance(file, str) or not expected:
                raise ValueError(f"Unknown intervention archive role: {panel}, keys={list(r)}")
            yield panel, family, seed, Path(file), expected


def grouped_metrics(rows, group_fields, fit_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)
    summary = []
    for key, block in groups.items():
        result = dict(zip(group_fields, key))
        result["fits"] = len(block)
        for field in fit_fields:
            values = [r[field] for r in block if r[field] is not None]
            result[field + "_mean"] = statistics.mean(values) if values else None
            result[field + "_SD"] = statistics.stdev(values) if len(values) >= 2 else None
        summary.append(result)
    return summary


class Evaluator:
    def __init__(self, root, protocol):
        with np.load(root / "learning.npz", allow_pickle=False) as learning:
            train = learning["split"].astype(str) == "train"
            self.train_ids = learning["structure_ids"][train].astype(str)
            train_energy = learning["energy_eV_atom"][train]
            train_x = learning["occupancy"][train]
        self.reference = load_json(root / "continuous_reference.json")
        self.requests = load_json(root / "requests.json")
        self.boundary = (np.array([r["lower_eV_atom"] if r["lower_eV_atom"] is not None else -np.inf
                                  for r in self.requests]),
                         np.array([r["upper_eV_atom"] if r["upper_eV_atom"] is not None else np.inf
                                  for r in self.requests]))
        self.train_cutoff = float(quantiles(self.reference, 12, .2))
        schema = fit_schema(np.full(len(train_energy), 12), train_energy,
                            np.full(len(train_energy), "train"), n_sites=24)
        cache = Path(protocol["SEARCH_reference"])
        if digest(cache) != protocol["inputs_sha256"][str(cache)]:
            raise ValueError("Native SEARCH cache changed since staging")
        with np.load(cache, allow_pickle=False) as archive:
            if not np.all(archive["role"].astype(str) == "search"):
                raise ValueError("Only SEARCH scores are available to proposal replay")
            order = np.argsort(archive["canonical_vacancy_codes"])
            self.codes = archive["canonical_vacancy_codes"][order].astype(np.int64)
            self.ids = archive["structure_ids"][order].astype(str)
            self.energies = archive["energy_eV"][order] / ATOMS
        self.coarse = classify(schema, 12, self.energies)
        self.pct = percentiles(self.reference, 12, self.energies)
        if len(self.codes) != 9856 or len(np.unique(self.codes)) != len(self.codes):
            raise ValueError("Unexpected SEARCH identity coverage")
        self.new = ~np.isin(self.ids, self.train_ids)
        common = RUNS / "soap_training_20261125/expanded/common_assessment.npz"
        with np.load(common, allow_pickle=False) as data:
            self.union_ids = data["structure_ids"][data["excluded_union_train"]].astype(str)
        if len(self.union_ids) != 4096 or not set(self.train_ids) <= set(self.union_ids):
            raise ValueError("Union novelty boundary differs")
        self.union_new = ~np.isin(self.ids, self.union_ids)
        self.order_native = fit_order_reference(Path(protocol["parent"]), train_x, train_energy,
                                                self.requests, train_ids=self.train_ids)
        original_joint = RUNS / "soap_training_20261125/joint_order"
        self.order_old = load_json(original_joint.parent / "layer_order_reference.json")
        self.order_tie = load_json(original_joint / "protocol.json")["order_power_tie_tolerance"]

    def score(self, raw, codes, req, group, fit, variant, conditional_order=None, union=False):
        codes = np.asarray(codes, dtype=np.int64)
        req = np.asarray(req, dtype=np.int64)
        if (len(codes) != len(req) or len(raw) != len(codes) or raw.shape[1:] != (24,)
                or not np.all(np.isin(raw, [0, 1])) or not np.all(raw.sum(axis=1) == 12)
                or not np.all((req >= 0) & (req < 9))):
            raise ValueError(f"Invalid archived proposal shape or hard count: {group}, {fit}, {variant}")
        n_candidates = len(codes)
        idx = self.codes.searchsorted(codes)
        idx = np.minimum(idx, len(self.codes) - 1)
        search = self.codes[idx] == codes
        eligible = self.union_new if union else self.new
        base = search & eligible[idx]
        energies = self.energies[idx]
        in_window = (energies > self.boundary[0][req]) & (energies <= self.boundary[1][req])
        in_coarse = self.coarse[idx] == np.asarray([r["coarse_bin"] for r in self.requests])[req]
        q_mid = np.asarray([r["q_mid"] for r in self.requests])[req]
        header = dict(panel=group[0], family=group[1], variant=variant, fit_seed=fit,
                      train_exclusion=4096 if union else 2048)
        order_data = None if conditional_order is None else conditional_order[0]
        buckets = [(i, None) for i in range(9)] if order_data is None else [
            (i, q) for i in range(9) for q in ("q25", "q75")
        ]
        per_request = []
        for i, q in buckets:
            here = req == i
            if q is not None:
                here &= order_data == q
            n = int(here.sum())
            if n != 512:
                raise ValueError("Unexpected count in archived fixed request")
            row = header | dict(request=i, order_request=q, attempts=n,
                                distinct_novel=len(np.unique(codes[base & here])),
                                distinct_novel_correct=len(np.unique(codes[base & here & in_window])),
                                joint_native=None, joint_original_order=None)
            if q is not None:
                observed = conditional_order[1]
                eligible_hits = base & here & in_window
                ref_native = self.order_native["windows"][i][q]
                ref_old = self.order_old["windows"][i][q]
                row["joint_native"] = len(np.unique(codes[eligible_hits & ((observed <= ref_native + self.order_tie)
                                            if q == "q25" else (observed >= ref_native - self.order_tie))]))
                row["joint_original_order"] = len(np.unique(codes[eligible_hits & ((observed <= ref_old + self.order_tie)
                                            if q == "q25" else (observed >= ref_old - self.order_tie))]))
            per_request.append(row)
        low = req < 2
        n_unique = lambda selection: int(len(np.unique(codes[selection])))
        # Energy-only studies count each orbit once over disjoint windows.
        # Joint-order studies use two requests per window and average the
        # request-specific yields, matching their original aggregate.
        if order_data is None:
            narrow = n_unique(base & in_window)
            joint_native = None
            joint_old = None
        else:
            narrow = sum(r["distinct_novel_correct"] for r in per_request)
            joint_native = sum(r["joint_native"] for r in per_request) / n_candidates
            joint_old = sum(r["joint_original_order"] for r in per_request) / n_candidates
        result = header | dict(attempts=n_candidates, eligible_raw_draws=int(base.sum()),
            protected_draws=int((~search).sum()), eligible_universe=int(eligible.sum()),
            novel_unique_yield=n_unique(base) / n_candidates,
            novel_correct_interval_yield=narrow / n_candidates,
            novel_correct_coarse_yield=n_unique(base & in_coarse) / n_candidates,
            novel_bottom20_on_two_lowest_requests=n_unique(base & low & (energies <= self.train_cutoff)) / int(low.sum()),
            SEARCH_mean_interval_miss_meV_cell=float(np.maximum(0., np.maximum(self.boundary[0][req] - energies,
                energies - self.boundary[1][req]))[search].mean() * ATOMS * 1000),
            SEARCH_mean_target_percentile_error=float(np.abs(q_mid - self.pct[idx])[search].mean()),
            joint_native_order_yield=joint_native, joint_original_order_yield=joint_old)
        return result, per_request


def replay(root):
    protocol = stage_check(root)
    evaluator = Evaluator(root, protocol)
    per_fit, per_request, bindings = [], [], []
    for panel, family, seed, path, expected in list(main_archives()) + list(intervention_archives()):
        if digest(path) != expected:
            raise ValueError(f"Archived proposal hash changed: {path}")
        bindings.append(dict(panel=panel, family=family, fit_seed=seed, path=str(path), sha256=expected))
        with np.load(path, allow_pickle=False) as archive:
            request_index = archive["request_index"]
            if "occupancy" in archive.files:
                order = (archive["quantile"], archive["ordering"]) if "quantile" in archive.files else None
                variants = [(archive["occupancy"], archive["canonical_vacancy_codes"], "primary", order)]
            else:
                variants = [(archive[key.removesuffix("_codes") + "_occupancy"], archive[key],
                             key.removesuffix("_codes"), None) for key in archive.files if key.endswith("_codes")]
            if not variants:
                raise ValueError(f"No masks in archived proposal file: {path}")
            for raw, codes, mode, order in variants:
                include = [True] if family == "soap_moredata" else [False]
                if (panel == "Nov25_checkpoint_and_SOAP" and family == "soap_4000"
                        or panel == "Nov25_SOAP_retention" and family == "soap_reference"):
                    include.append(True)
                for union in include:
                    result, request = evaluator.score(raw, codes, request_index, (panel, family), seed, mode, order, union)
                    per_fit.append(result)
                    per_request.extend(request)
    out = root / "frozen_proposal_replay"
    out.mkdir(exist_ok=False)
    csv_write(out / "per_fit.csv", per_fit)
    csv_write(out / "per_request.csv", per_request)
    group_fields = ("panel", "family", "variant", "train_exclusion")
    summary = grouped_metrics(per_fit, group_fields, tuple(k for k in per_fit[0] if k not in group_fields + ("fit_seed",)))
    csv_write(out / "summary.csv", summary)
    write(out / "receipt.json", dict(status="COMPLETE_CACHED_PROPOSAL_REPLAY", teacher=protocol["native_teacher_key"],
          ancestry="All evaluated masks were proposed with the original mixed UMA-on-MACE label target",
          intent="Score the unchanged masks by the replacement native TRAIN percentile convention",
          count_of_files=len(bindings), per_fit_rows=len(per_fit), source_sha256=digest(__file__),
          sealed_TEST_labels_read=0, MLIP_calls=0, new_fits=0, inputs=bindings,
          joint_scope="Count unique hits within each requested window/order tail; separate native versus original order thresholds"))
    print(f"Native replay scored {len(bindings)} archived bundles ({len(per_fit)} fit/variant rows)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(SCRATCH) or root == SCRATCH:
        parser.error("Write only under the native-endpoint scratch directory")
    require_compute_allocation()
    replay(root)
