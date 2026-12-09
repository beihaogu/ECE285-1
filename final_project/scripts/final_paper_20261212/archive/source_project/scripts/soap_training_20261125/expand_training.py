"""Freeze a nested N24 survey without changing validation or the energy scale.

Only the already-open SEARCH cache supplies new labels. The output ordering is
the original 2,048 TRAIN rows, 2,048 uniformly selected additional SEARCH orbits,
then the unchanged 128 VAL rows. The supplied fitted energy reference is copied
byte for byte; it is deliberately not refitted on the larger survey.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


FIELDS = ("occupancy", "structure_ids", "n_target", "energy_eV_atom", "split",
          "weight", "multiplicity", "parent_sha256")
EXPECTED_TRAIN = 2048
EXPECTED_ADDITIONS = 2048
EXPECTED_VAL = 128


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def identity_sha(values):
    """Hash an ordered identity list with an explicit JSON string convention."""
    payload = json.dumps(np.asarray(values).astype(str).tolist(),
                         ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def select_additions(search_ids, original_train_ids, *, seed, count=EXPECTED_ADDITIONS):
    """Uniform sampling without replacement, independent of energies/order stats."""
    ids = np.asarray(search_ids).astype(str)
    original = np.asarray(original_train_ids).astype(str)
    if ids.ndim != 1 or original.ndim != 1 or len(set(ids)) != len(ids):
        raise ValueError("SEARCH identities must be a unique one-dimensional list")
    if len(set(original)) != len(original) or not set(original) <= set(ids):
        raise ValueError("Original TRAIN identities must occur once within SEARCH")
    candidates = np.flatnonzero(~np.isin(ids, original))
    if count < 1 or len(candidates) < count:
        raise ValueError("Insufficient distinct non-TRAIN SEARCH candidates")
    # Keep the deterministic sampled order; sorting by energy is forbidden.
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.choice(candidates, size=count, replace=False)


def _publish_npz(path, arrays):
    """Publish a complete archive without replacing an informative prior file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".partial", delete=False) as handle:
        np.savez_compressed(handle, **arrays)
    os.link(handle.name, path)
    os.unlink(handle.name)


def prepare(data_path, search_path, parent_path, reference_path, protocol_path,
            *, seed, outer_reference_path=None):
    """Validate frozen inputs and return survey/identity arrays plus a receipt."""
    from cathode_cvae.continuous_energy import validate_reference

    paths = {"data": data_path, "search": search_path, "parent": parent_path,
             "reference": reference_path, "search_protocol": protocol_path}
    if outer_reference_path is not None:
        paths["outer_reference"] = outer_reference_path
    inputs = {key: binding(path) for key, path in paths.items()}
    parent_sha = inputs["parent"]["sha256"]
    protocol = json.loads(Path(protocol_path).read_text())
    recorded_search = protocol["SEARCH_reference"]
    expected_search_sha = protocol["inputs_sha256"][recorded_search]
    if inputs["search"]["sha256"] != expected_search_sha:
        raise ValueError("SEARCH cache differs from the previously opened protocol")
    recorded_parent = protocol["parent"]
    if parent_sha != protocol["inputs_sha256"][recorded_parent]:
        raise ValueError("Parent differs from the original learning protocol")

    reference = validate_reference(json.loads(Path(reference_path).read_text()))
    if (reference["n_sites"] != 24 or set(reference["compositions"]) != {"12"}
            or reference["compositions"]["12"]["train_rows"] != EXPECTED_TRAIN
            or reference["provenance"].get("parent_sha256") != parent_sha
            or reference["provenance"].get("data_sha256") != inputs["data"]["sha256"]):
        raise ValueError("Use the fitted baseline's exact 2,048-TRAIN energy reference")
    outer_check = None
    if outer_reference_path is not None:
        outer = validate_reference(json.loads(Path(outer_reference_path).read_text()))
        keys = ("schema_version", "units", "n_sites", "fitting_scope",
                "percentile_scope", "interpolation", "compositions")
        if any(reference[key] != outer[key] for key in keys):
            raise ValueError("Outer and fitted references differ in energy-scale values")
        outer_check = {"energy_scale_values_exactly_equal": True,
                       "identities_equal": reference["identity"] == outer["identity"],
                       "provenance_equal": reference["provenance"] == outer["provenance"]}

    with np.load(data_path, allow_pickle=False) as archive:
        if set(archive.files) != set(FIELDS):
            raise ValueError("Unexpected baseline survey schema")
        base = {key: archive[key] for key in FIELDS}
    if str(base["parent_sha256"].item()) != parent_sha:
        raise ValueError("Baseline survey does not bind the supplied parent")
    n_rows = EXPECTED_TRAIN + EXPECTED_VAL
    train = np.flatnonzero(base["split"] == "train")
    val = np.flatnonzero(base["split"] == "val")
    if (base["occupancy"].shape != (n_rows, 24)
            or any(base[k].shape != (n_rows,) for k in FIELDS
                   if k not in {"occupancy", "parent_sha256"})
            or not np.array_equal(train, np.arange(EXPECTED_TRAIN))
            or not np.array_equal(val, np.arange(EXPECTED_TRAIN, n_rows))
            or len(set(base["structure_ids"])) != n_rows
            or not np.isin(base["occupancy"], (0, 1)).all()
            or not np.all(base["occupancy"].sum(1) == 12)
            or not np.all(base["n_target"] == 12)
            or not np.all(base["weight"] == 1)
            or not np.isfinite(base["energy_eV_atom"]).all()
            or np.any(base["multiplicity"] <= 0)):
        raise ValueError("Expected the ordered, equal-orbit-weight 2,048/128 N24 survey")
    train_ids = base["structure_ids"][train]
    val_ids = base["structure_ids"][val]
    if set(train_ids.astype(str)) != set(protocol["train_ids"]):
        raise ValueError("Baseline TRAIN identities differ from the frozen learning protocol")

    with np.load(search_path, allow_pickle=False) as archive:
        # These checks precede the only new-label member access. No mixed-role
        # catalogue or TEST/VAL energy table is opened by this helper.
        ids = archive["structure_ids"]
        role = archive["role"]
        occupancy = archive["occupancy"]
        codes = archive["canonical_vacancy_codes"]
        multiplicity = archive["multiplicity"]
        atoms = archive["n_atoms"]
        if (len(ids) != 9856 or role.shape != ids.shape
                or not np.all(role == "search") or len(set(ids)) != len(ids)
                or len(set(codes)) != len(codes) or occupancy.shape != (len(ids), 24)
                or not np.isin(occupancy, (0, 1)).all()
                or not np.all(occupancy.sum(1) == 12)
                or not np.all(atoms == 84) or np.any(multiplicity <= 0)
                or set(val_ids.astype(str)) & set(ids.astype(str))):
            raise ValueError("Expected the unique, previously opened N24 SEARCH-only table")
        lookup = {str(value): i for i, value in enumerate(ids)}
        baseline_indices = np.asarray([lookup[str(value)] for value in train_ids])
        if (not np.array_equal(base["occupancy"][train], occupancy[baseline_indices])
                or not np.array_equal(base["multiplicity"][train], multiplicity[baseline_indices])):
            raise ValueError("Baseline TRAIN masks/multiplicities differ from SEARCH")
        added_indices = select_additions(ids, train_ids, seed=seed)
        energy = archive["energy_eV"] / atoms
    if (not np.isfinite(energy).all()
            or not np.array_equal(base["energy_eV_atom"][train], energy[baseline_indices])):
        raise ValueError("Baseline TRAIN energies differ from the frozen SEARCH labels")

    added = {
        "occupancy": occupancy[added_indices],
        "structure_ids": ids[added_indices],
        "n_target": np.full(EXPECTED_ADDITIONS, 12),
        "energy_eV_atom": energy[added_indices],
        "split": np.full(EXPECTED_ADDITIONS, "train"),
        "weight": np.ones(EXPECTED_ADDITIONS),
        "multiplicity": multiplicity[added_indices],
    }
    expanded = {}
    for key in FIELDS:
        if key == "parent_sha256":
            expanded[key] = base[key].copy()
            continue
        values = np.asarray(added[key], dtype=base[key].dtype)
        # A narrow string dtype must never truncate a newly added identity.
        if key == "structure_ids" and not np.array_equal(values.astype(str), added[key].astype(str)):
            raise ValueError("Original identity dtype cannot represent the added IDs")
        expanded[key] = np.concatenate((base[key][train], values, base[key][val]))
        if (expanded[key].dtype != base[key].dtype
                or not np.array_equal(expanded[key][:EXPECTED_TRAIN], base[key][train])
                or not np.array_equal(expanded[key][-EXPECTED_VAL:], base[key][val])):
            raise AssertionError("Original TRAIN/VAL values or dtypes changed")
    union_train = np.isin(ids, expanded["structure_ids"][:2 * EXPECTED_TRAIN])
    original_train = np.isin(ids, train_ids)
    added_train = union_train & ~original_train
    if (union_train.sum() != 4096 or added_train.sum() != 2048
            or len(set(expanded["structure_ids"])) != 4224):
        raise AssertionError("Expanded TRAIN identities are not a distinct nested 4,096-set")
    assessment = dict(
        structure_ids=ids, occupancy=occupancy, canonical_vacancy_codes=codes,
        scientific_role=role, multiplicity=multiplicity,
        original_train=original_train, added_train=added_train,
        excluded_union_train=union_train, eligible_for_assessment=~union_train,
        parent_sha256=np.asarray(parent_sha),
    )
    receipt = dict(
        status="NESTED_TRAINING_SURVEY_VALIDATED", inputs=inputs, seed=int(seed),
        rng="NumPy PCG64(seed), choice(non-TRAIN SEARCH catalogue indices, 2048, replace=False)",
        selection="Uniform distinct SEARCH orbit identities, independent of energy values",
        original_train_rows=2048, added_train_rows=2048, train_rows=4096, val_rows=128,
        known_open_SEARCH_orbits=len(ids), common_eligible_SEARCH_orbits=int((~union_train).sum()),
        original_train_identity_sha256=identity_sha(train_ids),
        added_train_identity_sha256=identity_sha(ids[added_indices]),
        expanded_train_identity_sha256=identity_sha(expanded["structure_ids"][:4096]),
        common_eligible_identity_sha256=identity_sha(ids[~union_train]),
        identity_hash_convention="UTF-8 compact JSON ordered list of string IDs",
        source_sha256=sha(__file__), baseline_reference_identity=reference["identity"],
        outer_reference_comparison=outer_check,
        reference_policy="Byte-exact copy of fitted baseline reference; no refitting on added labels",
        validation_policy="Every original VAL field/value/dtype retained at rows 4096:4224",
        ordering="Original TRAIN2048, PCG64-drawn additional TRAIN2048, unchanged VAL128",
        assessment_policy="Original SEARCH category retained. Exclude union TRAIN4096 for EVERY compared model; all raw attempts remain in denominators.",
        assessment_archive="Identity-only; no energy fields. Same eligibility for all data-size/architecture variants.",
        row_dtypes={key: str(value.dtype) for key, value in expanded.items()},
        new_MLIP_calls=0, new_DFT_calls=0, protected_TEST_energy_members_read=0,
    )
    for key, path in paths.items():
        if sha(path) != inputs[key]["sha256"]:
            raise ValueError(f"Input changed during preparation: {key}")
    return expanded, assessment, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "search", "parent", "reference", "search-protocol", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--outer-reference", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--validate-only", action="store_true",
                        help="Validate/select without writing any survey or receipt")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if not args.validate_only:
        from cathode_cvae.runtime import require_compute_allocation
        require_compute_allocation()
    names = ("learning.npz", "common_assessment.npz", "continuous_energy_reference.json",
             "expansion_receipt.json")
    if any((args.output_dir / name).exists() for name in names):
        raise FileExistsError("Preserve all existing expanded-survey outputs")
    expanded, assessment, receipt = prepare(
        args.data, args.search, args.parent, args.reference, args.search_protocol,
        seed=args.seed, outer_reference_path=args.outer_reference)
    if args.validate_only:
        receipt["status"] = "VALIDATED_WITHOUT_OUTPUT_WRITES"
        print(json.dumps(receipt, indent=2, allow_nan=False))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _publish_npz(args.output_dir / "learning.npz", expanded)
    _publish_npz(args.output_dir / "common_assessment.npz", assessment)
    reference_path = args.output_dir / "continuous_energy_reference.json"
    with reference_path.open("xb") as handle:
        handle.write(args.reference.read_bytes())
    if sha(reference_path) != receipt["inputs"]["reference"]["sha256"]:
        raise AssertionError("Copied energy reference is not byte-identical")
    receipt["status"] = "FROZEN_NESTED_TRAINING_SURVEY_COMPLETE"
    receipt["outputs"] = {name: binding(args.output_dir / name) for name in names[:-1]}
    receipt["job"] = os.getenv("SLURM_JOB_ID")
    receipt["step"] = os.getenv("SLURM_STEP_ID")
    with (args.output_dir / "expansion_receipt.json").open("x") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
