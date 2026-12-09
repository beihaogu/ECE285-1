"""Build encoder-only periodic SOAP features for the frozen N24 TRAIN/VAL survey."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from cathode_cvae.runtime import require_compute_allocation


SOAP_SETTINGS = dict(
    species=["Li", "Co", "O"],
    periodic=True,
    r_cut=5.0,
    n_max=4,
    l_max=4,
    sigma=0.5,
    rbf="gto",
    average="off",
    compression={"mode": "off", "species_weighting": None},
    sparse=False,
    dtype="float32",
)
EXPECTED_FEATURES = 390
# This is an engineering check on the float32 raw spectrum under the saved
# parent permutations, not an equivalence threshold for energies or geometries.
SYMMETRY_ATOL = 2e-5
SYMMETRY_RTOL = 2e-4


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(data_path, parent_path, output_path, workers):
    from ase import Atoms
    from dscribe.descriptors import SOAP

    started = time.perf_counter()
    receipt_path = output_path.with_suffix(".json")
    if output_path.suffix != ".npz":
        raise ValueError("SOAP output must end in .npz")
    if output_path.exists() or receipt_path.exists():
        raise FileExistsError("Keep the previous SOAP cache and receipt")
    parent_sha, data_sha = sha(parent_path), sha(data_path)
    # Read masks and role metadata, without reading any energy field.
    with np.load(data_path, allow_pickle=False) as data:
        occupancy = data["occupancy"]
        split = data["split"].astype(str)
        structure_ids = data["structure_ids"].astype(str)
        if str(data["parent_sha256"].item()) != parent_sha:
            raise ValueError("Survey does not bind the specified parent")
    if occupancy.ndim != 2 or occupancy.shape[1] != 24:
        raise ValueError("Expected the fixed 24-site survey")
    if (not np.isin(occupancy, (0, 1)).all() or not np.all(occupancy.sum(1) == 12)
            or split.shape != (len(occupancy),) or structure_ids.shape != split.shape
            or len(set(structure_ids)) != len(structure_ids)
            or set(split) != {"train", "val"}):
        raise ValueError("SOAP input must be a unique binary 12-Li TRAIN/VAL-only survey")
    train = split == "train"

    with np.load(parent_path, allow_pickle=False) as parent:
        numbers = parent["numbers"]
        positions = parent["positions_A"]
        cell = parent["cell_A"]
        mobile = parent["target_indices"]
        permutations = parent["permutations"]
        pbc = parent["pbc"] if "pbc" in parent else np.ones(3, dtype=bool)
    if (not np.array_equal(np.unique(numbers, return_counts=True)[0], [3, 8, 27])
            or not np.array_equal(np.unique(numbers, return_counts=True)[1], [24, 48, 24])
            or mobile.shape != (24,) or np.unique(mobile).size != 24
            or not np.all(numbers[mobile] == 3)
            or positions.shape != (len(numbers), 3)
            or not np.isfinite(positions).all()
            or cell.shape != (3, 3) or not np.isfinite(cell).all()
            or abs(np.linalg.det(cell)) < 1e-12 or pbc.shape != (3,) or not pbc.all()):
        raise ValueError("Expected the frozen, fully periodic pristine Li24Co24O48 parent")
    if (permutations.ndim != 2 or permutations.shape[1] != len(mobile)
            or not np.all(np.sort(permutations, axis=1) == np.arange(len(mobile)))):
        raise ValueError("Parent symmetry actions must be bijections of the mobile sites")
    centers = positions[mobile].copy()

    def geometry(mask):
        keep = np.ones(len(numbers), dtype=bool)
        keep[mobile] = mask.astype(bool)
        return Atoms(numbers=numbers[keep], positions=positions[keep], cell=cell, pbc=pbc)

    soap = SOAP(**SOAP_SETTINGS)
    if soap.get_number_of_features() != EXPECTED_FEATURES:
        raise ValueError("Unexpected SOAP power-spectrum channel count")

    # A small sequential probe measures actual descriptor cost independently
    # of worker startup and tests that changing the mask changes the features.
    train_indices = np.flatnonzero(train)
    probe_indices = train_indices[:min(16, len(train_indices))]
    t = time.perf_counter()
    probe = soap.create([geometry(occupancy[i]) for i in probe_indices],
                        centers=[centers] * len(probe_indices), n_jobs=1)
    probe_seconds = time.perf_counter() - t

    # A symmetry-related mask must carry the same local environments when
    # the candidate-center rows are relabelled by the same operation.
    # Pick distinct non-stabilizer actions of one TRAIN mask.
    mask = occupancy[probe_indices[0]]
    actions = np.flatnonzero(np.any(mask[permutations] != mask, axis=1))
    if not len(actions):
        raise ValueError("No nontrivial TRAIN vacancy permutation to validate")
    picked = np.unique(actions[np.linspace(0, len(actions) - 1, min(4, len(actions)), dtype=int)])
    symmetry_pairs = []
    for index in picked:
        operation = permutations[index]
        moved = np.empty_like(mask)
        moved[operation] = mask
        before = probe[0]
        after = soap.create(geometry(moved), centers=centers)[operation]
        np.testing.assert_allclose(after, before, atol=SYMMETRY_ATOL, rtol=SYMMETRY_RTOL)
        symmetry_pairs.append((int(index), before, after))

    t = time.perf_counter()
    raw = soap.create([geometry(row) for row in occupancy],
                      centers=[centers] * len(occupancy), n_jobs=workers)
    full_seconds = time.perf_counter() - t
    if raw.shape != (*occupancy.shape, EXPECTED_FEATURES) or not np.isfinite(raw).all():
        raise ValueError("Unexpected shape or nonfinite SOAP values")
    np.testing.assert_allclose(raw[probe_indices], probe, rtol=SYMMETRY_RTOL, atol=SYMMETRY_ATOL)
    train_raw = raw[train]
    mean = train_raw.mean(axis=(0, 1), dtype=np.float64)
    std = train_raw.std(axis=(0, 1), dtype=np.float64)
    # Avoid magnifying rounding noise in null and fixed host-only channels.
    threshold = np.maximum(1.0, np.abs(mean)) * 1e-6
    active = std > threshold
    if not np.any(active):
        raise ValueError("SOAP cache has no varying TRAIN features")
    scale = np.where(active, std, 1.0)
    features = ((raw - mean) / scale).astype(np.float32)
    features[:, :, ~active] = 0.0
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite standardized SOAP values")
    symmetry_audit = []
    for index, before, after in symmetry_pairs:
        discrepancy = after.astype(np.float64) - before
        scaled = discrepancy[:, active] / scale[None, active]
        symmetry_audit.append(dict(operation=index,
            maximum_raw_error=float(np.abs(discrepancy).max()),
            maximum_standardized_active_error=float(np.abs(scaled).max())))
    if sha(parent_path) != parent_sha or sha(data_path) != data_sha:
        raise ValueError("SOAP input changed during computation")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=output_path.name + ".",
                                     suffix=".partial", delete=False) as tmp:
        np.savez(tmp, occupancy=occupancy, features=features, split=split,
                 structure_ids=structure_ids, parent_sha256=np.asarray(parent_sha),
                 data_sha256=np.asarray(data_sha), center_positions_A=centers,
                 train_feature_mean=mean, train_feature_std=std, active_channels=active)
    # Publish only a complete archive and preserve a prior result if present.
    os.link(tmp.name, output_path)
    os.unlink(tmp.name)
    receipt = dict(status="SOAP_CACHE_COMPLETE",
        archive=str(output_path), archive_sha256=sha(output_path),
        parent_sha256=parent_sha, data_sha256=data_sha, source_sha256=sha(Path(__file__)),
        train_rows=int(train.sum()), val_rows=int((~train).sum()), sealed_TEST_labels_read=0,
        energy_fields_read=0, new_MLIP_calls=0, new_DFT_calls=0,
        descriptor_environment="Pristine deletion structures; fixed Cartesian centers of all candidate Li sites",
        descriptor_settings=SOAP_SETTINGS, features_shape=list(features.shape), features_dtype=str(features.dtype),
        dscribe_version=version("dscribe"), ase_version=version("ase"), numpy_version=np.__version__,
        normalization="TRAIN-only channel mean and population standard deviation across masks and candidate sites",
        zero_channels=int((~active).sum()), active_channels=int(active.sum()),
        near_constant_rule="zero if TRAIN SD <= 1e-6 times max(1, abs(TRAIN mean))",
        symmetry_raw_atol=SYMMETRY_ATOL, symmetry_raw_rtol=SYMMETRY_RTOL,
        symmetry_audit=symmetry_audit, job=os.getenv("SLURM_JOB_ID"), step=os.getenv("SLURM_STEP_ID"),
        workers=workers, single_worker_probe_rows=len(probe_indices), single_worker_probe_seconds=probe_seconds,
        full_descriptor_seconds=full_seconds, elapsed_seconds=time.perf_counter() - started)
    with receipt_path.open("x") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(receipt, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    require_compute_allocation()
    if args.workers < 1 or (hasattr(os, "sched_getaffinity") and
                           args.workers > len(os.sched_getaffinity(0))):
        raise ValueError("SOAP workers must fit the step's assigned CPUs")
    build(args.data, args.parent, args.output, args.workers)


if __name__ == "__main__":
    main()
