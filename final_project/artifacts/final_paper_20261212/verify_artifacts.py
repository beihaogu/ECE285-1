"""Verify the checksums and public split contract of the class evidence packet."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_data(label, parent_hash):
    root = ROOT / "data" / label
    learning = read_npz(root / "learning.npz")
    search = read_npz(root / "SEARCH_reference.npz")
    validation = read_npz(root / "VAL_reference.npz")
    counts = {role: int(np.count_nonzero(learning["split"] == role)) for role in ("train", "val")}
    require(counts == {"train": 2048, "val": 128} and len(learning["split"]) == 2176,
            f"Unexpected learning roles in {label}")
    require(str(learning["parent_sha256"]) == parent_hash, f"Parent mismatch in {label}")
    require(set(learning["n_target"]) == {12}, f"Unexpected training composition in {label}")
    lookup = {structure_id: i for i, structure_id in enumerate(learning["structure_ids"])}
    require(len(lookup) == 2176, f"Repeated learning identity in {label}")
    train_rows = learning["split"] == "train"
    val_rows = learning["split"] == "val"
    train_ids = set(learning["structure_ids"][train_rows])
    val_ids = set(learning["structure_ids"][val_rows])
    for role, reference, expected in (("search", search, 9856), ("val", validation, 128)):
        ids = reference["structure_ids"]
        require(len(ids) == len(set(ids)) == expected, f"Unexpected {label}/{role} identities")
        require(set(reference["role"]) == {role}, f"Unexpected {label}/{role} split tags")
        require(set(reference["n_atoms"]) == {84}, f"Unexpected {label}/{role} atom count")
        require(len(set(reference["canonical_vacancy_codes"])) == expected,
                f"Repeated orbit code in {label}/{role}")
        require(np.isfinite(reference["energy_eV"]).all(), f"Nonfinite energy in {label}/{role}")
        matching = [i for i, structure_id in enumerate(ids) if structure_id in lookup]
        learning_rows = [lookup[ids[i]] for i in matching]
        require(np.array_equal(learning["occupancy"][learning_rows], reference["occupancy"][matching]),
                f"Mask lineage mismatch in {label}/{role}")
        require(np.array_equal(learning["multiplicity"][learning_rows], reference["multiplicity"][matching]),
                f"Multiplicity lineage mismatch in {label}/{role}")
        # Mixed VAL was restored from per-atom energies. Allow at most two
        # float64 ulps for multiplying and dividing by 84 atoms.
        energy_per_atom = learning["energy_eV_atom"][learning_rows]
        restored = reference["energy_eV"][matching] / 84
        require(np.all(np.abs(energy_per_atom - restored) <= 2 * np.spacing(np.abs(energy_per_atom))),
                f"Energy lineage mismatch in {label}/{role}")
        x = reference["occupancy"]
        require(x.shape == (expected, 24) and np.isin(x, (0, 1)).all() and (x.sum(axis=1) == 12).all(),
                f"Invalid {label}/{role} occupancy")
    require(train_ids <= set(search["structure_ids"]) and val_ids.isdisjoint(search["structure_ids"]),
            f"Learning roles overlap protected validation in {label}")
    require(val_ids == set(validation["structure_ids"]), f"Unexpected VAL cohort in {label}")
    ordered_train = learning["structure_ids"][train_rows].tolist()
    train_hash = hashlib.sha256("\n".join(ordered_train).encode()).hexdigest()
    for filename in ("condition_schema.json", "continuous_reference.json", "layer_order_reference.json"):
        schema = read_json(root / filename)
        provenance = schema.get("provenance", schema)
        require(provenance["parent_sha256"] == parent_hash,
                f"Parent mismatch in {label}/{filename}")
        require(schema.get("train_count", schema.get("compositions", {}).get("12", {}).get("train_rows")) == 2048,
                f"Unexpected condition training support in {label}/{filename}")
        if filename != "layer_order_reference.json":
            require(provenance["training_ids_sha256"] == train_hash,
                    f"Unexpected training lineage in {label}/{filename}")
        else:
            packed = json.dumps(ordered_train, separators=(",", ":")).encode()
            require(schema["train_ids_sha256"] == hashlib.sha256(packed).hexdigest(),
                    f"Unexpected training lineage in {label}/{filename}")
    requests = read_json(root / "requests.json")
    require([row["index"] for row in requests] == list(range(9))
            and requests[0]["lower_eV_atom"] is None and requests[-1]["upper_eV_atom"] is None,
            f"Unexpected request contract in {label}")
    require(all(a["upper_eV_atom"] == b["lower_eV_atom"] for a, b in zip(requests, requests[1:])),
            f"Discontinuous request windows in {label}")
    return learning["structure_ids"], search["structure_ids"], validation["structure_ids"]


def main():
    manifest = read_json(ROOT / "manifest.json")
    for relative, record in manifest["files"].items():
        path = ROOT / relative
        require(path.resolve().is_relative_to(ROOT) and not path.is_symlink(),
                f"Evidence path must be local and regular: {relative}")
        require(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"],
                f"Evidence checksum mismatch: {relative}")
    parent_hash = sha256(ROOT / "data/parent.npz")
    original = verify_data("mixed", parent_hash)
    for label in ("uma", "mace"):
        native = verify_data(label, parent_hash)
        require(all(np.array_equal(a, b) for a, b in zip(original, native)),
                f"Unpaired historical and native identities in {label}")
    print(f"Verified {len(manifest['files'])} files and all three N24 split views.")


if __name__ == "__main__":
    main()
