"""TRAIN-only conditioning on layer-normal Fourier power of a vacancy mask."""

import hashlib
import json

import numpy as np


VERSION = "explicit-layer-order-n24-v1"
N_SITES = 24
N_LI = 12
N_REQUESTS = 9


def _identity(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def order_kernel(parent):
    """Weight matrix for the cell's first layer-normal Fourier mode.

    Occupancy is one for Li present. The normalization is by squared Li
    count, giving a dimensionless power. Check the entire stored parent
    action so training and scoring do not pick a privileged origin.
    """
    with np.load(parent, allow_pickle=False) as archive:
        cell = archive["cell_A"]
        positions = archive["positions_A"][archive["target_indices"]]
        permutations = archive["permutations"]
    if (positions.shape != (N_SITES, 3)
            or not np.allclose(cell[:2] @ cell[2], 0., atol=1e-8, rtol=0)):
        raise ValueError("Expected the declared layered 24-site parent")
    if (permutations.ndim != 2 or permutations.shape[1] != N_SITES or len(permutations) == 0
            or not np.issubdtype(permutations.dtype, np.integer)
            or not np.all(np.sort(permutations, axis=1) == np.arange(N_SITES))):
        raise ValueError("Invalid parent site permutations")
    heights = np.linalg.solve(cell.T, positions.T)[2]
    phase_difference = 2 * np.pi * (heights[:, None] - heights[None])
    kernel = np.cos(phase_difference) / N_LI**2
    for operation in permutations:
        if not np.allclose(kernel[np.ix_(operation, operation)], kernel, atol=1e-10, rtol=0):
            raise ValueError("Layer order observable is not invariant under the parent")
    return kernel


def ordering(occupancy, kernel):
    """Compute Fourier power for each row of fixed-composition masks."""
    x = np.asarray(occupancy, dtype=np.float64)
    if (x.ndim != 2 or x.shape[1] != N_SITES or np.shape(kernel) != (N_SITES, N_SITES)
            or not np.isin(x, (0, 1)).all() or not np.all(x.sum(1) == N_LI)):
        raise ValueError("Layer order requires binary half-lithiated N24 masks")
    centered = x - N_LI/N_SITES
    power = np.einsum("ni,ij,nj->n", centered, kernel, centered, optimize=True)
    # This quadratic form is nonnegative analytically.
    return np.maximum(0., power)


def _windows(requests):
    if [r["index"] for r in requests] != list(range(N_REQUESTS)):
        raise ValueError("Expected nine ordered frozen energy requests")
    windows = []
    for i, request in enumerate(requests):
        lower, upper = request["lower_eV_atom"], request["upper_eV_atom"]
        if ((i == 0) != (lower is None) or (i == N_REQUESTS - 1) != (upper is None)
                or (i and windows[-1]["upper_eV_atom"] != lower)):
            raise ValueError("Energy request windows must form one contiguous partition")
        if ((lower is not None and not np.isfinite(lower))
                or (upper is not None and not np.isfinite(upper))
                or (lower is not None and upper is not None and lower >= upper)):
            raise ValueError("Invalid finite energy boundary")
        windows.append(dict(index=i, lower_eV_atom=lower, upper_eV_atom=upper))
    return windows


def energy_index(energy_eV_atom, requests):
    """Assign energy to intervals of the form (lower, upper]."""
    windows = _windows(requests)
    values = np.asarray(energy_eV_atom, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Energy window assignment requires finite values")
    edges = [cell["upper_eV_atom"] for cell in windows[:-1]]
    return np.searchsorted(edges, values, side="left")


def fit_reference(parent, train_occupancy, train_energy_eV_atom, requests, *, train_ids=None):
    """Fit one global TRAIN scale and within-window low/high TRAIN requests."""
    from pathlib import Path

    kernel = order_kernel(parent)
    powers = ordering(train_occupancy, kernel)
    window_ids = energy_index(train_energy_eV_atom, requests)
    if len(powers) == 0 or window_ids.shape != powers.shape:
        raise ValueError("TRAIN masks and energies must have the same nonzero row count")
    mean, scale = float(powers.mean()), float(powers.std())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Layer order has no variation in TRAIN")
    windows = []
    for window in _windows(requests):
        selected = powers[window_ids == window["index"]]
        if not len(selected):
            raise ValueError(f"No TRAIN observations in energy request {window['index']}")
        low, high = (float(x) for x in np.quantile(selected, [.25, .75], method="linear"))
        windows.append(dict(**window, train_count=len(selected), q25=low, q75=high))
    if train_ids is None:
        ids_sha256 = None
    else:
        ids = [str(x) for x in train_ids]
        if len(ids) != len(powers) or len(set(ids)) != len(ids):
            raise ValueError("Expected one distinct identity per TRAIN row")
        ids_sha256 = _identity(ids)
    result = dict(version=VERSION, n_sites=N_SITES, n_target=N_LI,
                  observable="Dimensionless first layer-normal Fourier power of (occupancy - 0.5), divided by 12^2",
                  parent_sha256=hashlib.sha256(Path(parent).read_bytes()).hexdigest(),
                  train_ids_sha256=ids_sha256, train_count=len(powers),
                  mean=mean, scale=scale, windows=windows,
                  train_scope="Unweighted TRAIN mean/population SD and linear within-window quantiles")
    return {**result, "identity": _identity(result)}


def validate_reference(reference):
    """Reject stale or inconsistent serialized physical condition metadata."""
    require = {"version", "n_sites", "n_target", "observable", "parent_sha256", "train_ids_sha256",
               "train_count", "mean", "scale", "windows", "train_scope", "identity"}
    if (not isinstance(reference, dict) or not require <= reference.keys()
            or reference["version"] != VERSION or reference["n_sites"] != N_SITES
            or reference["n_target"] != N_LI):
        raise ValueError("Invalid explicit layer order reference")
    fields = {key: value for key, value in reference.items() if key != "identity"}
    if _identity(fields) != reference["identity"]:
        raise ValueError("Explicit layer order reference identity differs")
    if (not np.isfinite(reference["mean"]) or not 0 <= reference["mean"] <= 1
            or not np.isfinite(reference["scale"]) or reference["scale"] <= 0):
        raise ValueError("Invalid TRAIN layer order normalization")
    windows = reference["windows"]
    _windows(windows)
    if (any(w["train_count"] < 1 or not 0 <= w["q25"] <= w["q75"] <= 1 for w in windows)
            or sum(w["train_count"] for w in windows) != reference["train_count"]):
        raise ValueError("Invalid within-window TRAIN layer order quantiles")
    return reference


def augment(reference, base_conditions, order_power):
    """Append a physical feature to composition and energy-percentile input."""
    validate_reference(reference)
    c = np.asarray(base_conditions, dtype=np.float32)
    if c.ndim == 0 or c.shape[-1] != 2 or not np.all(c[..., 0] == N_LI/N_SITES):
        raise ValueError("Expected half-lithiated N24 composition and one numeric energy condition")
    power = np.broadcast_to(np.asarray(order_power, dtype=np.float64), c.shape[:-1])
    if not np.isfinite(power).all() or np.any((power < 0) | (power > 1)):
        raise ValueError("Layer order power must be finite and in [0,1]")
    standardized = (power - reference["mean"]) / reference["scale"]
    return np.concatenate((c, standardized[..., None].astype(np.float32)), axis=-1)


def request_power(reference, request_index, quantile):
    """Look up a fixed raw TRAIN q25 or q75 target for one energy request."""
    validate_reference(reference)
    if quantile not in ("q25", "q75") or not 0 <= request_index < N_REQUESTS:
        raise ValueError("Expected a frozen energy request index and q25 or q75")
    return float(reference["windows"][request_index][quantile])
