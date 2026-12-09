"""TRAIN-only continuous energy conditions for fixed-parent occupancy models.

Energies are eV/atom. Percentiles describe the declared weighted TRAIN survey,
not a complete density of states or an equilibrium distribution. Exact energy
ties share one weighted mid-CDF value. No assessment energies enter fitting.
"""
import numpy as np

from .conditions import schema_identity


VERSION = "continuous-energy-reference-v1"
MODES = ("continuous_energy", "continuous_percentile")


def fit_reference(counts, energies, split, *, n_sites, weights=None, provenance=None):
    counts = np.asarray(counts)
    energies = np.asarray(energies, dtype=float)
    roles = np.asarray(split).astype(str)
    weights = np.ones(len(counts)) if weights is None else np.asarray(weights, dtype=float)
    if counts.ndim != 1 or any(v.shape != counts.shape for v in [energies, roles, weights]):
        raise ValueError("Continuous references need matching one-dimensional arrays")
    train = roles == "train"
    if not train.any() or not np.isfinite(energies[train]).all():
        raise ValueError("A nonempty finite TRAIN energy survey is required")
    if not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Counts must be finite integers")
    if not isinstance(n_sites, int) or n_sites < 1 or np.any((counts < 0) | (counts > n_sites)):
        raise ValueError("Counts are outside the parent")
    if not np.isfinite(weights[train]).all() or np.any(weights[train] <= 0):
        raise ValueError("TRAIN survey weights must be finite and positive")
    compositions = {}
    for n in np.unique(counts[train]):
        take = train & (counts == n)
        e, w = energies[take], weights[take]
        values, inverse = np.unique(e, return_inverse=True)
        mass = np.bincount(inverse, weights=w)
        mean = float(np.average(e, weights=w))
        std = float(np.sqrt(np.average((e-mean)**2, weights=w)))
        compositions[str(int(n))] = dict(train_rows=int(take.sum()),
            mean_eV_atom=mean, scale_eV_atom=std if std > 0 else 1.,
            constant_energy=bool(std == 0), energy_knots_eV_atom=values.tolist(),
            midpoint_percentiles=((np.cumsum(mass)-.5*mass)/mass.sum()).tolist(),
            minimum_eV_atom=float(values[0]), maximum_eV_atom=float(values[-1]),
            weight_sum=float(w.sum()))
    result = dict(schema_version=VERSION, units="eV/atom", n_sites=n_sites,
        fitting_scope="TRAIN rows only; composition-specific weighted empirical mid-CDF",
        percentile_scope="Declared TRAIN-survey measure, not full-space DOS or thermal probability",
        interpolation="Linear between distinct-energy mid-CDF knots; clamp at observed extrema",
        compositions=compositions, provenance={} if provenance is None else dict(provenance))
    result["identity"] = schema_identity(result)
    return validate_reference(result)


def validate_reference(reference):
    if reference.get("schema_version") != VERSION or reference.get("units") != "eV/atom":
        raise ValueError("Unsupported continuous energy reference")
    if reference.get("identity") != schema_identity(reference):
        raise ValueError("Continuous reference hash differs from its contents")
    if not isinstance(reference.get("n_sites"), int) or reference["n_sites"] < 1:
        raise ValueError("Invalid parent size")
    if not reference.get("compositions"):
        raise ValueError("Continuous reference has no training compositions")
    for n, entry in reference["compositions"].items():
        x, p = np.asarray(entry["energy_knots_eV_atom"]), np.asarray(entry["midpoint_percentiles"])
        if (x.ndim != 1 or not len(x) or x.shape != p.shape or not np.isfinite(x).all()
                or not np.isfinite(p).all() or np.any(np.diff(x) <= 0)
                or np.any(np.diff(p) <= 0) or np.any((p <= 0) | (p >= 1))
                or not np.isfinite(entry["mean_eV_atom"]) or not np.isfinite(entry["scale_eV_atom"])
                or entry["scale_eV_atom"] <= 0 or not 0 <= int(n) <= reference["n_sites"]):
            raise ValueError("Invalid continuous TRAIN reference cell")
    return reference


def _arrays(reference, counts, values):
    n, v = np.broadcast_arrays(np.asarray(counts), np.asarray(values, dtype=float))
    if (not np.isfinite(n).all() or not np.equal(n, np.floor(n)).all()
            or not np.isfinite(v).all()):
        raise ValueError("Finite integer counts and finite requested values are required")
    if not set(map(str, n.astype(int).flat)) <= set(reference["compositions"]):
        raise ValueError("Requested composition has no TRAIN continuous reference")
    return n.astype(int), v


def percentiles(reference, counts, energies):
    n, e = _arrays(reference, counts, energies)
    result = np.empty(e.shape, dtype=float)
    for count in np.unique(n):
        cell = reference["compositions"][str(count)]
        take = n == count
        result[take] = np.interp(e[take], cell["energy_knots_eV_atom"], cell["midpoint_percentiles"])
    return result


def quantiles(reference, counts, probabilities):
    n, p = _arrays(reference, counts, probabilities)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Requested percentile must lie in [0,1]")
    result = np.empty(p.shape, dtype=float)
    for count in np.unique(n):
        cell = reference["compositions"][str(count)]
        take = n == count
        result[take] = np.interp(p[take], cell["midpoint_percentiles"], cell["energy_knots_eV_atom"])
    return result


def encode(reference, counts, energies, *, mode):
    """Encode observed/requested energy, relative to a frozen TRAIN survey."""
    if mode not in MODES:
        raise ValueError("Unknown continuous energy mode")
    n, e = _arrays(reference, counts, energies)
    result = np.zeros(n.shape+(2,), dtype=np.float32)
    result[..., 0] = n/reference["n_sites"]
    if mode == "continuous_percentile":
        result[..., 1] = 2*percentiles(reference, n, e)-1
    else:
        for count in np.unique(n):
            cell = reference["compositions"][str(count)]
            take = n == count
            result[..., 1][take] = (e[take]-cell["mean_eV_atom"])/cell["scale_eV_atom"]
    return result
