"""Encoder-only periodic SOAP augmentation for a frozen mask survey."""

import hashlib
from pathlib import Path
import string

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .graph_model import GraphOccupationEncoder


SCHEMA_VERSION = "soap-site-v1"
FEATURE_DIM = 390  # Three species, four radial functions, angular degrees zero to four.
HASH_FIELDS = ("cache_sha256", "parent_sha256", "data_sha256")


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_spec(spec):
    if (not isinstance(spec, dict) or set(spec) != {*HASH_FIELDS, "schema_version", "feature_dim"}
            or spec["schema_version"] != SCHEMA_VERSION or spec["feature_dim"] != FEATURE_DIM):
        raise ValueError("Unsupported periodic site SOAP feature specification")
    for field in HASH_FIELDS:
        value = spec[field]
        if (not isinstance(value, str) or len(value) != 64
                or any(character not in string.hexdigits.lower() for character in value)):
            raise ValueError(f"Invalid SOAP provenance digest: {field}")
    return dict(spec)


def make_soap_spec(cache_path, parent_sha256, data_sha256):
    """Record cache identity without decompressing its features."""
    return _validate_spec(dict(
        schema_version=SCHEMA_VERSION, feature_dim=FEATURE_DIM,
        cache_sha256=_sha256(cache_path), parent_sha256=parent_sha256,
        data_sha256=data_sha256,
    ))


class SOAPGraphOccupationEncoder(GraphOccupationEncoder):
    """Add each site's SOAP vector to its projected graph input.

    The cache describes complete canonical training and validation masks.
    It is attached to the encoder for posterior inference and omitted from
    checkpoints. Prior draws use only the original decoder and need no cache.
    """

    def __init__(self, graph, condition_dim, latent_dim, soap_spec):
        self.soap_spec = _validate_spec(soap_spec)
        if graph.n_sites != 24:
            raise ValueError("The SOAP pilot is bound to a 24-site parent")
        super().__init__(graph, condition_dim, latent_dim)
        # Adding this projection is equivalent to concatenating SOAP and then
        # applying a wider first linear layer. Start at the common radial
        # encoder and keep downstream initialization matched by seed.
        with torch.random.fork_rng(devices=[]):
            self.soap_projection = nn.Linear(self.soap_spec["feature_dim"], self.hidden_dim, bias=False)
            nn.init.zeros_(self.soap_projection.weight)
        self.register_buffer("_soap_powers", 1 << torch.arange(self.n_sites, dtype=torch.long), persistent=False)
        self.register_buffer("_soap_keys", None, persistent=False)
        self.register_buffer("_soap_rows", None, persistent=False)

    def bind_soap_cache(self, path, expected_occupancy=None):
        """Bind the role-filtered FP32 feature rows on the encoder's device."""
        with Path(path).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != self.soap_spec["cache_sha256"]:
                raise ValueError("SOAP cache hashes differ from checkpoint metadata")
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as archive:
                for field in ("parent_sha256", "data_sha256"):
                    scalar = archive[field]
                    if scalar.shape != () or scalar.item() != self.soap_spec[field]:
                        raise ValueError(f"SOAP cache has incompatible {field}")
                masks = archive["occupancy"]
                features = archive["features"]
        if (masks.ndim != 2 or masks.shape[1] != self.n_sites or len(masks) == 0
                or not np.all((masks == 0) | (masks == 1))):
            raise ValueError("SOAP cache needs nonempty binary masks in parent site order")
        if expected_occupancy is not None and not np.array_equal(masks, expected_occupancy):
            raise ValueError("SOAP cache masks differ from the frozen TRAIN/VAL row order")
        if (features.dtype != np.float32 or features.shape != (*masks.shape, self.soap_spec["feature_dim"])
                or not np.isfinite(features).all()):
            raise ValueError("SOAP cache needs a finite FP32 feature vector for every candidate site")
        powers = 1 << np.arange(self.n_sites, dtype=np.int64)
        keys = masks.astype(np.int64, copy=False) @ powers
        order = np.argsort(keys)
        sorted_keys = keys[order]
        if np.any(np.diff(sorted_keys) == 0):
            raise ValueError("SOAP cache contains duplicate canonical masks")
        device = self._soap_powers.device
        self._soap_keys = torch.as_tensor(sorted_keys, device=device)
        self._soap_rows = torch.as_tensor(features[order], device=device)

    def _soap_features(self, occupancy):
        if self._soap_keys is None:
            raise RuntimeError("Bind the frozen SOAP cache before encoding occupancy masks")
        binary = (occupancy == 0) | (occupancy == 1)
        keys = ((occupancy == 1).to(torch.long) * self._soap_powers).sum(dim=1)
        rows = torch.searchsorted(self._soap_keys, keys).clamp_max(len(self._soap_keys) - 1)
        if not bool(binary.all() & (self._soap_keys[rows] == keys).all()):
            raise ValueError("A binary canonical TRAIN/VAL mask is missing from the bound SOAP cache")
        return self._soap_rows[rows]

    def forward(self, occupancy, condition):
        if occupancy.ndim != 2 or occupancy.shape[1] != self.n_sites or len(condition) != len(occupancy):
            raise ValueError("SOAP graph encoder mask/condition shape differs from its parent")
        batch = len(occupancy)
        present = occupancy.new_ones((batch, len(self.numbers)))
        present[:, self.mobile_indices] = occupancy
        element = self.element_embedding(self.numbers)[None].expand(batch, -1, -1)
        site = self.is_mobile.to(dtype=occupancy.dtype)[None, :, None].expand(batch, -1, -1)
        degree = self.radial_degrees.to(dtype=occupancy.dtype)[None].expand(batch, -1, -1)
        features = torch.cat((element, site, present[:, :, None], degree), dim=-1)
        base = self.input(features)
        soap = self.soap_projection(self._soap_features(occupancy))
        h = F.silu(base.index_add(1, self.mobile_indices, soap))
        adjacency = self.radial_adjacency.to(dtype=h.dtype)
        for own, message in zip(self.self_layers, self.message_layers):
            aggregation = torch.einsum("kij,bjh->bikh", adjacency, h).flatten(-2)
            h = F.silu(own(h) + message(aggregation))
        mobile = h[:, self.mobile_indices].mean(dim=1)
        host = h[:, self.host_indices].mean(dim=1) if len(self.host_indices) else torch.zeros_like(mobile)
        pooled = self.output(torch.cat((mobile, host, condition), dim=-1))
        return self.mu(pooled), self.logvar(pooled).clamp(-12, 8)
