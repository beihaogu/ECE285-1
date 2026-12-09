"""Bounded occupancy-model fits with frozen lineage splits and train-only conditions.

This learns deletion-mask distributions, not a physical relaxation or energy
gradient. Occupancy is 1 for a present Li. Validation likelihoods with different
count constraints are not a common discovery-quality metric.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from .models import gaussian_kl, make_model
from .runtime import device_name, trusted_checkpoint
from .schedules import beta_at_update, schedule_metadata
from ..runtime import require_compute_allocation
from ..conditions import (fit_schema, load_schema, save_schema, schema_identity,
                          classify, encode_observations, condition_dimension)


HERE = Path(__file__).resolve().parent
FROZEN_PARENT_SHA256 = "ae8f8bc8d7e767165b0172b396e3c723b15e09f4b79429ac01b7c78fd4741e95"
FROZEN_DATA_SHA256 = {
    "52d4724a066a5fe26d337295fa7dfe19328ad7bc82420841477d9737cabab630",
    "d2c8fffa90628660400420fbb4d81566335578bb18fab49f20b0018d4e31a465",
    "5b7342efbb523dbee9c92c796f0ebd9aa79fdff5f0658056ed3099231e02f7b0",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_parent_binding(data_path, parent_path, embedded=None, asserted=None):
    """Legacy archives use frozen receipts; new data must name their producer parent."""
    expected = str(np.asarray(embedded).item()) if embedded is not None else None
    if asserted is not None:
        if expected is not None and expected != asserted:
            raise ValueError("Producer parent metadata and --parent-sha256 disagree")
        expected = asserted
    if expected is None and sha256(data_path) in FROZEN_DATA_SHA256:
        expected = FROZEN_PARENT_SHA256
    if expected is None:
        raise ValueError("New training arrays require parent_sha256 metadata or an explicit --parent-sha256 producer assertion; data prepare-learning writes that metadata")
    if expected != sha256(parent_path):
        raise ValueError("Training labels belong to a different parent, even if the site dimensions agree")


def canonicalize(x, inverse_permutations, batch_size=256):
    """Exact minimum vacancy code for fixed parents with at most 62 sites."""
    n_sites = x.shape[1]
    if n_sites > 62:
        raise ValueError("This canonicalization implementation supports at most 62 target sites")
    powers = 1 << torch.arange(n_sites - 1, -1, -1, device=x.device, dtype=torch.int64)
    result = torch.empty_like(x)
    codes = torch.empty(len(x), dtype=torch.int64, device=x.device)
    for start in range(0, len(x), batch_size):
        block = x[start:start + batch_size]
        vacancies = (1 - block).to(torch.int64)
        candidates = vacancies[:, inverse_permutations]
        values = (candidates * powers).sum(-1)
        minimum, witness = values.min(1)
        chosen = candidates[torch.arange(len(block), device=x.device), witness]
        result[start:start + len(block)] = 1 - chosen.to(x.dtype)
        codes[start:start + len(block)] = minimum
    return result, codes.cpu().numpy()


def selection_checkpoint_name(beta):
    """Stable filename for a validation rule; beta is dimensionless."""
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("Selection beta must be finite and nonnegative")
    return "best_validation_beta_" + format(beta, ".12g").replace(".", "p") + ".pt"


def encode_train_val_conditions(schema, n_target, energy_eV_atom, splits, mode, continuous_reference=None):
    """Encode only TRAIN/VAL labels; all other condition rows stay inert zeros.

    The current compressed NPZ format still decompresses the complete energy
    member. This function must not validate, classify, or encode held-out
    energy values; their positions are never indexed by the training loop.
    """
    counts = np.asarray(n_target)
    energy = np.asarray(energy_eV_atom)
    roles = np.asarray(splits).astype(str)
    if counts.ndim != 1 or energy.shape != counts.shape or roles.shape != counts.shape:
        raise ValueError("Counts, energies and roles must be matching vectors")
    active = np.flatnonzero(np.isin(roles, ["train", "val"]))
    if not np.isfinite(energy[active]).all():
        raise ValueError("TRAIN/VAL energies must be finite")
    conditions = np.zeros((len(counts), condition_dimension(mode)), dtype=np.float32)
    observed = np.full(len(counts), "", dtype="<U6")
    if mode in {"continuous_energy", "continuous_percentile"}:
        from ..continuous_energy import encode
        if continuous_reference is None:
            raise ValueError("Continuous energy encoding requires an explicit TRAIN reference")
        conditions[active] = encode(continuous_reference, counts[active], energy[active], mode=mode)
    else:
        conditions[active] = encode_observations(schema, counts[active], energy[active], mode=mode)
    observed[active] = classify(schema, counts[active], energy[active])
    return conditions, observed, active


def encode_train_val_descriptors(schema, n_target, observed_bins, values, active):
    """Append descriptor conditions only for already selected TRAIN/VAL rows."""
    from .. import descriptor as descriptor_module
    extra = np.zeros((len(n_target), 2), dtype=np.float32)
    extra[active] = descriptor_module.encode_observations(
        schema, np.asarray(n_target)[active], np.asarray(observed_bins)[active], np.asarray(values)[active])
    return extra


def latent_statistics(mu, logvar, weights=None, cutoffs=(0.001, 0.01, 0.1)):
    """Weighted VAL latent summaries, not a diagnosis of useful generation.

    KL is in nats and summed over latent coordinates. Active-component counts
    use Var_config(mu_j)>cutoff; the three dimensionless cutoffs are provisional
    descriptive thresholds, reported together rather than presented as a law.
    """
    if mu.shape != logvar.shape or mu.ndim != 2 or len(mu) == 0:
        raise ValueError("Latent summaries need matching nonempty (rows, dimensions) tensors")
    if weights is None:
        weights = mu.new_ones(len(mu))
    if weights.shape != (len(mu),) or not bool((weights > 0).all()):
        raise ValueError("Latent summary weights must be positive per-row values")
    ww = weights / weights.sum()
    mean = (ww[:, None] * mu).sum(0)
    variance = (ww[:, None] * (mu - mean).square()).sum(0)
    kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
    mean_kl = (ww[:, None] * kl).sum(0)
    return dict(rows=len(mu), latent_dim=mu.shape[1],
        total_KL_nats=float(mean_kl.sum()),
        mean_KL_nats_per_dimension=float(mean_kl.mean()) if mu.shape[1] else 0.,
        KL_nats_by_dimension=mean_kl.detach().cpu().tolist(),
        posterior_mean_by_dimension=mean.detach().cpu().tolist(),
        posterior_mean_variance_by_dimension=variance.detach().cpu().tolist(),
        posterior_variance_mean_by_dimension=(ww[:, None] * logvar.exp()).sum(0).detach().cpu().tolist(),
        active_definition="Weighted variance across validation configurations of posterior mean strictly exceeds cutoff",
        active_components_by_cutoff={str(t): int((variance > t).sum()) for t in cutoffs},
        active_cutoff_scope="Dimensionless provisional descriptive sensitivity; no physical convergence or useful-latent guarantee")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--parent-sha256", help="Producer assertion for new archives lacking embedded parent identity")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kind", choices=["dense_bce", "dense_count", "ar_cvae", "ar_baseline"],
                        default="ar_cvae")
    parser.add_argument("--condition-mode", choices=["energy", "composition", "multibin", "continuous_energy", "continuous_percentile"], default="energy")
    parser.add_argument("--continuous-energy-reference-in", type=Path,
                        help="Frozen TRAIN-only continuous energy normalization/CDF for a declared survey")
    parser.add_argument("--latent-dim", type=int, default=8,
                        help="CVAE latent dimension; --kind ar_baseline always has no latent variables")
    parser.add_argument("--encoder", choices=["dense", "graph"], default="dense")
    parser.add_argument("--encoder-vacancy-pair-feature", action="store_true", help="Append TRAIN-standardized invariant Cvv to graph pooling before z; no decoder bypass")
    parser.add_argument("--graph-context", action="store_true",
                        help="Append causal physical-neighbor features to each AR decoder step")
    parser.add_argument("--context-association", choices=["physical", "fixed_nonphysical"], default="physical")
    parser.add_argument("--context-scramble-seed", type=int, default=20261108,
                        help="Freeze one label-independent non-symmetry site association; used only for fixed_nonphysical")
    parser.add_argument("--context-kernel-mode", choices=["legacy", "radial_shells",
                        "angle_hist", "angular_smooth", "directional_l1_l2",
                        "redundant_6", "redundant_6_learned", "redundant_16"], default="legacy")
    parser.add_argument("--context-shell-tolerance-A",type=float,default=1e-5,
                        help="Provisional numerical distance-shell grouping in angstrom, not a physical interaction criterion")
    parser.add_argument("--remaining-count-features",action="store_true",
                        help="Add r_i/N and L_i/N from supplied target count and assigned prefix only")
    parser.add_argument("--hidden-dim", type=int, default=64, help="AR decoder hidden width; posterior widths remain unchanged")
    parser.add_argument("--graph-cutoff-A", type=float, default=5.0,
                        help="Periodic parent-neighbor construction cutoff in angstrom")
    parser.add_argument("--condition-schema-in", type=Path,
                        help="Frozen train-fitted energy partition; do not refit its edges")
    parser.add_argument("--descriptor-schema-in", type=Path,
                        help="Frozen train-fitted descriptor partition with explicit joint energy support")
    parser.add_argument("--descriptor-values", type=Path,
                        help="NPZ structure_ids and descriptor_values; append descriptor low/high one-hot conditions")
    parser.add_argument("--schema-quantiles", type=float, nargs=2, default=[0.2, 0.8])
    parser.add_argument("--teacher", default="uma", help="Declared label teacher; recorded with pinned head/checkpoint identity")
    parser.add_argument("--teacher-head", help="Explicit label head; default omat for UMA, omat_pbe for MACE")
    parser.add_argument("--geometry-protocol", default="pristine-derived deletion; unrelaxed")
    parser.add_argument("--energy-target", choices=["deletion", "endpoint"], default="deletion")
    parser.add_argument("--label-energy-protocol", help="Geometry/inference definition of the training energy labels")
    parser.add_argument("--proposal-geometry-protocol", help="Geometry actually generated from the mask; never inferred to be relaxed from the label target")
    parser.add_argument("--label-inference-receipt", type=Path, help="Authoritative teacher/precision receipt, linked without changing a historical frozen schema")
    parser.add_argument("--orientation", choices=["canonical", "augment"], default="canonical")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--counts", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--beta-final", type=float, default=0.1)
    parser.add_argument("--local-decoder", action="store_true",
                        help="Reset the GRU at each site; use physical shell context and optional remaining count")
    parser.add_argument("--coarse-layer-decoder", action="store_true",
                        help="Sample per-layer Li counts, then sites conditional on the generated counts")
    parser.add_argument("--soap-cache", type=Path,
                        help="Frozen row-aligned SOAP features for a canonical graph CVAE encoder")
    parser.add_argument("--conditional-prior", action="store_true",
                        help="Learn a diagonal Gaussian prior with affine condition-dependent moments")
    parser.add_argument("--layer-order-reference-in", type=Path,
                        help="Use the frozen TRAIN reference for the explicit layer-order request coordinate")
    parser.add_argument("--snapshot-update", type=int, action="append", default=[],
                        help="Save model weights at this exact epoch-boundary optimizer update")
    parser.add_argument("--free-nats", type=float, default=0.0,
                        help="Optional per-dimension weighted minibatch KL floor in nats")
    parser.add_argument("--beta-warmup", type=int, default=20)
    parser.add_argument("--beta-schedule", choices=["legacy_epoch", "reference_updates", "cyclic_updates"], default="legacy_epoch")
    parser.add_argument("--beta-reference-updates-per-epoch", type=int, default=79,
                        help="Reference exposure block, fixed across dataset sizes for reference_updates")
    parser.add_argument("--beta-cycle-updates",type=int,default=2000,
                        help="Cyclic schedule period; repeats the same reference-block warmup, including its nonzero first beta")
    parser.add_argument("--validation-beta", type=float, default=1.,
                        help="Checkpoint selection uses reconstruction plus this times KL; historical fits used 1")
    parser.add_argument("--selection-betas", type=float, nargs="+", default=[1., .1],
                        help="Save independent best checkpoints for these validation rules on one training trajectory")
    parser.add_argument("--max-updates", type=int, default=None,
                        help="Optional exact optimizer-update budget for controlled ablations")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--minimum-epochs", type=int, default=20)
    parser.add_argument("--max-seconds", type=float, default=900)
    parser.add_argument("--validation-samples", type=int, default=2)
    parser.add_argument("--class-balance", action="store_true")
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--allow-rebinned-warm-start", action="store_true",
                        help="Explicit same-mode reuse after TRAIN condition relabelling; continuous updates require a bound label-update receipt")
    parser.add_argument("--condition-update-receipt", type=Path,
                        help="Explicit old/new checkpoint, data, label-inference and condition identities for fixed-mask MLIP relabelling")
    parser.add_argument("--latent-physical-weight", type=float, default=0.,
                        help="Optional dimensionless weight on TRAIN-only standardized vacancy-pair auxiliary MSE; excluded from checkpoint selection")
    parser.add_argument("--latent-physical-mode", choices=["latent", "condition", "shuffled"], default="latent",
                        help="Auxiliary predictor uses posterior z+c, c only, or z+c with within-cell TRAIN target shuffling")
    parser.add_argument("--latent-physical-input", choices=["sampled", "mean"], default="sampled",
                        help="Train the auxiliary head from sampled posterior z or posterior mean; reconstruction still uses sampled z")
    parser.add_argument("--latent-direct-physical-weight", type=float, default=0.,
                        help="Weight of analytic E[(z0-y)^2] for TRAIN-standardized vacancy-pair target; no learned readout")
    parser.add_argument("--latent-direct-physical-mode", choices=["genuine", "shuffled"], default="genuine")
    parser.add_argument("--physical-condition", action="store_true",
                        help="Append the same continuous TRAIN-standardized vacancy-pair target as an explicit input control")
    parser.add_argument("--physical-condition-mode", choices=["genuine", "shuffled"], default="genuine")
    parser.add_argument('--physical-reference-in',type=Path,
                        help='Immutable initial G-TRAIN physical means/scales, reused across warm starts')
    parser.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args(argv)


def main(argv=None):
    a = arguments(argv)
    require_compute_allocation()
    a.device = device_name(a.device)
    gpu_visibility_witness = None
    if a.device == 'cuda':
        props = torch.cuda.get_device_properties(0)
        gpu_visibility_witness = dict(visible_devices=torch.cuda.device_count(),
            uuid=str(getattr(props, 'uuid', 'unavailable')), name=props.name,
            SLURM_JOB_ID=os.environ.get('SLURM_JOB_ID'), SLURM_STEP_ID=os.environ.get('SLURM_STEP_ID'),
            SLURM_STEP_GPUS=os.environ.get('SLURM_STEP_GPUS'),
            CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'))
        print('GPU_VISIBILITY_WITNESS '+json.dumps(gpu_visibility_witness),flush=True)
        if os.environ.get('SLURM_STEP_ID') is not None and gpu_visibility_witness['visible_devices'] != 1:
            raise RuntimeError('Single-GPU Slurm fits require exactly one visible CUDA device; request one GPU per task with scheduler binding')
    assert a.epochs > 0 and a.batch_size > 0 and a.validation_samples > 0
    assert a.beta_final >= 0 and a.beta_warmup > 0 and a.max_seconds > 0
    assert a.patience > 0 and a.minimum_epochs > 0
    assert a.validation_beta >= 0
    if a.conditional_prior and (a.kind != "ar_cvae" or a.free_nats or a.latent_physical_weight):
        raise ValueError("Conditional prior requires AR CVAE without fixed-prior free nats or auxiliary loss")
    if a.layer_order_reference_in and (a.condition_mode != "continuous_percentile" or a.orientation != "canonical"):
        raise ValueError("Explicit layer order requires canonical continuous-percentile training")
    if any(u < 1 or (a.max_updates and u > a.max_updates) for u in a.snapshot_update):
        raise ValueError("Snapshot requests must be positive and within the update cap")
    if not math.isfinite(a.free_nats) or a.free_nats < 0 or (a.free_nats and a.kind == "ar_baseline"):
        raise ValueError("Free nats require a latent model and a finite nonnegative floor")
    if a.soap_cache is not None and (a.orientation != "canonical" or a.warm_start):
        raise ValueError("SOAP needs canonical inputs and a fresh fit in this ablation")
    if a.coarse_layer_decoder and a.warm_start:
        raise ValueError("Train the new decoder from a fresh initialization")
    if a.condition_mode.startswith("continuous_") and a.class_balance:
        raise ValueError("Discrete class balancing is not defined for a continuous energy target")
    if a.continuous_energy_reference_in and not a.condition_mode.startswith("continuous_"):
        raise ValueError("A continuous reference needs a continuous energy condition mode")
    if a.condition_update_receipt and not (a.warm_start and a.allow_rebinned_warm_start):
        raise ValueError('A condition-update receipt requires explicit rebinned warm start')
    if not math.isfinite(a.latent_physical_weight) or a.latent_physical_weight < 0:
        raise ValueError("Physical auxiliary weight must be finite and nonnegative")
    if not math.isfinite(a.latent_direct_physical_weight) or a.latent_direct_physical_weight < 0:
        raise ValueError("Direct coordinate weight must be finite and nonnegative")
    if a.latent_direct_physical_weight > 0 and (a.kind == "ar_baseline" or a.latent_dim < 1):
        raise ValueError("A direct coordinate anchor requires a latent model")
    if a.latent_direct_physical_weight > 0 and (a.latent_physical_weight > 0 or a.physical_condition):
        raise ValueError("Compare direct anchors, learned heads, and explicit conditioning separately")
    if a.encoder_vacancy_pair_feature and (a.encoder != "graph" or a.kind == "ar_baseline" or a.condition_mode != "multibin" or a.physical_condition or a.descriptor_values is not None):
        raise ValueError("Encoder pair features require a separate graph CVAE with base multibin conditions")
    if a.physical_condition and (a.latent_physical_weight > 0 or a.descriptor_values is not None):
        raise ValueError("The continuous physical-condition control is separate from other descriptor mechanisms")
    if (a.physical_condition or a.latent_direct_physical_weight > 0) and a.condition_mode != "multibin":
        raise ValueError("Direct physical mechanisms use explicit composition-by-energy-bin references")
    if a.physical_reference_in is not None and not (a.physical_condition or a.latent_direct_physical_weight>0 or a.encoder_vacancy_pair_feature):
        raise ValueError('An external physical reference requires an explicit physical mechanism')
    if a.latent_physical_weight > 0 and a.kind == "ar_baseline" and a.latent_physical_mode != "condition":
        raise ValueError("A no-latent AR supports only condition-only physical auxiliary control")
    if a.hidden_dim < 1 or (a.hidden_dim != 64 and a.kind.startswith("dense")):
        raise ValueError("A positive hidden width is supported for the AR decoder; dense decoder widths are fixed")
    if a.context_association != "physical" and not a.graph_context:
        raise ValueError("Nonphysical associations require --graph-context")
    if a.context_kernel_mode!="legacy" and not a.graph_context:raise ValueError("Radial-shell features require --graph-context")
    new_context_modes = {"angle_hist", "angular_smooth", "directional_l1_l2",
                         "redundant_6", "redundant_6_learned", "redundant_16"}
    if a.context_kernel_mode in new_context_modes and a.context_association != "physical":
        raise ValueError("Angular and redundant contexts require an explicitly physical parent association")
    if not math.isfinite(a.context_shell_tolerance_A) or a.context_shell_tolerance_A<=0:raise ValueError("Shell tolerance must be positive finite angstrom")
    schedule = schedule_metadata(a.beta_schedule, a.beta_final, a.beta_warmup, a.beta_reference_updates_per_epoch,a.beta_cycle_updates)
    label_protocol = a.label_energy_protocol or a.geometry_protocol
    proposal_protocol = (a.proposal_geometry_protocol or
        (a.geometry_protocol if a.energy_target == "deletion" else "pristine-derived deletion; unrelaxed; exact canonical parent coordinates"))
    label_inference = None if a.label_inference_receipt is None else dict(path=str(a.label_inference_receipt.resolve()), sha256=sha256(a.label_inference_receipt))
    if label_inference is not None:
        inference_body = json.loads(a.label_inference_receipt.read_text())
        model_identity = inference_body.get('model_sha256', inference_body.get('checkpoint_sha256'))
        if model_identity is not None:
            label_inference['model_checkpoint_sha256'] = model_identity
    if a.kind != "ar_baseline" and a.latent_dim < 1:
        raise ValueError("A CVAE needs latent_dim>=1; use --kind ar_baseline for the no-latent AR control")
    if a.kind == "ar_baseline" and a.encoder != "dense":
        raise ValueError("The no-latent AR control has no graph encoder")
    if not math.isfinite(a.graph_cutoff_A) or a.graph_cutoff_A <= 0:
        raise ValueError("Graph cutoff must be finite and positive angstrom")
    selection_betas = sorted(set([a.validation_beta] + a.selection_betas), reverse=True)
    for selection_beta in selection_betas:
        selection_checkpoint_name(selection_beta)
    assert a.max_updates is None or a.max_updates > 0
    a.output_dir.mkdir(parents=True, exist_ok=False)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.cuda.manual_seed_all(a.seed)
    with np.load(a.data, allow_pickle=False) as archive:
        verify_parent_binding(a.data, a.parent,
                              archive["parent_sha256"] if "parent_sha256" in archive else None,
                              a.parent_sha256)
        required = ["occupancy", "energy_eV_atom", "split", "weight", "structure_ids"]
        d = {key: archive[key] for key in required}
        d["n_Li"] = archive["n_target"] if "n_target" in archive else archive["n_Li"]
        pool_lineage={k:str(np.asarray(archive[k]).item()) for k in
            ['generator_pool_protocol_sha256','generator_pool_query_protocol_sha256'] if k in archive}
    lengths = {len(value) for value in d.values()}
    assert len(lengths) == 1
    n_sites = d["occupancy"].shape[1]
    assert 1 <= n_sites <= 62, "Current bit-code canonicalization supports 1..62 target sites"
    if a.counts is None:
        a.counts = sorted(set(d["n_Li"].astype(int).tolist()))
    assert all(0 <= n <= n_sites for n in a.counts)
    keep = np.isin(d["n_Li"], a.counts)
    d = {key: value[keep] for key, value in d.items()}
    assert d["occupancy"].shape == (len(d["n_Li"]), n_sites)
    assert np.isin(d["occupancy"], [0, 1]).all()
    assert np.array_equal(d["occupancy"].sum(1), d["n_Li"])
    assert np.isfinite(d["weight"]).all() and (d["weight"] > 0).all()
    assert len(set(d["structure_ids"].tolist())) == len(d["structure_ids"])
    splits = d["split"].astype(str)
    train = np.flatnonzero(splits == "train")
    val = np.flatnonzero(splits == "val")
    test = np.flatnonzero(splits == "test")
    assert len(train) > 0 and len(val) > 0
    with np.load(a.parent, allow_pickle=False) as archive:
        perms = archive["permutations"]
        parent_arrays = {key: archive[key] for key in archive.files}
    assert perms.ndim == 2 and perms.shape[1] == n_sites
    assert np.array_equal(np.sort(perms, axis=1), np.tile(np.arange(n_sites), (len(perms), 1)))
    inv = torch.as_tensor(np.argsort(perms, axis=1), device=a.device)
    x = torch.as_tensor(d["occupancy"], dtype=torch.float32, device=a.device)
    x, codes = canonicalize(x, inv)
    seen = {}
    for code, split in zip(codes.tolist(), splits.tolist()):
        if code in seen:
            assert seen[code] == split, "A canonical vacancy orbit crosses protected splits"
        seen[code] = split
    assert len(seen) == len(codes), "Input must contain one row per canonical vacancy orbit"
    from .label_lineage import mask_role_identity, mask_role_index, index_file
    canonical_mask_roles_sha256 = mask_role_identity(d['structure_ids'],x.cpu().numpy(),splits)
    canonical_mask_role_index = index_file(a.output_dir/'canonical_mask_roles.json',
        mask_role_index(d['structure_ids'],x.cpu().numpy(),splits))
    split_hash = hashlib.sha256("\n".join(f"{sid}\t{split}" for sid, split in
                                         zip(d["structure_ids"].tolist(), splits.tolist())).encode()).hexdigest()
    from ..mlip.registry import MODELS
    teacher_spec = MODELS.get(a.teacher, {})
    teacher_head = a.teacher_head or teacher_spec.get("head", "user-declared")
    provenance = dict(teacher=a.teacher, teacher_head=teacher_head,
        teacher_checkpoint_name=teacher_spec.get("name", "user-declared"),
        teacher_checkpoint_hashes=teacher_spec.get("files", {}),
        geometry_protocol=label_protocol, energy_target=a.energy_target,
        authoritative_inference_receipt=label_inference, parent_sha256=sha256(a.parent),
        data_sha256=sha256(a.data), split_sha256=split_hash,
        training_ids_sha256=hashlib.sha256("\n".join(d["structure_ids"][train].tolist()).encode()).hexdigest())
    if a.condition_schema_in:
        schema = load_schema(a.condition_schema_in)
        if schema["n_sites"] != n_sites:
            raise ValueError("Frozen condition schema and parent dimensions differ")
        for key in ["parent_sha256", "teacher", "teacher_head", "geometry_protocol"]:
            old = schema.get("provenance", {}).get(key)
            if old is not None and old != provenance[key]:
                raise ValueError(f"Frozen condition schema has incompatible {key}")
    else:
        schema = fit_schema(d["n_Li"][train], d["energy_eV_atom"][train], splits[train], n_sites=n_sites,
                            quantiles=tuple(a.schema_quantiles), provenance=provenance)
    save_schema(schema, a.output_dir / "condition_schema.json")
    continuous_reference = None
    if a.condition_mode.startswith("continuous_"):
        from ..continuous_energy import fit_reference, validate_reference
        if a.continuous_energy_reference_in:
            continuous_reference = validate_reference(json.loads(a.continuous_energy_reference_in.read_text()))
            if continuous_reference['n_sites'] != n_sites:
                raise ValueError("Continuous reference and parent dimensions differ")
            old_parent = continuous_reference.get('provenance', {}).get('parent_sha256')
            if old_parent is not None and old_parent != sha256(a.parent):
                raise ValueError("Continuous reference belongs to a different parent")
        else:
            continuous_reference = fit_reference(d['n_Li'], d['energy_eV_atom'], splits,
                n_sites=n_sites, weights=d['weight'], provenance=provenance)
        (a.output_dir/'continuous_energy_reference.json').write_text(json.dumps(continuous_reference, indent=2)+'\n')
    conditions, observed_bins, active = encode_train_val_conditions(
        schema, d["n_Li"], d["energy_eV_atom"], splits, a.condition_mode, continuous_reference)
    descriptor_schema = None
    descriptor_values = None
    if a.descriptor_schema_in is not None and a.descriptor_values is None:
        raise ValueError("A descriptor schema requires aligned --descriptor-values")
    if a.descriptor_values is not None:
        if a.condition_mode != "multibin":
            raise ValueError("The descriptor pilot extends multibin energy conditions explicitly")
        from .. import descriptor as descriptor_module
        with np.load(a.descriptor_values, allow_pickle=False) as archive:
            ids = archive["structure_ids"].astype(str)
            values = archive["descriptor_values"].astype(float)
            descriptor_provenance = {key: str(np.asarray(archive[key]).item())
                for key in ["parent_sha256", "parent_hash", "graph_hash"] if key in archive}
        if descriptor_provenance.get("parent_sha256", sha256(a.parent)) != sha256(a.parent):
            raise ValueError("Descriptor labels belong to a different parent source")
        if ids.ndim != 1 or values.shape != ids.shape or len(set(ids.tolist())) != len(ids):
            raise ValueError("Descriptor values need unique structure_ids and one scalar per row")
        lookup = dict(zip(ids.tolist(), values.tolist()))
        try:
            descriptor_values = np.full(len(d["structure_ids"]), np.nan, dtype=float)
            descriptor_values[active] = [lookup[str(s)] for s in d["structure_ids"][active]]
        except KeyError as failure:
            raise ValueError("Descriptor labels do not cover every retained TRAIN/VAL identity") from failure
        if not np.isfinite(descriptor_values[active]).all():
            raise ValueError("TRAIN/VAL descriptor observations must be finite")
        descriptor_schema = (descriptor_module.load_schema(a.descriptor_schema_in)
            if a.descriptor_schema_in is not None else
            descriptor_module.fit_descriptor_schema(descriptor_values[train], d["n_Li"][train], observed_bins[train], splits[train],
                parent_hash=descriptor_provenance.get("parent_hash"), graph_hash=descriptor_provenance.get("graph_hash")))
        for key in ["parent_hash", "graph_hash"]:
            expected = descriptor_schema.get("provenance", {}).get(key)
            if expected is not None and descriptor_provenance.get(key) != expected:
                raise ValueError("Descriptor observations and fitted schema have different " + key)
        descriptor_module.save_schema(descriptor_schema, a.output_dir / "descriptor_schema.json")
        extra = encode_train_val_descriptors(descriptor_schema, d["n_Li"], observed_bins, descriptor_values, active)
        conditions = np.concatenate((conditions, extra), axis=-1)
    unsupported_observations = {split: sum(
        label not in schema["compositions"][str(int(n))]["supported_bins"]
        for n, label, actual in zip(d["n_Li"][active], observed_bins[active], splits[active]) if actual == split)
        for split in ("train", "val")}
    statistics = {}
    weights = d["weight"].astype(np.float64).copy()
    for n in sorted(set(d["n_Li"].tolist())):
        ids = train[d["n_Li"][train] == n]
        assert len(ids) > 0, "Each requested composition needs training reference energies"
        values = d["energy_eV_atom"][ids]
        q20 = float(np.sort(values)[math.ceil(0.2 * len(values)) - 1])
        low = observed_bins == "low"
        low_weight_fraction = float(weights[ids[low[ids]]].sum() / weights[ids].sum())
        classes = observed_bins if a.condition_mode == "multibin" else np.where(low, "low", "rest")
        class_fractions = {label: float(weights[ids[classes[ids] == label]].sum() / weights[ids].sum())
                           for label in sorted(set(classes[ids].tolist()))}
        statistics[int(n)] = dict(train_rows=len(ids), q20_eV_atom=q20,
            low_threshold_eV_atom=schema["compositions"][str(int(n))]["edges_eV_atom"][0],
            low_fraction_train=float(low[ids].mean()), low_weight_fraction_train=low_weight_fraction,
            class_weight_fractions=class_fractions,
            bin_counts_train={label: int(np.sum(observed_bins[ids] == label)) for label in ["low", "middle", "high"]})
        if a.class_balance:
            for label, fraction in class_fractions.items():
                weights[ids[classes[ids] == label]] /= len(class_fractions) * fraction
    weights /= weights[train].mean()
    w = torch.as_tensor(weights, dtype=torch.float32, device=a.device)
    train_t = torch.as_tensor(train, device=a.device)
    val_t = torch.as_tensor(val, device=a.device)
    graph_data = None
    context_spec = None
    if (a.encoder == "graph" or a.graph_context or a.latent_physical_weight > 0
            or a.latent_direct_physical_weight > 0 or a.physical_condition):
        from ..parent_spec import ParentSpec
        from ..graph import build_periodic_graph
        parent_spec = ParentSpec.from_legacy(parent_arrays, source_sha256=sha256(a.parent))
        graph_data = build_periodic_graph(parent_spec, cutoff_A=a.graph_cutoff_A).to_dict()
        if a.graph_context and a.context_association == "fixed_nonphysical":
            from ..graph import PeriodicGraph, fixed_nonphysical_context_spec
            context_spec = fixed_nonphysical_context_spec(PeriodicGraph.from_dict(graph_data), a.context_scramble_seed,a.context_kernel_mode,a.context_shell_tolerance_A)
        elif a.graph_context and a.context_kernel_mode in new_context_modes:
            # Avoid constructing the trainable directional context twice: a
            # throwaway initializer would advance the fit's random stream.
            context_spec = {
                "version": {"angle_hist": "causal-angular-hist-v1",
                            "angular_smooth": "causal-angular-smooth-v1",
                            "directional_l1_l2": "causal-directional-v1",
                            "redundant_6": "causal-redundant-radial-v1",
                            "redundant_6_learned": "causal-redundant-radial-v1",
                            "redundant_16": "causal-redundant-radial-v1"}[a.context_kernel_mode],
                "kernel_mode": ("redundant_radial" if a.context_kernel_mode.startswith("redundant_")
                                else a.context_kernel_mode),
                "association": "physical", "shell_tolerance_A": a.context_shell_tolerance_A,
            }
            if a.context_kernel_mode.startswith("redundant_"):
                context_spec["extra_features"] = int(a.context_kernel_mode.split("_")[1])
                context_spec["learned_mix"] = a.context_kernel_mode.endswith("_learned")
        elif a.graph_context and a.context_kernel_mode!="legacy":
            from ..graph import PeriodicGraph,CausalGraphContext
            context_spec=CausalGraphContext(PeriodicGraph.from_dict(graph_data),kernel_mode=a.context_kernel_mode,shell_tolerance_A=a.context_shell_tolerance_A).to_spec()
    direct_target = direct_genuine = direct_metadata = physical_condition_metadata = encoder_physical_spec = None
    if a.latent_direct_physical_weight > 0 or a.physical_condition or a.encoder_vacancy_pair_feature:
        from ..graph import PeriodicGraph
        from .physical_auxiliary import prepare_targets
        requested_mode = a.physical_condition_mode if a.physical_condition else a.latent_direct_physical_mode
        physical_reference=None
        if a.physical_reference_in is not None:
            physical_reference=json.loads(a.physical_reference_in.read_text())
        raw_target, genuine, target, target_metadata = prepare_targets(
            d["occupancy"], d["n_Li"], observed_bins, splits,
            PeriodicGraph.from_dict(graph_data),
            mode="shuffled" if requested_mode == "shuffled" else "latent",
            seed=a.seed + 65537, shell_tolerance_A=a.context_shell_tolerance_A,
            reference=physical_reference)
        target_metadata.update(schema_version="continuous-vacancy-pair-v1", mode=requested_mode,
            target_units="Dimensionless Cvv standardized with TRAIN within-condition mean/std",
            target_scope="Only TRAIN/VAL masks processed; TEST is inert zero and excluded",
            source_sha256=sha256(HERE / "physical_auxiliary.py"))
        if a.physical_condition:
            conditions = np.column_stack((conditions, target))
            physical_condition_metadata = {**target_metadata,
                "condition_input": "Last condition coordinate is standardized actual Cvv; explicit raw Cvv request required at generation"}
        elif a.latent_direct_physical_weight > 0:
            direct_target = torch.as_tensor(target, device=a.device)
            direct_genuine = torch.as_tensor(genuine, device=a.device)
            direct_metadata = {**target_metadata, "weight": a.latent_direct_physical_weight,
                "coordinate": 0, "readout_parameters": 0,
                "objective": "reconstruction + beta*KL + lambda*((mu0-y)^2+exp(logvar0)); augmented objective, not a pure ELBO",
                "isolated_optimum": "Ignoring reconstruction/shared parameters: mu0=2lambda*y/(beta+2lambda), sigma0^2=beta/(beta+2lambda); not guaranteed fitted values"}
        if a.encoder_vacancy_pair_feature:
            encoder_physical_spec = {**target_metadata, "schema_version": "encoder-vacancy-pair-v1",
                "meaning": "Handcrafted invariant input at graph pooling before Gaussian bottleneck; no direct decoder access"}
        np.savez_compressed(a.output_dir / "direct_physical_targets.npz",
            structure_ids=d["structure_ids"][active], split=splits[active],
            raw_vacancy_pair_fraction=raw_target[active],
            genuine_standardized_target=genuine[active],
            training_standardized_target=target[active])
        if physical_reference is not None:
            drift={}
            for count,label in sorted({(int(d['n_Li'][i]),str(observed_bins[i])) for i in train}):
                members=train[(d['n_Li'][train]==count)&(observed_bins[train]==label)]
                values=raw_target[members]
                drift[f'{count}:{label}']=dict(current_train_rows=len(members),current_mean=float(values.mean()),
                    current_std=float(values.std()),current_minimum=float(values.min()),current_maximum=float(values.max()))
            (a.output_dir/'physical_reference_diagnostics.json').write_text(json.dumps(drift,indent=2)+'\n')
    layer_reference = None
    if a.layer_order_reference_in is not None:
        from .explicit_layer_condition import augment, ordering, order_kernel, validate_reference
        layer_reference = validate_reference(json.loads(a.layer_order_reference_in.read_text()))
        if layer_reference["parent_sha256"] != sha256(a.parent):
            raise ValueError("Layer-order reference belongs to a different parent")
        expanded = np.zeros((len(conditions), conditions.shape[1] + 1), dtype=np.float32)
        power = ordering(d["occupancy"][active], order_kernel(a.parent))
        expanded[active] = augment(layer_reference, conditions[active], power)
        conditions = expanded
    batches_per_epoch = math.ceil(len(train) / a.batch_size)
    if any(u % batches_per_epoch for u in a.snapshot_update):
        raise ValueError("Snapshot requests must fall at an epoch boundary")
    soap_spec = None
    if a.soap_cache is not None:
        if set(splits) != {"train", "val"}:
            raise ValueError("The ablation accepts only a frozen TRAIN/VAL SOAP cache")
        from .soap_graph_encoder import make_soap_spec
        soap_spec = make_soap_spec(a.soap_cache, sha256(a.parent), sha256(a.data))
    c = torch.as_tensor(conditions, dtype=torch.float32, device=a.device)
    model = make_model(a.kind, n_sites=n_sites, cond_dim=conditions.shape[1],
                       latent_dim=a.latent_dim, encoder_kind=a.encoder,
                       graph_data=graph_data, graph_context=a.graph_context,
                       hidden_dim=a.hidden_dim, context_spec=context_spec,remaining_count_features=a.remaining_count_features, encoder_physical_spec=encoder_physical_spec, local_decoder=a.local_decoder,
                       coarse_layer_decoder=a.coarse_layer_decoder, soap_spec=soap_spec,
                       conditional_prior=a.conditional_prior).to(a.device)
    if soap_spec is not None:
        with np.load(a.data, allow_pickle=False) as source:
            model.encoder.bind_soap_cache(a.soap_cache, expected_occupancy=source["occupancy"])
    if getattr(model, "graph_context", None) is not None:
        observed_spec = model.graph_context.to_spec()
        context_spec = {**observed_spec, **({"scramble_seed": a.context_scramble_seed} if a.context_association != "physical" else {})}
    rebinned_warm_start = None
    label_update_lineage = None
    if a.allow_rebinned_warm_start and not a.warm_start:
        raise ValueError("--allow-rebinned-warm-start requires --warm-start")
    if a.warm_start:
        checkpoint = trusted_checkpoint(a.warm_start, a.device)
        prior_cfg = checkpoint.get("configuration", {})
        if prior_cfg.get("condition_dim", model.condition_dim) != model.condition_dim:
            raise ValueError("Warm-start condition dimensions differ; binary weights cannot silently become multibin weights")
        if prior_cfg.get("latent_dim", 8) != model.latent_dim:
            raise ValueError("Warm-start latent dimensions differ")
        if prior_cfg.get("n_sites", 48) != n_sites:
            raise ValueError("Warm-start parent site dimensions differ")
        if prior_cfg.get("encoder_kind", "dense") != a.encoder or prior_cfg.get("graph_context", False) != a.graph_context:
            raise ValueError("Warm-start graph architecture differs")
        if prior_cfg.get("local_decoder", False) != a.local_decoder:
            raise ValueError("Warm-start decoder locality differs")
        if prior_cfg.get("hidden_dim", 64) != a.hidden_dim:
            raise ValueError("Warm-start decoder hidden width differs")
        if prior_cfg.get("remaining_count_features",False)!=a.remaining_count_features:
            raise ValueError("Warm-start remaining-count features differ")
        if prior_cfg.get("encoder_physical_spec") != encoder_physical_spec:
            raise ValueError("Warm-start physical encoder specification differs")
        if a.physical_reference_in is not None:
            for key,expected in [('direct_physical_anchor',direct_metadata),('continuous_physical_condition',physical_condition_metadata)]:
                if prior_cfg.get(key)!=expected:raise ValueError('Warm-start frozen physical reference differs: '+key)
        old_context = prior_cfg.get("decoder_context_spec") or {"association": "physical"}
        if old_context.get("association", "physical") != a.context_association or old_context.get("site_permutation") != (context_spec or {}).get("site_permutation"):
            raise ValueError("Warm-start decoder-neighborhood association differs")
        if old_context.get("kernel_mode","legacy")!=(context_spec or {}).get("kernel_mode", "legacy"):
            raise ValueError("Warm-start decoder context features differ")
        if old_context.get("version", "causal-context-v1") != (context_spec or {}).get("version", "causal-context-v1"):
            raise ValueError("Warm-start decoder context version differs")
        if prior_cfg.get("energy_target", "deletion") != a.energy_target:
            raise ValueError("Warm-start label targets differ")
        prior_schema_id = prior_cfg.get("condition_schema_id")
        if a.allow_rebinned_warm_start:
            if (a.condition_mode not in {'multibin','continuous_energy','continuous_percentile'}
                    or prior_cfg.get('condition_mode') != a.condition_mode):
                raise ValueError('Rebinned warm starts require the same explicit multibin or continuous source/destination mode')
            if a.condition_mode.startswith('continuous_') and a.condition_update_receipt is None:
                raise ValueError('Continuous condition updates require an explicit condition-update receipt')
            if not prior_schema_id:
                raise ValueError("Rebinned warm start requires a source schema identity")
            for key, expected in [("teacher", a.teacher), ("teacher_head", teacher_head),
                                  ("label_energy_protocol", label_protocol)]:
                if prior_cfg.get(key) != expected:
                    raise ValueError("Rebinned warm-start inference identity differs: " + key)
            if (prior_cfg.get("graph") or {}).get("graph_hash") != (graph_data or {}).get("graph_hash"):
                raise ValueError("Rebinned warm-start physical graph differs")
            rebinned_warm_start = dict(previous_schema_id=prior_schema_id,
                current_schema_id=schema_identity(schema), changed=prior_schema_id != schema_identity(schema),
                semantics="Weights reused with intentionally reinterpreted TRAIN-fitted energy conditions; Adam/RNG/schedule restart; no guarantee of improvement")
        elif prior_schema_id not in {None, schema_identity(schema)}:
            raise ValueError("Warm-start condition partition differs; adaptive relabeling needs explicit --allow-rebinned-warm-start")
        if prior_cfg.get("parent_sha256") not in {None, sha256(a.parent)}:
            raise ValueError("Warm-start parent identity differs")
        if not a.allow_rebinned_warm_start and continuous_reference is not None:
            if (prior_cfg.get('continuous_energy_reference') or {}).get('identity') != continuous_reference['identity']:
                raise ValueError('Warm-start continuous reference differs; an explicit label-update receipt is required')
        if a.condition_update_receipt is not None:
            from .label_lineage import validate_update_receipt
            current = dict(parent_sha256=sha256(a.parent),data_sha256=sha256(a.data),
                condition_schema_id=schema_identity(schema),continuous_energy_reference=continuous_reference,
                authoritative_label_inference_receipt=label_inference,
                canonical_mask_roles_sha256=canonical_mask_roles_sha256,
                canonical_mask_role_index=canonical_mask_role_index,**pool_lineage)
            label_update_lineage = validate_update_receipt(json.loads(a.condition_update_receipt.read_text()),
                prior_cfg,current,checkpoint_sha256=sha256(a.warm_start))
            label_update_lineage.update(receipt_path=str(a.condition_update_receipt.resolve()),
                receipt_sha256=sha256(a.condition_update_receipt))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    physical_head = physical_target = physical_genuine = None
    physical_metadata = None
    optimizer_parameters = list(model.parameters())
    if a.latent_physical_weight > 0:
        from ..graph import PeriodicGraph
        from .physical_auxiliary import prepare_targets, make_head
        raw_target, genuine, target, physical_metadata = prepare_targets(
            d["occupancy"], d["n_Li"], observed_bins, splits,
            PeriodicGraph.from_dict(graph_data), mode=a.latent_physical_mode,
            seed=a.seed + 65537, shell_tolerance_A=a.context_shell_tolerance_A)
        physical_target = torch.as_tensor(target, device=a.device)
        physical_genuine = torch.as_tensor(genuine, device=a.device)
        physical_head = make_head(model.latent_dim, conditions.shape[1],
                                  a.latent_physical_mode, a.seed + 65539, a.device)
        optimizer_parameters += list(physical_head.parameters())
        physical_metadata.update(weight=a.latent_physical_weight,
            posterior_input=a.latent_physical_input,
            head_inputs=("condition only" if a.latent_physical_mode == "condition" else
                         "posterior mean concatenated with condition" if a.latent_physical_input == "mean" else
                         "posterior sampled latent concatenated with condition"),
            head_hidden_dim=32, head_parameter_count=sum(p.numel() for p in physical_head.parameters()),
            objective="reconstruction + beta*KL + weight*MSE of TRAIN-standardized physical target; this augmented objective is not an ELBO",
            head_rng="Separate forked RNG; head initialization does not consume model-training RNG",
            source_sha256=sha256(HERE / "physical_auxiliary.py"))
        np.savez_compressed(a.output_dir / "physical_auxiliary_targets.npz",
            structure_ids=d["structure_ids"][active], split=splits[active],
            raw_vacancy_pair_fraction=raw_target[active],
            genuine_standardized_target=genuine[active],
            training_standardized_target=target[active])
    optimizer = torch.optim.Adam(optimizer_parameters, lr=a.learning_rate)
    noise_generator = torch.Generator(device=a.device).manual_seed(a.seed + 8191)
    validation_noise = torch.randn((a.validation_samples, len(val), model.latent_dim),
                                   generator=noise_generator, device=a.device)
    exact_count = a.kind != "dense_bce"
    metadata = dict(
        model_format_version=(8 if a.conditional_prior or layer_reference is not None else 7 if a.coarse_layer_decoder or soap_spec is not None else 6 if a.local_decoder else 5 if a.context_kernel_mode in new_context_modes
                              else 4 if a.remaining_count_features or a.context_kernel_mode!="legacy" else 3),
        kind=a.kind, condition_mode=a.condition_mode, condition_dim=conditions.shape[1],
        n_sites=n_sites, latent_dim=model.latent_dim, seed=a.seed, counts=a.counts,
        hidden_dim=a.hidden_dim, parameter_count=sum(p.numel() for p in model.parameters()),
        encoder_kind=a.encoder, graph_context=a.graph_context, graph=graph_data,
        local_decoder=a.local_decoder, free_nats_per_dimension=a.free_nats,
        coarse_layer_decoder=a.coarse_layer_decoder, soap_spec=soap_spec,
        conditional_prior=a.conditional_prior, layer_order_condition=layer_reference,
        snapshot_updates=sorted(set(a.snapshot_update)),
        latent_statistics_KL_reference="standard normal",
        objective_KL_reference="learned diagonal Gaussian" if a.conditional_prior else "standard normal",
        decoder_context_spec=context_spec,
        remaining_count_features=a.remaining_count_features,
        remaining_count_definition="r_i/N,L_i/N; r_i=condition_target_count-sum(previous occupations); L_i=N-i; dimensionless; no future labels" if a.remaining_count_features else None,
        graph_cutoff_A=a.graph_cutoff_A if graph_data is not None else None,
        train_rows=len(train), val_rows=len(val), test_rows=len(test),
        excluded_split_rows=int(len(x) - len(train) - len(val) - len(test)),
        data=str(a.data.resolve()), data_sha256=sha256(a.data),
        parent=str(a.parent.resolve()), parent_sha256=sha256(a.parent),
        trainer_sha256=sha256(__file__), model_source_sha256=sha256(HERE / "models.py"),
        beta_schedule_source_sha256=sha256(HERE / "schedules.py"),
        graph_context_source_sha256=sha256(HERE.parent / "graph.py") if a.graph_context else None,
        context_extension_source_sha256=(sha256(HERE.parent / {
            "angle_hist": "angular_context.py", "redundant_6": "angular_context.py",
            "redundant_6_learned": "angular_context.py", "redundant_16": "angular_context.py", "angular_smooth": "smooth_angular_context.py",
            "directional_l1_l2": "directional_context.py"}[a.context_kernel_mode])
            if a.context_kernel_mode in new_context_modes else None),
        source_id_sha256=hashlib.sha256("\n".join(d["structure_ids"].tolist()).encode()).hexdigest(),
        condition_stats=statistics, condition_schema=schema,
        continuous_energy_reference=continuous_reference,
        descriptor_schema=descriptor_schema,
        descriptor_condition_dim=0 if descriptor_schema is None else 2,
        descriptor_values_source=None if a.descriptor_values is None else dict(path=str(a.descriptor_values.resolve()), sha256=sha256(a.descriptor_values)),
        descriptor_schema_source=None if a.descriptor_schema_in is None else dict(path=str(a.descriptor_schema_in.resolve()), sha256=sha256(a.descriptor_schema_in)),
        condition_schema_id=schema_identity(schema), split_sha256=split_hash,
        canonical_mask_roles_sha256=canonical_mask_roles_sha256,
        canonical_mask_role_index=canonical_mask_role_index,
        generator_pool_protocol_sha256=pool_lineage.get('generator_pool_protocol_sha256'),
        generator_pool_query_protocol_sha256=pool_lineage.get('generator_pool_query_protocol_sha256'),
        label_update_lineage=label_update_lineage,
        observed_rows_outside_training_bin_support=unsupported_observations,
        heldout_energy_handling="Compressed NPZ energy member is fully decompressed; only TRAIN/VAL energies are validated, classified or encoded. TEST and other held-out condition rows are inert zeros and not used in fitting or validation.",
        condition_schema_source=None if a.condition_schema_in is None else dict(path=str(a.condition_schema_in.resolve()), sha256=sha256(a.condition_schema_in)),
        teacher=a.teacher, teacher_head=teacher_head,
        teacher_checkpoint_name=teacher_spec.get("name", "user-declared"),
        teacher_checkpoint_hashes=teacher_spec.get("files", {}), geometry_protocol=label_protocol,
        label_energy_protocol=label_protocol, proposal_geometry_protocol=proposal_protocol, energy_target=a.energy_target,
        authoritative_label_inference_receipt=label_inference,
        energy_condition=("Versioned TRAIN-only continuous energy reference; relative standardization or interpolated mid-CDF" if continuous_reference else "Versioned train-only composition-specific energy partition; exact ties retained; encoder mode recorded separately"),
        orientation=a.orientation, canonicalization="Exact minimum vacancy bit code under supplied parent permutations",
        symmetry_augmentation="Random retained parent permutation on train batches only" if a.orientation == "augment" else "None; one canonical orientation per orbit",
        class_balance=a.class_balance, class_balance_scope="Train only within each composition and actual nonempty energy classes; descriptor classes are not separately reweighted; keeps total base weight",
        input_weight_scope="Inherited row weights; normalized to mean 1 over train rows",
        count_likelihood=exact_count, beta_final=a.beta_final, beta_warmup_epochs=a.beta_warmup,
        beta_schedule=schedule,
        maximum_epochs=a.epochs, minimum_epochs=a.minimum_epochs, early_stop_patience=a.patience,
        maximum_seconds=a.max_seconds, batch_size=a.batch_size, learning_rate=a.learning_rate,
        validation_samples=a.validation_samples, validation_noise="Fixed seeded standard-normal samples; no train RNG consumption",
        checkpoint_selection="Minimum validation weighted reconstruction plus validation_beta*KL, within this model likelihood only",
        validation_beta=a.validation_beta, maximum_updates=a.max_updates,
        saved_checkpoint_selection_betas=selection_betas,
        KL_convention="Per-row sum across latent dimensions, then row-weighted mean; never divided by latent dimension in training",
        latent_activity_cutoffs=[0.001, 0.01, 0.1],
        latent_activity_scope="Descriptive VAL posterior-mean variance sensitivity; no test rows, not physical convergence",
        physical_auxiliary=physical_metadata,
        direct_physical_anchor=direct_metadata,
        continuous_physical_condition=physical_condition_metadata,
        encoder_physical_spec=encoder_physical_spec,
        physical_reference_source=None if a.physical_reference_in is None else dict(path=str(a.physical_reference_in.resolve()),sha256=sha256(a.physical_reference_in)),
        warm_start=None if a.warm_start is None else dict(path=str(a.warm_start.resolve()), sha256=sha256(a.warm_start)),
        warm_start_semantics="Weights only; Adam, training RNG, update clock and validation noise restart. This is not exact optimizer continuation.",
        rebinned_warm_start=rebinned_warm_start,
        torch=str(torch.__version__), numpy=str(np.__version__), dtype="float32", tf32=False,
        device=a.device, gpu=torch.cuda.get_device_name() if a.device == "cuda" else None,
        gpu_visibility_witness=gpu_visibility_witness,
        scientific_scope="Deletion vacancy masks, not relaxed geometry; no force/stress inputs or energy gradients; no global minimum guarantee",
    )
    (a.output_dir / "configuration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    history = []
    best = float("inf")
    best_epoch = 0
    selections = {b: dict(best=float("inf"), epoch=0) for b in selection_betas}
    stop_reason = "maximum_epochs"
    updates = 0
    def auxiliary_payload():
        return ({"physical_auxiliary_state_dict": physical_head.state_dict()}
                if physical_head is not None else {})
    for epoch in range(1, a.epochs + 1):
        model.train()
        if physical_head is not None:
            physical_head.train()
        order = train_t[torch.randperm(len(train_t), device=a.device)]
        totals = np.zeros(4, dtype=np.float64)
        auxiliary_total = 0.0
        direct_total = 0.0
        beta_values = []
        for ids in order.split(a.batch_size):
            beta = beta_at_update(mode=a.beta_schedule, final=a.beta_final, update=updates, epoch=epoch,
                warmup_epochs=a.beta_warmup, reference_updates_per_epoch=a.beta_reference_updates_per_epoch,cycle_updates=a.beta_cycle_updates)
            beta_values.append(beta)
            xx = x[ids]
            if a.orientation == "augment":
                ops = inv[torch.randint(len(inv), (len(ids),), device=a.device)]
                xx = xx.gather(1, ops)
            mu, logvar = model.encode(xx, c[ids])
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if model.latent_dim else None
            reconstruction = model.reconstruction(xx, c[ids], z, exact_count=exact_count)
            kl = model.posterior_kl(mu, logvar, c[ids]) if a.conditional_prior else gaussian_kl(mu, logvar)
            if a.free_nats:
                kl_components = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
                weighted_mean = (kl_components * w[ids, None]).sum(dim=0) / w[ids].sum()
                # Report the true KL separately; only the optimized KL term is floored.
                objective = reconstruction + beta * weighted_mean.clamp_min(a.free_nats).sum()
            else:
                objective = reconstruction + beta * kl
            if direct_target is not None:
                from .physical_auxiliary import direct_coordinate_error
                direct_error = direct_coordinate_error(mu, logvar, direct_target[ids])
                objective = objective + a.latent_direct_physical_weight * direct_error
                direct_total += float((direct_error * w[ids]).sum().detach())
            if physical_head is not None:
                from .physical_auxiliary import head_prediction, auxiliary_latent
                supervised_z = auxiliary_latent(mu, z, a.latent_physical_input)
                auxiliary = (head_prediction(physical_head, supervised_z, c[ids], a.latent_physical_mode)
                             - physical_target[ids]).square()
                objective = objective + a.latent_physical_weight * auxiliary
                auxiliary_total += float((auxiliary * w[ids]).sum().detach())
            loss = (objective * w[ids]).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss; inputs and failed attempt remain preserved")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            if physical_head is not None:
                torch.nn.utils.clip_grad_norm_(physical_head.parameters(), 10)
            optimizer.step()
            updates += 1
            totals += np.array([float((objective * w[ids]).sum().detach()),
                                float((reconstruction * w[ids]).sum().detach()),
                                float((kl * w[ids]).sum().detach()), float(w[ids].sum())])
            if a.max_updates is not None and updates >= a.max_updates:
                break
        model.eval()
        if physical_head is not None:
            physical_head.eval()
        val_reconstruction = 0.0
        val_kl = 0.0
        val_weight = 0.0
        val_auxiliary = val_auxiliary_prior = val_auxiliary_mu = val_auxiliary_zero = 0.0
        val_direct = val_direct_mu = val_direct_variance = val_direct_zero = 0.0
        latent_mu, latent_logvar, latent_weights = [], [], []
        with torch.no_grad():
            for start in range(0, len(val_t), a.batch_size):
                ids = val_t[start:start + a.batch_size]
                mu, logvar = model.encode(x[ids], c[ids])
                latent_mu.append(mu)
                latent_logvar.append(logvar)
                latent_weights.append(w[ids])
                kl = model.posterior_kl(mu, logvar, c[ids]) if a.conditional_prior else gaussian_kl(mu, logvar)
                rec = torch.zeros(len(ids), device=a.device)
                aux = torch.zeros(len(ids), device=a.device)
                aux_prior = torch.zeros(len(ids), device=a.device)
                for eps in validation_noise[:, start:start + len(ids)]:
                    z = mu + torch.exp(0.5 * logvar) * eps if model.latent_dim else None
                    rec += model.reconstruction(x[ids], c[ids], z, exact_count=exact_count) / a.validation_samples
                    if physical_head is not None:
                        from .physical_auxiliary import head_prediction
                        aux += (head_prediction(physical_head, z, c[ids], a.latent_physical_mode)
                                - physical_genuine[ids]).square() / a.validation_samples
                        aux_prior += (head_prediction(physical_head, eps, c[ids], a.latent_physical_mode)
                                      - physical_genuine[ids]).square() / a.validation_samples
                if physical_head is not None:
                    aux_mu = (head_prediction(physical_head, mu, c[ids], a.latent_physical_mode)
                              - physical_genuine[ids]).square()
                    val_auxiliary += float((aux * w[ids]).sum())
                    val_auxiliary_prior += float((aux_prior * w[ids]).sum())
                    val_auxiliary_mu += float((aux_mu * w[ids]).sum())
                    val_auxiliary_zero += float((physical_genuine[ids].square() * w[ids]).sum())
                val_reconstruction += float((rec * w[ids]).sum())
                val_kl += float((kl * w[ids]).sum())
                val_weight += float(w[ids].sum())
                if direct_target is not None:
                    from .physical_auxiliary import direct_coordinate_error
                    val_direct += float((direct_coordinate_error(mu, logvar, direct_genuine[ids]) * w[ids]).sum())
                    val_direct_mu += float(((mu[:, 0] - direct_genuine[ids]).square() * w[ids]).sum())
                    val_direct_variance += float((logvar[:, 0].exp() * w[ids]).sum())
                    val_direct_zero += float((direct_genuine[ids].square() * w[ids]).sum())
        val_reconstruction /= val_weight
        val_kl /= val_weight
        objective = val_reconstruction + a.validation_beta * val_kl
        if not math.isfinite(objective):
            raise FloatingPointError("Nonfinite validation objective")
        row = dict(epoch=epoch, optimizer_updates=updates, beta=beta, train_objective=totals[0] / totals[3],
                   train_beta_min=min(beta_values), train_beta_max=max(beta_values), train_beta_mean=float(np.mean(beta_values)),
                   train_reconstruction=totals[1] / totals[3], train_KL=totals[2] / totals[3],
                   val_objective=objective, val_reconstruction=val_reconstruction,
                   val_KL=val_kl, elapsed_seconds=time.perf_counter() - started)
        if physical_head is not None:
            row.update(train_physical_MSE=auxiliary_total / totals[3],
                val_physical_posterior_MSE=val_auxiliary / val_weight,
                val_physical_prior_MSE=val_auxiliary_prior / val_weight,
                val_physical_mu_MSE=val_auxiliary_mu / val_weight,
                val_physical_zero_baseline_MSE=val_auxiliary_zero / val_weight,
                val_physical_posterior_skill_vs_zero=(1-val_auxiliary/val_auxiliary_zero) if val_auxiliary_zero > 0 else None)
        if direct_target is not None:
            row.update(train_direct_anchor_ESE=direct_total / totals[3],
                val_direct_anchor_ESE=val_direct / val_weight,
                val_direct_anchor_mu_MSE=val_direct_mu / val_weight,
                val_direct_anchor_posterior_variance=val_direct_variance / val_weight,
                val_direct_anchor_zero_MSE=val_direct_zero / val_weight)
        for selection_beta in selection_betas:
            row["val_objective_beta_" + format(selection_beta, ".12g").replace(".", "p")] = val_reconstruction + selection_beta * val_kl
        history.append(row)
        with torch.no_grad():
            all_mu, all_logvar, all_weights = torch.cat(latent_mu), torch.cat(latent_logvar), torch.cat(latent_weights)
            latent_record = dict(epoch=epoch, optimizer_updates=updates,
                                 pooled=latent_statistics(all_mu, all_logvar, all_weights),
                                 by_composition={})
            for n in a.counts:
                take = torch.as_tensor(d["n_Li"][val] == n, device=a.device)
                if bool(take.any()):
                    latent_record["by_composition"][str(n)] = latent_statistics(all_mu[take], all_logvar[take], all_weights[take])
        with (a.output_dir / "latent_history.jsonl").open("a") as handle:
            handle.write(json.dumps(latent_record) + "\n")
        for selection_beta in selection_betas:
            score = val_reconstruction + selection_beta * val_kl
            if score < selections[selection_beta]["best"] - 1e-4:
                selections[selection_beta] = dict(best=score, epoch=epoch)
                selected_metadata = {**metadata, "selected_validation_beta": selection_beta}
                checkpoint = dict(state_dict=model.state_dict(), configuration=selected_metadata,
                                  epoch=epoch, optimizer_updates=updates, val_objective=score,
                                  selection_beta=selection_beta, latent_statistics=latent_record,
                                  **auxiliary_payload())
                torch.save(checkpoint, a.output_dir / selection_checkpoint_name(selection_beta))
                (a.output_dir / (selection_checkpoint_name(selection_beta) + ".latent.json")).write_text(json.dumps(latent_record, indent=2) + "\n")
        if objective < best - 1e-4:
            best = objective
            best_epoch = epoch
            torch.save(dict(state_dict=model.state_dict(), configuration={**metadata, "selected_validation_beta": a.validation_beta},
                            epoch=epoch, optimizer_updates=updates, val_objective=best,
                            selection_beta=a.validation_beta, latent_statistics=latent_record,
                            **auxiliary_payload()), a.output_dir / "best.pt")
        with (a.output_dir / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(json.dumps(row), flush=True)
        if updates in a.snapshot_update:
            torch.save(dict(state_dict=model.state_dict(),
                            configuration={**metadata, "selected_validation_beta": a.validation_beta},
                            epoch=epoch, optimizer_updates=updates, val_objective=objective,
                            selection_beta=a.validation_beta, latent_statistics=latent_record,
                            **auxiliary_payload()), a.output_dir / f"update_{updates}.pt")
        if a.max_updates is not None and updates >= a.max_updates:
            stop_reason = "optimizer_update_cap"
            break
        if time.perf_counter() - started >= a.max_seconds:
            stop_reason = "time_cap_after_complete_epoch"
            break
        if epoch >= a.minimum_epochs and epoch - best_epoch >= a.patience:
            stop_reason = "validation_early_stop"
            break
    # Preserve the terminal weights as well as validation-selected weights so
    # equal-update feedback comparisons do not depend on selection epoch.
    terminal_checkpoint = a.output_dir / "last_update.pt"
    torch.save(dict(state_dict=model.state_dict(),
                    configuration={**metadata, "selected_validation_beta": a.validation_beta},
                    epoch=epoch, optimizer_updates=updates, val_objective=objective,
                    selection_beta=a.validation_beta, latent_statistics=latent_record,
                    **auxiliary_payload()), terminal_checkpoint)
    (a.output_dir / "last_update.pt.latent.json").write_text(json.dumps(latent_record, indent=2) + "\n")
    summary = dict(status="FIT_COMPLETE" if a.max_updates is None or updates == a.max_updates else "FIT_PARTIAL", stop_reason=stop_reason,
                   completed_epochs=len(history), optimizer_updates=updates, best_epoch=best_epoch,
                   best_val_objective=best, training_seconds=time.perf_counter() - started,
                   checkpoint_sha256=sha256(a.output_dir / "best.pt"),
                   terminal_checkpoint=dict(filename=terminal_checkpoint.name, optimizer_updates=updates,
                                            sha256=sha256(terminal_checkpoint)),
                   parameter_count=metadata["parameter_count"], latent_dim=model.latent_dim,
                   cuda_memory_bytes=(dict(allocated=torch.cuda.max_memory_allocated(),
                                           reserved=torch.cuda.max_memory_reserved())
                                      if a.device == "cuda" else None),
                   selection_checkpoints={str(b): dict(epoch=selections[b]["epoch"], val_objective=selections[b]["best"],
                       filename=selection_checkpoint_name(b), sha256=sha256(a.output_dir / selection_checkpoint_name(b))) for b in selection_betas},
                   train_rows=len(train), val_rows=len(val), test_rows=len(test),
                   heldout_test_evaluated=False,
                   generation_quality="Requires new frozen MLIP-oracle proposal evaluation; validation fit is not discovery utility")
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("TRAINING_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
