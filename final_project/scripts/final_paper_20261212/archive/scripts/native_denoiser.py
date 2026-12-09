"""Native-teacher rerun of the unchanged N24 blockwise absorbing-mask denoiser."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

from cathode_cvae.continuous_energy import encode
from cathode_cvae.graph import CausalGraphContext, build_periodic_graph
from cathode_cvae.learning.models import exact_count_nll, sample_exact_count
from cathode_cvae.learning.train_mask import canonicalize
from cathode_cvae.parent_spec import ParentSpec
from cathode_cvae.runtime import require_compute_allocation

ARM = "Denoiser"
N_SITES = 24
N_LI = 12
BLOCK = 4
BATCH = 512
WIDTH = 64
MAIN_SEEDS = (2026111601, 2026111602, 2026111603)
SMOKE_SEED = 2026120199


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_inputs(previous, run):
    receipt = read(previous / "preparation_receipt.json")
    for filename, key in (
        ("learning.npz", "data_sha256"),
        ("protocol.json", "protocol_sha256"),
        ("continuous_reference.json", "reference_sha256"),
        ("requests.json", "requests_sha256"),
    ):
        if digest(previous / filename) != receipt[key]:
            raise ValueError(f"Changed original N24 {filename}")
    canonical_requests = run / "requests.json"
    requests_path = canonical_requests if canonical_requests.is_file() else previous / "requests.json"
    if digest(requests_path) != receipt["requests_sha256"]:
        raise ValueError("The target requests differ from the original frozen protocol")
    protocol = read(previous / "protocol.json")
    parent = Path(protocol["parent"])
    parent_hash = digest(parent)
    if parent_hash != protocol["inputs_sha256"][str(parent)]:
        raise ValueError("Changed N24 parent")
    with np.load(previous / "learning.npz", allow_pickle=False) as data:
        # This archive already contains only TRAIN and VAL; other role archives
        # are never opened by the fit or generation routine.
        roles = data["split"].astype(str)
        if (set(roles) != {"train", "val"} or np.sum(roles == "train") != 2048
                or np.sum(roles == "val") != 128):
            raise ValueError("Expected the original 2048 TRAIN and 128 VAL rows")
        if str(data["parent_sha256"].item()) != parent_hash:
            raise ValueError("Learning archive uses a different parent")
        mask = data["occupancy"]
        li = data["n_target"]
        energy = data["energy_eV_atom"]
        ids = data["structure_ids"]
        if (mask.shape != (len(roles), N_SITES) or not np.isin(mask, [0, 1]).all()
                or not np.all(mask.sum(1) == N_LI) or not np.all(li == N_LI)
                or not np.isfinite(energy).all() or not np.all(data["weight"] == 1)
                or set(ids[roles == "train"].tolist()) != set(protocol["train_ids"])):
            raise ValueError("Invalid or unmatched frozen training rows, labels, or weights")
    reference = read(previous / "continuous_reference.json")
    c = encode(reference, li, energy, mode="continuous_percentile")
    requests = read(requests_path)
    if (not np.array_equal([q["index"] for q in requests], np.arange(9))
            or protocol["draws_per_interval"] != BATCH):
        raise ValueError("Expected original nine requests with 512 attempts each")
    with np.load(parent, allow_pickle=False) as archive:
        geometry = ParentSpec.from_legacy(dict(archive), source_sha256=parent_hash)
    graph = build_periodic_graph(geometry, cutoff_A=5.0)
    metadata = {
        "parent_sha256": parent_hash,
        "fit_data_sha256": receipt["data_sha256"],
        "condition_requests_sha256": receipt["requests_sha256"],
        "energy_reference_sha256": receipt["reference_sha256"],
        "training_protocol_sha256": receipt["protocol_sha256"],
        "teacher": protocol["teacher"],
    }
    return graph, mask, c, roles, reference, requests, metadata


class Denoiser(nn.Module):
    """Predict hidden-site logits using only the currently visible mask."""

    def __init__(self, graph):
        super().__init__()
        self.radial = CausalGraphContext(graph, kernel_mode="radial_shells")
        self.register_buffer("site", torch.linspace(0, 1, graph.n_sites)[None, :, None])
        # Occupied and visible indicators for all sites, plus composition,
        # energy, unknown fraction, and remaining-Li fraction.
        self.global_context = nn.Sequential(
            nn.Linear(2 * graph.n_sites + 4, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.site_context = nn.Linear(3 + self.radial.feature_dim + 4 + 1, WIDTH)
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                                  nn.SiLU(), nn.Linear(WIDTH, 1))

    def forward(self, occupancy, visible, condition):
        present = torch.where(visible, occupancy, 0.)
        absent = visible.to(occupancy) - present
        unknown = (~visible).to(occupancy)
        state = torch.stack((present, absent, unknown), dim=-1)
        extra = torch.column_stack((
            condition, unknown.mean(1), condition[:, 0] - present.mean(1),
        ))
        global_features = self.global_context(torch.cat((present, unknown, extra), dim=1))
        site_features = torch.cat((
            state, self.radial.features(occupancy, visible),
            extra[:, None, :].expand(-1, occupancy.shape[1], -1),
            self.site.expand(len(occupancy), -1, -1),
        ), dim=-1)
        return self.head(self.site_context(site_features) + global_features[:, None]).squeeze(-1)


def visibility(mask, hidden_sites):
    return torch.ones_like(mask, dtype=torch.bool).scatter_(1, hidden_sites, False)


def masked_loss(model, target, condition, hidden_sites):
    """Count-conditioned negative log likelihood of the hidden part per mask."""
    visible = visibility(target, hidden_sites)
    y = target.gather(1, hidden_sites)
    logits = model(target, visible, condition).gather(1, hidden_sites)
    remaining = (condition[:, 0] * N_SITES).round().long() - (target * visible).sum(1).long()
    return exact_count_nll(logits, y, remaining)


def configure(args, graph):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Denoiser(graph).to("cuda")
    # Each order stream is separate, so changing diagnostic or sampling draw
    # counts cannot alter future training masks or epochs.
    train_rng = torch.Generator(device="cuda").manual_seed(args.seed + 20261201)
    size_rng = np.random.default_rng(np.random.SeedSequence([20261201, args.seed, 0]))
    return model, train_rng, size_rng


def fit(args, out, model, masks, conditions, roles, train_rng, size_rng, metadata):
    out.mkdir(parents=True, exist_ok=False)
    budget = 300 if args.smoke else 4000
    train = torch.as_tensor(masks[roles == "train"], dtype=torch.float32, device="cuda")
    train_c = torch.as_tensor(conditions[roles == "train"], device="cuda")
    val = torch.as_tensor(masks[roles == "val"], dtype=torch.float32, device="cuda")
    val_c = torch.as_tensor(conditions[roles == "val"], device="cuda")
    val_rng = np.random.default_rng(np.random.SeedSequence([20261201, args.seed, 1]))
    val_random_order = torch.as_tensor(
        val_rng.permuted(np.broadcast_to(np.arange(N_SITES), tuple(val.shape)), axis=1),
        device="cuda",
    )
    optim = torch.optim.Adam(model.parameters(), lr=0.001)
    recipe = {
        "status": "FROZEN_BEFORE_TRAINING",
        **metadata,
        "seed": args.seed,
        "arm": ARM,
        "pilot": args.smoke,
        "max_updates": budget,
        "batch_size": BATCH,
        "condition": "original continuous_percentile, Li count kept exact",
        "device": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "precision": "float32; TF32 disabled",
        "parameters": sum(p.numel() for p in model.parameters()),
        "width": WIDTH,
        "adam_lr": 0.001,
        "loss": "exact remaining-count conditional Bernoulli NLL on hidden sites per mask",
        "checkpoint_selection": "terminal update, no validation-driven selection",
        "training_corruption": "uniform hidden count 1..24 per batch, independent uniform subsets per row",
        "val_corruption": "one fixed independent mask order per row, evaluated at six reveal-stage hidden counts",
        "generation": "all UNKNOWN, provisional exact-count draw on remaining sites, commit four fixed random-order sites",
        "radial_kernel": model.radial.to_spec(),
        "new_MLIP_calls": 0,
        "new_DFT_calls": 0,
        "sealed_TEST_labels_read": 0,
        "source_sha256": digest(Path(__file__)),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_step": os.environ.get("SLURM_STEP_ID"),
        "command": [sys.executable, *sys.argv],
    }
    write(out / "configuration.json", recipe)
    start = time.perf_counter()
    model.train()
    total = torch.zeros((), device="cuda")
    logged = 0
    with (out / "history.csv").open("x", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(("updates", "train_nats_per_mask_since_log", "validation_nats_per_mask"))
        for step in range(1, budget + 1):
            offset = ((step - 1) * BATCH) % len(train)
            if offset == 0:
                epoch = torch.randperm(len(train), device="cuda", generator=train_rng)
            batch = epoch[offset:offset + BATCH]
            n_hidden = int(size_rng.integers(1, N_SITES + 1))
            shuffle = torch.rand((len(batch), N_SITES), generator=train_rng, device="cuda")
            hidden = shuffle.argsort(dim=1)[:, :n_hidden]
            optim.zero_grad(set_to_none=True)
            loss = masked_loss(model, train[batch], train_c[batch], hidden).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optim.step()
            total += loss.detach()
            if step == budget or step % 100 == 0:
                model.eval()
                with torch.no_grad():
                    val_loss = torch.stack([
                        masked_loss(model, val, val_c, val_random_order[:, :width]).mean()
                        for width in range(BLOCK, N_SITES + 1, BLOCK)
                    ]).mean().item()
                mean_loss = total.item() / (step - logged)
                if not np.isfinite(mean_loss) or not np.isfinite(val_loss):
                    raise FloatingPointError(f"Nonfinite NLL at update {step}")
                writer.writerow((step, mean_loss, val_loss))
                table.flush()
                print(f"{ARM} {args.seed} | update {step} | train {mean_loss:.4f} | VAL {val_loss:.4f}", flush=True)
                logged = step
                total.zero_()
                model.train()
    elapsed = time.perf_counter() - start
    checkpoint = out / "last_update.pt"
    with checkpoint.open("xb") as stream:
        torch.save({"state_dict": model.state_dict(), "configuration": recipe,
                    "optimizer_updates": budget}, stream)
    write(out / "summary.json", {
        "status": "FIT_COMPLETE", "method": ARM, "seed": args.seed, "pilot": args.smoke,
        "optimizer_updates": budget, "train_rows": len(train), "val_rows": len(val),
        "fit_seconds": elapsed, "terminal_val_nats_per_mask": val_loss,
        "parameters": recipe["parameters"], "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "checkpoint_sha256": digest(checkpoint), **metadata,
    })
    return checkpoint, budget


def proposal_streams(seed, request, draws):
    def rng(*namespace):
        return np.random.default_rng(np.random.SeedSequence([20261116, seed, request, *namespace]))
    order = rng(2).permuted(np.broadcast_to(np.arange(N_SITES, dtype=np.int64), (draws, N_SITES)), axis=1)
    uniforms = [rng(0).random((draws, N_SITES), dtype=np.float32)]
    for stage in range(1, N_SITES // BLOCK):
        uniforms.append(rng(3, stage).random((draws, N_SITES - stage * BLOCK), dtype=np.float32))
    return order, uniforms


@torch.no_grad()
def sample(model, condition, order, uniforms):
    occupancy = torch.zeros_like(order, dtype=torch.float32)
    visible = torch.zeros_like(order, dtype=torch.bool)
    count = (condition[:, 0] * N_SITES).round().long()
    for step in range(0, N_SITES, BLOCK):
        # Sample a feasible completion for all current unknown sites. Only
        # commit the sites in this reveal block. The others will be resampled
        # with updated context, so future steps cannot inherit hidden values.
        unseen = order[:, step:].sort(dim=1).values
        logits = model(occupancy, visible, condition).gather(1, unseen)
        remaining = count - occupancy.sum(1).long()
        completion = sample_exact_count(logits, remaining, uniforms=uniforms[step // BLOCK])
        provisional = occupancy.scatter(1, unseen, completion)
        reveal = order[:, step:step + BLOCK]
        occupancy.scatter_(1, reveal, provisional.gather(1, reveal))
        visible.scatter_(1, reveal, True)
    return occupancy


def generate(args, work, model, graph, reference, requests, checkpoint, updates, metadata):
    draws = 32 if args.smoke else BATCH
    if args.smoke:
        old = None
    else:
        old = read(args.previous / "proposals" / "AR_continuous_percentile" / f"{args.seed}.json")
        if old["condition_requests_sha256"] != metadata["condition_requests_sha256"]:
            raise ValueError("Historical AR requests do not match")
    start = time.perf_counter()
    sample_seconds = 0.
    rank = torch.as_tensor(np.argsort(graph.parent.permutations, axis=1), device="cuda")
    raw, can, codes, target_ids = [], [], [], []
    base_hashes, later_hashes, reveal_hashes = [], [], []
    model.eval()
    for request in requests:
        q = request["index"]
        order, uniforms = proposal_streams(args.seed, q, draws)
        base_hashes.append(array_hash(uniforms[0]))
        reveal_hashes.append(array_hash(order))
        later_hashes.append([array_hash(u) for u in uniforms[1:]])
        if old is not None and base_hashes[-1] != old["uniform_stream_sha256"][q]:
            raise ValueError("Initial provisional exact-count draws differ from historical AR stream")
        vector = encode(reference, N_LI, request["target_eV_atom"], mode="continuous_percentile")
        c = torch.as_tensor(vector, device="cuda").expand(draws, -1)
        order_cuda = torch.as_tensor(order, device="cuda")
        uniform_cuda = [torch.as_tensor(u, device="cuda") for u in uniforms]
        if q == 0:
            sample(model, c, order_cuda, uniform_cuda)  # untimed warmup
        torch.cuda.synchronize()
        tick = time.perf_counter()
        occupancy = sample(model, c, order_cuda, uniform_cuda)
        torch.cuda.synchronize()
        sample_seconds += time.perf_counter() - tick
        if not bool(((occupancy == 0) | (occupancy == 1)).all() and (occupancy.sum(1) == N_LI).all()):
            raise ValueError("Generated samples failed binary exact-count invariant")
        xc, code = canonicalize(occupancy, rank)
        raw.append(occupancy.cpu().numpy().astype(np.uint8))
        can.append(xc.cpu().numpy().astype(np.uint8))
        codes.append(code)
        target_ids.append(np.full(draws, q, dtype=np.int64))
    out = work / "proposals" / ARM / f"{args.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez_compressed(stream, occupancy=np.concatenate(raw), canonical_occupancy=np.concatenate(can),
                            canonical_vacancy_codes=np.concatenate(codes), request_index=np.concatenate(target_ids))
    write(out.with_suffix(".json"), {
        "status": "ALL_RAW_ATTEMPTS_FROZEN",
        "method": ARM,
        "fit_seed": args.seed,
        "attempts": len(requests) * draws,
        "pilot": args.smoke,
        "proposal_sha256": digest(out),
        "uniform_stream_sha256": base_hashes,
        "later_uniform_stream_sha256": later_hashes,
        "reveal_stream_sha256": reveal_hashes,
        "checkpoint_sha256": digest(checkpoint),
        "checkpoint": str(checkpoint.resolve()),
        "optimizer_updates": updates,
        "sampling_seconds": sample_seconds,
        "elapsed_seconds": time.perf_counter() - start,
        "sample_timing_scope": "warmup excluded; forward, completion and reveal CUDA-synchronized; inputs, output and canonicalization excluded",
        "proposal_rng": "PCG64 SeedSequence([20261116, seed, request, purpose, ...]); purpose 0 initial; purpose 2 independent site permutations per row; [3, stage] later uniforms",
        **metadata,
    })
    print(f"Frozen {len(requests) * draws} binary count-{N_LI} attempts, seed {args.seed}, {sample_seconds:.3f} s sample time", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--inputs", "--previous", dest="previous", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seed not in ((SMOKE_SEED,) if args.smoke else MAIN_SEEDS):
        parser.error("Use seed 2026120199 for smoke and 2026111601..03 for the three primary fits")
    require_compute_allocation()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("This worker requires exactly one GPU from the caller's allocation")
    graph, masks, conditions, roles, reference, requests, metadata = load_inputs(args.previous, args.run)
    model, train_rng, size_rng = configure(args, graph)
    work = args.run / "smoke" if args.smoke else args.run
    out = work / "fits" / ARM / str(args.seed)
    checkpoint, updates = fit(args, out, model, masks, conditions, roles, train_rng, size_rng, metadata)
    generate(args, work, model, graph, reference, requests, checkpoint, updates, metadata)


if __name__ == "__main__":
    main()
