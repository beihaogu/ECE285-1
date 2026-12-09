"""Check that the fitted model's local logits obey the frozen geometry and count."""

import argparse
import json
from pathlib import Path

import torch

from cathode_cvae.learning.generate_mask import load_model
from cathode_cvae.runtime import require_compute_allocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_compute_allocation()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = load_model(args.reference, "cuda")
    assert not model.local_decoder
    model.local_decoder = True
    # cuDNN saves recurrent intermediates for backward only in training mode.
    model.train()
    assert torch.cuda.device_count() == 1
    n = model.n_sites
    assert n == 24
    device = "cuda"
    c = torch.tensor([[0.5, 0.0]] * 2, device=device)
    z = torch.tensor([[0.15, -0.28], [-0.3, 0.24]], device=device)
    kernels = model.graph_context.kernels.sum(0)
    x = torch.arange(n, device=device).remainder(2.).expand(2, -1).clone()
    x.requires_grad_()
    trained = model.decode_logits(z, c, x)
    n_distant_checks = 0
    n_close_checks = 0
    for i in range(n):
        dx = torch.autograd.grad(trained[:, i].sum(), x, retain_graph=True)[0]
        assert torch.count_nonzero(dx[:, i:]) == 0
        distant = torch.where(kernels[i, :i] == 0)[0]
        close = torch.where(kernels[i, :i] > 0)[0]
        if len(distant) >= 2:
            # Remaining count carries one scalar from nonlocal sites. Its
            # derivative is identical for each; only their sum is available.
            torch.testing.assert_close(dx[:, distant], dx[:, distant[:1]].expand(-1, len(distant)))
            a, b = distant[0], distant[-1]
            changed = x.detach().clone()
            changed[:, [a, b]] = changed[:, [b, a]]
            torch.testing.assert_close(model.decode_logits(z, c, changed)[:, i], trained[:, i])
            n_distant_checks += 1
        if len(distant) and len(close):
            n_close_checks += int(torch.any((dx[:, close] - dx[:, distant[:1]]).abs() > 1e-6))
    assert n_distant_checks > 0 and n_close_checks > 0
    model.eval()
    for count in (0, 1, n//2, n-1, n):
        c[:, 0] = count / n
        u = torch.rand(x.shape, device=device, generator=torch.Generator(device=device).manual_seed(82))
        result = model.sample(c, count, z=z, uniforms=u)
        assert bool((result.sum(-1) == count).all())
        logits = model.decode_logits(z, c, result)
        used = result.cumsum(1) - result
        remaining = count - used
        left = n - torch.arange(n, device=device)[None]
        expected = ((remaining == left) | (u < logits.sigmoid())) & (remaining > 0)
        assert torch.equal(result.bool(), expected), "Teacher-forced and sequential draws disagree"
    args.output.write_text(json.dumps(dict(status="PASS", gpu=torch.cuda.get_device_name(0),
        distant_prefix_swap_checks=n_distant_checks, local_site_gradient_checks=n_close_checks,
        future_zero_gradient_checks=n, exact_count_cases=[0,1,12,23,24],
        policy="Geometry local within retained shells, with global remaining-count scalar"), indent=2) + "\n")


if __name__ == "__main__":
    main()
