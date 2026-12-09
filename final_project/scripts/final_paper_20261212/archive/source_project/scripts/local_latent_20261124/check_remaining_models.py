"""Exercise both new model paths on the actual parent before training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cathode_cvae.learning.models import make_model
from cathode_cvae.runtime import require_compute_allocation
from remaining_study import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "previous", "parent"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--phase", choices=("hierarchy", "soap"), required=True)
    args = parser.parse_args()
    require_compute_allocation()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    full = args.previous/"fits/CVAE_D2_continuous_percentile/2026111601/configuration.json"
    cfg = json.loads(full.read_text())
    params = dict(n_sites=24, condition_dim=cfg["condition_dim"], latent_dim=2, hidden_dim=64,
                  graph_data=cfg["graph"], graph_context=True, remaining_count_features=True,
                  context_spec=cfg["decoder_context_spec"])
    u = torch.rand(8, 24, device="cuda")
    c = torch.tensor([[0.5, 0.0]]*8, device="cuda")
    z = torch.zeros(8, 2, device="cuda")
    result = {}
    if args.phase == "hierarchy":
        for kind in ("ar_baseline", "ar_cvae"):
            model = make_model(kind, encoder_kind="dense" if kind=="ar_baseline" else "graph",
                               coarse_layer_decoder=True, **params).cuda()
            code = z if kind=="ar_cvae" else z[:, :0]
            coarse_u = torch.rand(8, 6, device="cuda")
            counts = (0, 1, 12, 23, 24)
            for n in counts:
                c[:,0] = n / 24
                x, plan = model.sample(c, n, z=code, uniforms=u, coarse_uniforms=coarse_u, return_plan=True)
                torch.testing.assert_close(x.sum(1), torch.full((8,), float(n), device="cuda"))
                assert torch.equal(model.layer_counts(x).long(), plan)
                same, _ = model.sample(c,n,z=code,uniforms=u,coarse_uniforms=coarse_u,return_plan=True)
                assert torch.equal(x,same)
            t = torch.eye(24, device="cuda")
            cond = c[:1].repeat(24,1)
            cond[:,0] = 1 / 24
            latent = code[:1].repeat(24,1)
            likelihood = (-model.reconstruction(t,cond,latent)).exp().sum()
            torch.testing.assert_close(likelihood, torch.ones_like(likelihood), atol=2e-6, rtol=0)
            model.reconstruction(t,cond,latent).mean().backward()
            assert any(q.grad is not None and q.grad.abs().sum()>0 for q in model.parameters())
            result[kind] = dict(exact_counts=list(counts), normalized_one_Li_likelihood=float(likelihood.detach()),
                                paired_replay=True, sampled_layer_plan_preserved=True)
    else:
        from cathode_cvae.learning.soap_graph_encoder import make_soap_spec
        archive = args.run/"learning.npz"
        cache = args.run/"soap_cache.npz"
        soap_spec = make_soap_spec(cache,digest(args.parent),digest(archive))
        with np.load(archive, allow_pickle=False) as data:
            occupancy = data["occupancy"]
        x = torch.as_tensor(occupancy[:8],device="cuda",dtype=torch.float32)
        torch.manual_seed(341)
        baseline = make_model("ar_cvae", encoder_kind="graph", **params).cuda()
        torch.manual_seed(341)
        model = make_model("ar_cvae", encoder_kind="graph", soap_spec=soap_spec, **params).cuda()
        # Prior generation can run before the encoder cache is bound.
        assert torch.equal(baseline.sample(c,12,z=z,uniforms=u),model.sample(c,12,z=z,uniforms=u))
        for key,val in baseline.state_dict().items():
            assert torch.equal(val,model.state_dict()[key]), key
        model.encoder.bind_soap_cache(cache, expected_occupancy=occupancy)
        torch.testing.assert_close(baseline.encode(x,c),model.encode(x,c),atol=0,rtol=0)
        mu, lv = model.encode(x,c)
        (mu.square().sum()+lv.square().sum()).backward()
        new = [p for key,p in model.named_parameters() if key not in baseline.state_dict()]
        assert new and any(v.grad is not None and float(v.grad.abs().sum()) > 0 for v in new)
        result=dict(initial_weights_match_radial=True, cache_exact_rows=len(occupancy),
                    prior_available_without_cache=True, gradient_reaches_soap_projection=True)
    path = args.run/f"check_{args.phase}.json"
    with path.open("x") as stream:
        json.dump(dict(status="PASS", results=result, hardware=torch.cuda.get_device_name()),stream,indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
