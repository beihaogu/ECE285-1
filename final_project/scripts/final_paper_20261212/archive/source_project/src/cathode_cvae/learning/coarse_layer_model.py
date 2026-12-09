"""Coarse-to-fine vacancy generation on the six-layer, 24-site O3 parent."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .models import ARCVAE, _counts


LAYER_COUNT = 6
LAYER_CAPACITY = 4
SITE_COUNT = LAYER_COUNT * LAYER_CAPACITY


def six_layers(parent, tolerance=1e-7):
    """Assign fixed Li sites to layers by periodic fractional height."""
    cell = np.asarray(parent.cell_A)
    if not np.allclose(cell[:2] @ cell[2], 0., atol=1e-8, rtol=0):
        raise ValueError("The layered decoder requires a cell with c normal to the Li planes")
    positions = parent.positions_A[parent.mobile_indices]
    height = np.linalg.solve(cell.T, positions.T)[2] % 1
    height[np.isclose(height, 1., atol=tolerance, rtol=0)] = 0.
    order = np.argsort(height, kind="stable")
    layer = np.r_[0, np.cumsum(np.diff(height[order]) > tolerance)]
    labels = np.empty(len(order), dtype=np.int64)
    labels[order] = layer
    if len(labels) != SITE_COUNT or not np.array_equal(np.bincount(labels), [LAYER_CAPACITY] * LAYER_COUNT):
        raise ValueError("The layered decoder requires six layers with four Li sites each")
    return labels


class CoarseLayerARCVAE(ARCVAE):
    """Draw a layer count plan before filling sites. Use latent_dim=0 for AR.

    A plan a is uniquely determined by a finished mask x. The training
    likelihood is p(a | c, z) p(x | a, c, z). Teacher forcing supplies the
    true plan to the site decoder, and the coarse likelihood scores that same
    plan. Generation draws its plan independently of the later site uniforms.
    """

    def __init__(self, parent, n_sites=SITE_COUNT, condition_dim=2, latent_dim=2,
                 hidden_dim=64, graph_encoder=None, graph_context=None,
                 remaining_count_features=True, local_decoder=False):
        if n_sites != SITE_COUNT or not remaining_count_features or graph_context is None:
            raise ValueError("The layered decoder requires this 24-site parent, count features and graph context")
        super().__init__(n_sites=n_sites, condition_dim=condition_dim,
                         latent_dim=latent_dim, hidden_dim=hidden_dim,
                         graph_encoder=graph_encoder, graph_context=graph_context,
                         remaining_count_features=remaining_count_features,
                         local_decoder=local_decoder)
        self.coarse_layer_decoder = True
        labels = six_layers(parent)
        self.site_layer_order = tuple(labels.tolist())
        layers = torch.from_numpy(labels)
        order = torch.arange(SITE_COUNT)
        same_layer = layers[:, None] == layers[None, :]
        # Layer geometry comes only from the frozen parent, as does the site order.
        self.register_buffer("site_layers", layers, persistent=False)
        self.register_buffer("layer_matrix", F.one_hot(layers, LAYER_COUNT).float(), persistent=False)
        self.register_buffer("layer_past", (same_layer & (order[None] < order[:, None])).float(),
                             persistent=False)
        self.register_buffer("layer_left", (same_layer & (order[None] >= order[:, None])).sum(1),
                             persistent=False)

        # The same site GRU gets one additional input: the plan's count in this
        # layer. Sites left and ions left refer to this layer rather than the cell.
        self.gru = nn.GRU(self.gru.input_size + 1, hidden_dim, batch_first=True)
        plan_features = condition_dim + latent_dim + LAYER_COUNT + 2
        self.layer_head = nn.Sequential(nn.Linear(plan_features, hidden_dim),
                                        nn.SiLU(), nn.Linear(hidden_dim, LAYER_CAPACITY + 1))

    def _layer_logits(self, context, prefix, remaining, index):
        """Predict one count, scored over the integer counts still feasible."""
        info = torch.cat((context, prefix.to(context.dtype) / LAYER_CAPACITY,
                          remaining.to(context.dtype)[..., None] / SITE_COUNT,
                          index.to(context.dtype).expand_as(remaining)[..., None] / (LAYER_COUNT - 1)),
                         dim=-1)
        logits = self.layer_head(info)
        values = torch.arange(LAYER_CAPACITY + 1, device=context.device)
        minimum = (remaining - LAYER_CAPACITY * (LAYER_COUNT - 1 - index)).clamp_min(0)
        maximum = remaining.clamp_max(LAYER_CAPACITY)
        return logits.masked_fill((values < minimum[..., None]) | (values > maximum[..., None]),
                                  -torch.inf)

    def _teacher_plan(self, plan, c, context):
        index = torch.arange(LAYER_COUNT, device=c.device)
        prefix = plan[:, None, :] * (index[None, :] < index[:, None])
        total = torch.round(c[:, :1] * SITE_COUNT).long()
        remaining = total - prefix.sum(-1)
        logits = self._layer_logits(context[:, None].expand(-1, LAYER_COUNT, -1),
                                    prefix, remaining, index)
        selected = logits.log_softmax(-1).gather(-1, plan[..., None]).squeeze(-1)
        return -selected.sum(-1)

    def _site_inputs(self, context, previous, index, neighbors, allocated, remaining, left):
        sites = previous.shape[1]
        inputs = [previous[..., None], context[:, None].expand(-1, sites, -1),
                  index[..., None], neighbors, allocated[..., None] / LAYER_CAPACITY,
                  remaining[..., None] / LAYER_CAPACITY, left[..., None] / LAYER_CAPACITY]
        return torch.cat(inputs, dim=-1)

    def _teacher_sites(self, x, context, plan):
        batch = len(x)
        allocated = plan[:, self.site_layers].to(x.dtype)
        remaining = allocated - x @ self.layer_past.T.to(x.dtype)
        left = self.layer_left.to(x.dtype)[None].expand(batch, -1)
        index = torch.arange(SITE_COUNT, device=x.device, dtype=x.dtype)[None].expand(batch, -1)
        previous = torch.zeros_like(x) if self.local_decoder else F.pad(x[:, :-1], (1, 0))
        inputs = self._site_inputs(context, previous, index / (SITE_COUNT - 1),
                                  self.graph_context.teacher_features(x), allocated, remaining, left)
        initial = torch.tanh(self.initial_hidden(context))[None]
        if self.local_decoder:
            hidden = initial[:, :, None].expand(-1, -1, SITE_COUNT, -1).reshape(1, batch * SITE_COUNT, -1)
            output, _ = self.gru(inputs.reshape(batch * SITE_COUNT, 1, -1), hidden.contiguous())
            output = output.reshape(batch, SITE_COUNT, -1)
        else:
            output, _ = self.gru(inputs, initial)
        return self.output(output).squeeze(-1), remaining, left

    def layer_counts(self, x):
        """Recover the unique six-component layer plan from each completed mask."""
        return (x @ self.layer_matrix.to(x.dtype)).long()

    def decode_logits(self, z, c, x=None):
        """Conditional site logits given the complete teacher layer plan."""
        if x is None:
            raise ValueError("Teacher site logits require x. Use sample to draw a new mask")
        plan = self.layer_counts(x)
        return self._teacher_sites(x, self._context(z, c), plan)[0]

    def reconstruction(self, x, c, z, exact_count=True):
        if not exact_count:
            raise ValueError("The layered decoder requires an exact count likelihood")
        context = self._context(z, c)
        plan = self.layer_counts(x)
        plan_nll = self._teacher_plan(plan, c, context)
        logits, remaining, left = self._teacher_sites(x, context, plan)
        losses = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
        return plan_nll + (losses * ((remaining > 0) & (remaining < left))).sum(-1)

    @torch.no_grad()
    def sample(self, c, n, z=None, generator=None, uniforms=None, coarse_uniforms=None,
               return_plan=False):
        """Generate with independent streams. Optionally return the sampled plan."""
        batch = len(c)
        total = _counts(n, batch, SITE_COUNT, c.device)
        if (not torch.equal(torch.round(c[:, 0] * SITE_COUNT).long(), total)
                or ((total < 0) | (total > SITE_COUNT)).any()):
            raise ValueError("The requested Li count must be valid and agree with the condition")
        if uniforms is not None and coarse_uniforms is None and generator is None:
            raise ValueError("Paired site uniforms require separate coarse uniforms or a generator")
        for shape, draws in (((batch, SITE_COUNT), uniforms), ((batch, LAYER_COUNT), coarse_uniforms)):
            if draws is not None and (draws.shape != shape or not ((draws >= 0) & (draws < 1)).all()):
                raise ValueError(f"Expected valid [0,1) uniforms of shape {shape}")
        if z is None:
            z = torch.randn((batch, self.latent_dim), device=c.device, dtype=c.dtype, generator=generator)
        if coarse_uniforms is None:
            coarse_uniforms = torch.rand((batch, LAYER_COUNT), device=c.device, dtype=c.dtype,
                                         generator=generator)
        if uniforms is None:
            uniforms = torch.rand((batch, SITE_COUNT), device=c.device, dtype=c.dtype, generator=generator)

        context = self._context(z, c)
        plan = torch.zeros((batch, LAYER_COUNT), device=c.device, dtype=torch.long)
        remaining = total.clone()
        for l in range(LAYER_COUNT):
            index = torch.as_tensor(l, device=c.device)
            logits = self._layer_logits(context, plan, remaining, index)
            cdf = logits.softmax(-1).cumsum(-1)
            choice = (coarse_uniforms[:, l, None] >= cdf).sum(-1)
            # The highest feasible CDF may round below one in FP32.
            choice = choice.minimum(remaining.clamp_max(LAYER_CAPACITY))
            plan[:, l] = choice
            remaining -= choice

        result = c.new_zeros((batch, SITE_COUNT))
        previous = c.new_zeros((batch, 1))
        remaining_by_layer = plan.clone()
        initial = torch.tanh(self.initial_hidden(context))[None]
        hidden = initial
        for i, layer in enumerate(self.site_layer_order):
            left = self.layer_left[i].to(c.dtype).expand(batch, 1)
            remaining = remaining_by_layer[:, layer, None]
            index = c.new_full((batch, 1), i / (SITE_COUNT - 1))
            inputs = self._site_inputs(context, previous, index,
                                       self.graph_context.step_features(result, i)[:, None],
                                       plan[:, layer, None].to(c.dtype), remaining.to(c.dtype), left)
            output, hidden = self.gru(inputs, initial if self.local_decoder else hidden)
            draw = uniforms[:, i, None] < self.output(output).squeeze(-1).sigmoid()
            take = ((remaining == left) | draw) & (remaining > 0)
            result[:, i] = take[:, 0].to(c.dtype)
            remaining_by_layer[:, layer] -= take[:, 0].long()
            if not self.local_decoder:
                previous = result[:, i:i + 1]
        return (result, plan) if return_plan else result
