"""Input sensitivity of a network: squared Frobenius norms of blocks of its Jacobian.

For an output group G (a set of output values) and one input value x_j, the sensitivity
is sum_{i in G} (dy_i / dx_j)^2. It is estimated with random probes: for v ~ N(0, I) on
the outputs of G, the gradient of v . y has E[(d(v . y) / dx_j)^2] = sum_{i in G}
(dy_i / dx_j)^2. One backward pass per probe and group gives the whole input field.
"""

from collections.abc import Callable, Sequence

import torch


def jacobian_block_norms(
    f: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    out_groups: Sequence[torch.Tensor],
    in_mask: torch.Tensor,
    probes: int | torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sensitivity of each output group to each input value.

    Args:
        f: The network, (1, C_in, ...) -> (1, C_out, ...).
        x: One input, (1, C_in, ...).
        out_groups: One boolean mask (C_out, ...) per group, selecting its outputs.
        in_mask: Boolean (C_in, ...); inputs outside it get sensitivity 0 (e.g. land).
        probes: Number of N(0, 1) probes, or the probe vectors themselves
            (P, C_out, ...), used for every group after masking. Explicit probes must
            satisfy mean(v v^T) = I for an exact result (e.g. sqrt(P) times a basis).
        generator: Random generator for the probes.

    Returns:
        maps: (n_groups, C_in, ...) estimate of sum_{i in G} (dy_i / dx_j)^2, float64.
        totals: (P, n_groups, C_in) the same summed over the input field, for each probe
            separately (their spread gives the error of the estimate).
    """
    x = x.detach().requires_grad_(True)
    y = f(x)
    if y.shape[0] != 1 or x.shape[0] != 1:
        raise ValueError("one input at a time")
    n_probes = probes if isinstance(probes, int) else probes.shape[0]
    groups = [g.to(y.device) for g in out_groups]
    for g in groups:
        if g.shape != y.shape[1:]:
            raise ValueError(
                f"group mask {tuple(g.shape)} != output {tuple(y.shape[1:])}"
            )
    keep = in_mask.to(x.device)
    maps = torch.zeros(
        (len(groups), *x.shape[1:]), dtype=torch.float64, device=x.device
    )
    totals = torch.zeros(
        (n_probes, len(groups), x.shape[1]), dtype=torch.float64, device=x.device
    )
    for p in range(n_probes):
        if isinstance(probes, int):
            v_all = torch.randn(
                y.shape[1:], generator=generator, device=y.device, dtype=y.dtype
            )
        else:
            v_all = probes[p].to(y)
        for k, g in enumerate(groups):
            v = torch.where(g, v_all, 0.0)
            (grad,) = torch.autograd.grad((y[0] * v).sum(), x, retain_graph=True)
            sq = torch.where(keep, grad[0], 0.0).double() ** 2
            maps[k] += sq
            totals[p, k] = sq.flatten(1).sum(1)
    return maps / n_probes, totals
