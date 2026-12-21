import torch

from ocean_emulators.utils.sensitivity import jacobian_block_norms


def toy_network():
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3, padding=1),
        torch.nn.Tanh(),
        torch.nn.Conv2d(4, 2, 3, padding=1),
    ).double()
    x = torch.randn(1, 3, 4, 5, dtype=torch.float64)
    return net, x


def exact(net, x, groups, in_mask):
    jac = torch.autograd.functional.jacobian(net, x)[0, :, :, :, 0]  # (out, in)
    return torch.stack(
        [
            torch.where(
                in_mask, (jac**2 * g[..., None, None, None]).sum((0, 1, 2)), 0.0
            )
            for g in groups
        ]
    )


def test_basis_probes_give_the_exact_jacobian_norms():
    net, x = toy_network()
    groups = [torch.zeros(2, 4, 5, dtype=torch.bool) for _ in range(2)]
    groups[0][0] = True
    groups[1][1, :2] = True
    in_mask = torch.ones(3, 4, 5, dtype=torch.bool)
    in_mask[2, 0] = False
    n = 2 * 4 * 5
    basis = torch.eye(n, dtype=torch.float64).view(n, 2, 4, 5) * n**0.5
    maps, totals = jacobian_block_norms(net, x, groups, in_mask, basis)
    want = exact(net, x, groups, in_mask)
    torch.testing.assert_close(maps, want)
    torch.testing.assert_close(totals.mean(0), want.flatten(2).sum(2))
    assert torch.all(maps[:, 2, 0] == 0)


def test_random_probes_estimate_the_jacobian_norms():
    net, x = toy_network()
    groups = [torch.ones(2, 4, 5, dtype=torch.bool)]
    in_mask = torch.ones(3, 4, 5, dtype=torch.bool)
    gen = torch.Generator().manual_seed(1)
    maps, _ = jacobian_block_norms(net, x, groups, in_mask, 4000, gen)
    want = exact(net, x, groups, in_mask)
    per_channel, want_channel = maps.sum((2, 3)), want.sum((2, 3))
    torch.testing.assert_close(per_channel, want_channel, rtol=0.05, atol=0)
