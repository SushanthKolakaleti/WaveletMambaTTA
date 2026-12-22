import torch

from common import Refiner, build, count_parameters


def influence(name):
    """Positions whose input changes the mixer output at position 27."""
    torch.manual_seed(1)
    refiner = Refiner(name, 256, 64)
    q = torch.randn(1, 8, 8, 32, requires_grad=True)
    refiner.mix(q).flatten(1, 2)[0, 27].sum().backward()
    return set(torch.nonzero(q.grad.flatten(1, 2)[0].abs().sum(1) > 0).flatten().tolist())


def test_mamba_variants_have_equal_initial_weights():
    states = [build(n, 3, "cpu").state_dict() for n in ("mamba", "mamba_shuffled", "mamba_local", "mamba_original")]
    assert all(torch.equal(states[0][k], s[k]) for s in states[1:] for k in states[0])


def test_only_the_scans_exchange_information():
    assert influence("mamba_local") == {27}
    assert len(influence("mamba")) == len(influence("mamba_shuffled")) == 64


def test_shuffled_with_identity_order_equals_mamba():
    a, b = build("mamba", 3, "cpu"), build("mamba_shuffled", 3, "cpu")
    q = torch.randn(1, 32, 32, 32)
    assert not torch.allclose(a.mix(q), b.mix(q))
    b.permutation = torch.arange(1024)
    assert torch.allclose(a.mix(q), b.mix(q))


def test_zero_start_and_matched_budget():
    bands = [torch.randn(1, 256, 32, 32) for _ in range(4)]
    sizes = {}
    for n in ("mamba", "mamba_shuffled", "mamba_local", "linear", "cnn"):
        refiner = build(n, 0, "cpu")
        assert all(torch.equal(x, y) for x, y in zip(refiner(bands), bands))
        sizes[n] = count_parameters(refiner)
    assert sizes == {"mamba": 76448, "mamba_shuffled": 76448, "mamba_local": 76448, "linear": 76120, "cnn": 75840}
