import torch
import torch.nn as nn

from bos.perturb import Perturber


def _model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))


def test_restore_is_exact_and_errors_ordered():
    m = _model(); x = torch.randn(4, 256)
    ref = m(x).detach()
    P = Perturber(m)
    errs = {}
    for spec in ["w8", "w4g128", "a8mx", "a4mx", "w4g128+a8mx", "prune0.5"]:
        P.apply(spec)
        errs[spec] = (m(x) - ref).pow(2).mean().item()
        P.restore()
        assert torch.equal(m(x), ref), spec          # weights and hooks fully restored
    assert 0 < errs["w8"] < errs["w4g128"] < errs["w4g128+a8mx"] + 1e-12
    assert errs["a8mx"] < errs["a4mx"]


def test_prune_fraction():
    m = _model(); P = Perturber(m)
    P.apply("prune0.3")
    frac = (m[0].weight == 0).float().mean().item()
    assert abs(frac - 0.3) < 0.01
    P.restore()
    assert (m[0].weight == 0).float().mean().item() < 0.01


def test_skip_and_unknown():
    m = _model(); P = Perturber(m, skip=("0",))
    assert [n for n, _ in P.layers] == ["2"]
    try:
        P.apply("w3x")
        assert False
    except ValueError:
        pass
