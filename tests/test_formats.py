"""MX simulators: bit-exact vs Chameleon's MXFP8 path at 8 bits; element grids at 6 and 4 bits."""
import importlib.util
import os
import sys

import pytest
import torch

from bos.formats import E2M1, E2M3, E3M2, E4M3, fp_round, mx_quantize

from conftest import CHAMELEON_ROOT


def _load_chameleon_dfq():
    path = os.path.join(CHAMELEON_ROOT, "src/sdxl-chameleon/generation/dynamic_fake_quant.py")
    if not os.path.exists(path):
        pytest.skip("Chameleon repo not found")
    spec = importlib.util.spec_from_file_location("cham_dfq", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("shape", [(4, 320, 64, 64), (2, 77, 2048), (3, 1000), (5, 7, 33)])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_mxfp8_bit_exact_vs_chameleon(shape, device):
    dfq = _load_chameleon_dfq()
    q = dfq.DynamicTimestepFakeQuantize(num_buckets=10, mx_block_size=32)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=g)
    # heavy tails and wide dynamic range, plus exact zeros and powers of two
    x = x * torch.exp(3 * torch.randn(shape, generator=g))
    x.view(-1)[::97] = 0.0
    x.view(-1)[1::89] = 2.0 ** torch.randint(-20, 20, x.view(-1)[1::89].shape, generator=g).float()
    x = x.to(device)
    ref = q._mx_block_quantize(x.float(), use_fp8=True)
    ours = mx_quantize(x.float(), E4M3, block=32, scale="chameleon")
    assert _bitwise_equal(ref, ours), (ref - ours).abs().max()
    # also through the fp16 dispatch path the runtime uses
    ref16 = q._apply_format(x.half(), dfq.FORMAT_MXFP8_E4M3, 1.0, 0.0)
    ours16 = mx_quantize(x.half(), E4M3, block=32, scale="chameleon")
    # fp16 inputs overflow to inf here; Chameleon then yields NaN for that block, and so must we
    assert _bitwise_equal(ref16, ours16)


def _bitwise_equal(a, b):
    same = (a == b) | (torch.isnan(a) & torch.isnan(b))
    return bool(same.all())


def test_fp_round_e4m3_matches_native_cast():
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("no native fp8")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1 << 16, generator=g) * torch.exp(4 * torch.randn(1 << 16, generator=g))
    x = x.clamp(-448, 448)
    assert torch.equal(fp_round(x, E4M3), x.to(torch.float8_e4m3fn).float())


def _grid(fmt):
    vals = {0.0}
    for e in range(fmt.emin, fmt.emax + 1):
        for m in range(2**fmt.mbits):
            vals.add((1 + m / 2**fmt.mbits) * 2.0**e)
    for m in range(1, 2**fmt.mbits):  # subnormals
        vals.add(m / 2**fmt.mbits * 2.0**fmt.emin)
    return sorted(v for v in vals if v <= fmt.max_value)


@pytest.mark.parametrize("fmt,maxv", [(E2M1, 6.0), (E2M3, 7.5), (E3M2, 28.0)])
def test_element_grid(fmt, maxv):
    assert fmt.max_value == maxv
    grid = torch.tensor(_grid(fmt))
    x = torch.linspace(-1.2 * maxv, 1.2 * maxv, 20001)
    q = fp_round(x, fmt)
    full = torch.cat([-grid.flip(0), grid])
    assert torch.isin(q, full).all()
    # nearest (ties may go either way only at exact midpoints)
    d = (x[:, None] - full[None]).abs().min(1).values
    assert torch.all((q - x).abs() <= d + 1e-6)


def test_ocp_scale_puts_block_max_in_top_binade():
    x = torch.randn(64, 32)
    for fmt in (E2M1, E2M3, E3M2):
        y = mx_quantize(x, fmt, scale="ocp")
        rel = ((y - x).norm() / x.norm()).item()
        assert rel < {4: 0.2, 6: 0.06}[fmt.bits], (fmt.name, rel)
    # 6-bit beats 4-bit on Gaussian data
    e4 = (mx_quantize(x, E2M1) - x).pow(2).mean()
    e6 = (mx_quantize(x, E2M3) - x).pow(2).mean()
    assert e6 < e4
