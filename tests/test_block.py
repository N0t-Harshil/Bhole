import torch

from bhole.block import BholeBlock, BholeStack, RMSNorm


def _mask(lens, T):
    return torch.arange(T)[None] < torch.tensor(lens)[:, None]


def test_block_shape():
    b = BholeBlock(64)
    x = torch.randn(3, 50, 64)
    assert b(x, _mask([50, 40, 10], 50)).shape == (3, 50, 64)


def test_padding_invariance():
    torch.manual_seed(0)
    s = BholeStack(2, 64).eval()
    x = torch.randn(1, 30, 64)
    xp = torch.cat([x, torch.randn(1, 20, 64)], 1)
    y = s(x, _mask([30], 30))
    yp = s(xp, _mask([30], 50))
    assert torch.allclose(y, yp[:, :30], atol=1e-5)


def test_locality():
    torch.manual_seed(0)
    b = BholeBlock(64, window=32).eval()
    x = torch.randn(1, 300, 64)
    x2 = x.clone(); x2[0, 0] += 5
    m = _mask([300], 300)
    y, y2 = b(x, m), b(x2, m)
    assert torch.allclose(y[0, 200], y2[0, 200], atol=1e-6)
    assert not torch.allclose(y[0, 1], y2[0, 1], atol=1e-4)


def test_param_count():
    n = sum(p.numel() for p in BholeBlock(176).parameters())
    assert abs(n - 14.5 * 176 * 176) / (14.5 * 176 * 176) < 0.10


def test_conditioning_changes_output():
    torch.manual_seed(0)
    b = BholeBlock(64, cond_dim=16).eval()
    for m in b.modules():  # cond projections start at zero (identity); simulate training
        if isinstance(m, RMSNorm) and m.cond is not None:
            torch.nn.init.normal_(m.cond.weight, std=0.1)
    x = torch.randn(2, 20, 64)
    m = _mask([20, 20], 20)
    c1, c2 = torch.randn(2, 16), torch.randn(2, 16)
    assert not torch.allclose(b(x, m, c1), b(x, m, c2))


def test_rmsnorm_conditional_starts_as_identity_scale():
    n = RMSNorm(8, cond_dim=4)
    x = torch.randn(2, 5, 8)
    assert torch.allclose(n(x, torch.zeros(2, 4)), RMSNorm(8)(x), atol=1e-6)


def test_loops_share_weights_and_change_output():
    torch.manual_seed(0)
    s1, s2 = BholeStack(2, 64).eval(), BholeStack(2, 64, loops=2).eval()
    s2.load_state_dict(s1.state_dict())  # same parameters, same names
    assert sum(p.numel() for p in s1.parameters()) == sum(p.numel() for p in s2.parameters())
    x, m = torch.randn(1, 30, 64), _mask([30], 30)
    assert s2(x, m).shape == (1, 30, 64)
    assert not torch.allclose(s1(x, m), s2(x, m))
