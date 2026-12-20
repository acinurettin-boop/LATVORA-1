"""Optional branch diagnostics and a compact depth-two signature must preserve the legacy path."""
import pytest
import torch

from rmf import trainer
from rmf.attribution import branch_attribution
from rmf.models.net import Net
from rmf.models.path_signatures import logsig_features, truncated_log_signature
from test_full_hybrid import OUT, inputs  # noqa: F401


@pytest.mark.parametrize("mode,hidden", [("self", 256), ("relational", 0), ("relational", 256)])
def test_explanations_are_separate_from_trainer_saturation(inputs, mode, hidden):
    cfg, raw = inputs
    cfg = cfg.replace(mode=mode, rel_hidden=hidden, loc_own=True, regime_head=True,
                      rel_norm_readout=bool(hidden), rel_dropout=0.)
    torch.manual_seed(11)
    net = Net(cfg, lookback=64).eval()
    b = trainer.batch_to_torch(raw, "cpu")
    b["xs_n"].fill_(cfg.rel_min_peers)
    bounded = {}
    actual = net(b, branch_terms=bounded)
    assert set(bounded) == ({"loc_enc", "xs_R"} if mode == "relational" and hidden else {"loc_enc"})
    state = torch.get_rng_state()
    terms = branch_attribution(net, b)
    assert torch.equal(state, torch.get_rng_state())
    assert terms.keys() >= {"loc_own", "scale_enc", "regime_loc", "regime_scale", "loc_enc"}
    assert ("xs_B" in terms) == (mode == "relational")
    assert ("xs_R" in terms) == (mode == "relational" and bool(hidden))
    if mode == "relational":
        total = net._xs_inputs(b)[0]
        torch.testing.assert_close(terms["xs_B"] + terms.get("xs_R", 0.), total)
    again = net(b)
    for key in OUT:
        assert torch.equal(actual[key], again[key])
    for v in terms.values():
        assert v.shape == b["queries"].shape[:2]
        assert not v.requires_grad and torch.isfinite(v).all()


def test_independent_brackets_and_physical_duration():
    x = torch.randn(13, 8, 3, dtype=torch.double, requires_grad=True)
    legacy = truncated_log_signature(x, 2)
    small = truncated_log_signature(x, 2, hall_basis=True)
    assert legacy.shape[-1] == 12
    torch.testing.assert_close(small, legacy[:, [0, 1, 2, 4, 5, 8]])
    assert torch.isfinite(torch.autograd.grad(small.square().sum(), x)[0]).all()
    r = x[..., 0]
    mask = torch.ones_like(r, dtype=torch.bool)
    assert logsig_features(r, mask).shape[1] == 12
    y = logsig_features(r, mask, hall_basis=True)
    assert y.shape[1] == 6
    torch.testing.assert_close(y[:, 0].atanh() * 4, r.new_full((len(r),), 8 / 21))
    with pytest.raises(ValueError):
        truncated_log_signature(x, 3, hall_basis=True)


def test_compact_readout_has_gradients_and_legacy_shape_is_unchanged(inputs):
    cfg, raw = inputs
    batch = trainer.batch_to_torch(raw, "cpu")
    for kind, width in [("", 4), ("logsig", 16), ("logsig_lyndon", 10)]:
        spec = cfg.replace(path_signature_scale=True, path_signature_kind=kind)
        net = Net(spec, lookback=64).eval()
        weight = next(p for n, p in net.named_parameters() if n.endswith("path_signature_weight"))
        assert weight.shape == (width, 2)
        net(batch)["scale_mult"].sum().backward()
        assert torch.isfinite(weight.grad).all()
        if kind:
            assert weight.grad[4:].abs().sum() > 0
