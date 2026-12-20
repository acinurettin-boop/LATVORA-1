"""Dense calibration must preserve rows, masks and target ordering."""
import numpy as np
import pytest
import torch

from rmf import _pit_crps as pit
from rmf.models import _eval_peer_tcn_research as peers


@pytest.mark.parametrize("seed", [11, 23, 47])
def test_394_peer_chunks_match_bitwise_reference(seed):
    from test_eval_peer_tcn_research import _tcn
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 394, 7, 3, generator=generator)
    x[:, 1] = x[:, 0]
    x[:, 0, 0, 0], x[:, 1, 0, 0] = 0., -0.
    rows = x.repeat(32, 1, 1, 1).flatten(0, 1)
    inputs = (rows, torch.ones(len(rows), 7, dtype=torch.bool),
              torch.zeros(len(rows), 2), torch.zeros(len(rows), 5, dtype=torch.long))
    encoder = _tcn()
    ref = []
    with torch.no_grad():
        for a in range(0, len(rows), 4096):
            part = tuple(t[a:a+4096] for t in inputs)
            keys = [v.numpy().tobytes() for v in part[0]]
            order = list(dict.fromkeys(keys))
            first = [keys.index(k) for k in order]
            ranks = {k:i for i, k in enumerate(order)}
            inverse = [ranks[k] for k in keys]
            assert peers._representatives(part) == (first, inverse)
            ref.append(encoder.encode(*(v[first] for v in part), chunk=4096)[inverse])
        got = peers.encode_eval_peers(encoder, *inputs, chunk=4096, model_training=False)
    assert torch.equal(got, torch.cat(ref))


def test_panel_matches_keep_row_order_and_side_with_empty_rows():
    prev = (np.array([0, 0, 2, 2, 4]), np.array([-1., 0., -1., 0., 0.]),
            np.array([0., 1., 0., 1., 1.]), np.array([True, False, True, False, False]))
    row = np.array([0, 1, 2, 2, 3, 4])
    start = np.array([0., 0., -1., 0., 0., 0.])
    end = np.array([1., 1., 0., .5, 1., 1.])
    matched, indices = pit._matching_panels(prev, row, start, end, np.array([1., 0., 0., 0., 0.]))
    np.testing.assert_array_equal(matched, [2, 5])
    np.testing.assert_array_equal(indices, [2, 4])
