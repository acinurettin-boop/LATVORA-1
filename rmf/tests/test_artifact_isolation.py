"""Prediction in an application with its own numerical settings."""
import pytest
import torch

from rmf import api, evaluate
from test_state_serving import rel, _rel_cut
from test_relational_training import ASOF, sid




def test_predict_inside_caller_autocast(rel):
    mem = evaluate.load_member(rel["art"], torch.device("cpu"))
    cut = _rel_cut(rel, -1, ASOF)
    def issue():
        row = api.predict(mem, cut, [sid("XA0")], None, asof=ASOF, issued_at=ASOF,
                          queries=[api.Query(0,1)], device="cpu")[0]
        assert row.status == "OK"
        return row.numbers
    expected = issue()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert issue() == expected
        assert torch.is_autocast_enabled("cpu")
