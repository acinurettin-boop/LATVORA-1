"""Trainer hardening: explicit refusals and exact helper equivalences."""
import copy

import numpy as np
import pytest

from rmf import trainer as T


def test_rng_state_copy_is_independent_and_exact():
    g = np.random.default_rng(7)
    g.random(3)
    st = g.bit_generator.state
    cp = T._rng_state_copy(st)
    assert cp == copy.deepcopy(st) and cp is not st and cp["state"] is not st["state"]
    g2 = np.random.default_rng()
    g2.bit_generator.state = cp
    assert g2.random(5).tolist() == g.random(5).tolist()
    other = {"bit_generator": "MT19937", "state": {"key": np.arange(3), "pos": 1}}
    assert T._rng_state_copy(other)["state"]["key"] is not other["state"]["key"]


def test_prefetch_delivers_in_order_and_reraises():
    with T._Prefetch(lambda: iter(range(10))) as pf:
        assert list(pf) == list(range(10))

    def bad():
        yield 1
        raise RuntimeError("producer error")
    with T._Prefetch(bad) as pf:
        assert next(pf) == 1
        with pytest.raises(RuntimeError, match="producer error"):
            next(pf)
        with pytest.raises(StopIteration):
            next(pf)


def test_main_refuses_malformed_tags(tmp_path):
    with pytest.raises(SystemExit) as exc:
        T.main(["--config", "x.json", "--out", str(tmp_path / "o"), "--device", "cpu", "--tag", "noequals"])
    assert exc.value.code == 2
    assert not (tmp_path / "o").exists()


def test_empty_anchor_array_has_no_max_asof():
    with pytest.raises(ValueError, match="empty"):
        T.AnchorArray([], [], [], []).max_asof()


def test_out_dir_that_is_a_file_is_refused(tmp_path):
    f = tmp_path / "file"
    f.write_text("x")
    with pytest.raises(NotADirectoryError):
        T._check_out_dir(f, resume=False)


def test_optimizer_state_must_be_a_mapping_with_its_keys():
    with pytest.raises(ValueError, match="mapping"):
        T._validate_optimizer_state(None, None, [1, 2])
    with pytest.raises(ValueError, match="lacks"):
        T._validate_optimizer_state(None, None, {"state": {}})


def test_calibrated_cell_grouping_matches_the_mask_loop():
    rng = np.random.default_rng(0)
    d = rng.integers(0, 3, 200)
    h = rng.choice([1, 3, 12], 200)
    crps = rng.random(200)
    cells, inv = np.unique(np.column_stack((d, h)), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    new = {(int(a), int(b)): float(crps[inv == j].mean()) for j, (a, b) in enumerate(cells)}
    old = {}
    for a, b in sorted({(int(x), int(y)) for x, y in zip(d, h)}):
        old[(a, b)] = float(crps[(d == a) & (h == b)].mean())
    assert list(new) == list(old) and new == old
