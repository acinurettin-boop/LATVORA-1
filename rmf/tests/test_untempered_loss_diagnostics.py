"""A smaller robust objective must not masquerade as a smaller density NLL."""
import copy
import json

import pytest
import torch

from rmf import trainer as T
from rmf.artifact import load_artifact
from rmf.horizon_loss_diagnostics import HorizonLossDiagnostics
from rmf.loss_diagnostics import LossDiagnostics
from test_trainer import world, make_cfg, WEIGHTS


def test_raw_density_score_masks_invalid_cells_and_survives_resume():
    raw = torch.tensor([[2., 1000., float('nan')]], dtype=torch.float64)
    valid = torch.tensor([[True, True, False]])
    tempered = raw > 40.
    d = LossDiagnostics('cpu')
    d.observe_untempered(raw, valid, torch.tensor(250.5), tempered)
    record = d.report(2)['untempered']
    assert record == {'valid_labels': 2, 'coverage_fraction': 1., 'mean_nll': 501.,
                      'weighted_nll': 250.5, 'max_valid_nll': 1000., 'tempered_valid_labels': 1}
    r = LossDiagnostics('cpu', d.snapshot())
    r.observe_untempered(raw, valid, torch.tensor(250.5), tempered)
    assert r.report(4)['untempered'] == {**record, 'valid_labels': 4, 'tempered_valid_labels': 2}
    json.dumps(r.snapshot(), allow_nan=False)
    empty = LossDiagnostics('cpu')
    empty.observe_untempered(raw, torch.zeros_like(valid), torch.tensor(0.), tempered)
    json.dumps(empty.snapshot(), allow_nan=False)
    assert LossDiagnostics('cpu', empty.snapshot()).report(0)['untempered']['max_valid_nll'] is None


def test_old_checkpoint_marks_new_raw_statistics_as_partial():
    old = LossDiagnostics('cpu').snapshot()
    assert 'untempered' not in old
    d = LossDiagnostics('cpu', old)
    d.observe_untempered(torch.tensor([[1000.]]), torch.tensor([[True]]), torch.tensor(500.), torch.tensor([[True]]))
    assert d.report(4)['untempered']['coverage_fraction'] == .25


def test_horizon_raw_statistics_preserve_old_checkpoint_and_duplicate_queries():
    d = HorizonLossDiagnostics()
    z = torch.tensor([[1., 2., float('nan')]])
    v = torch.tensor([[True, True, False]])
    raw = torch.tensor([[2., 1000., float('nan')]])
    nll = torch.tensor([[2., 70., float('nan')]])
    d.observe([1,1,1],[5,5,5],v,z,nll,z,None,.5,1.5)
    old = d.snapshot()
    assert '_untempered' not in old
    d = HorizonLossDiagnostics(old)
    d.observe([1,1,1],[5,5,5],v,z,nll,z,None,.5,1.5,raw_nll=raw,tempered=raw>40)
    cell = d.report()['1,5']
    assert cell['max_valid_nll'] == 70.
    assert cell['untempered'] == {'valid_labels':2,'coverage_fraction':.5,'weighted_nll':250.5,
                                 'max_valid_nll':1000.,'tempered_valid_labels':1}
    assert HorizonLossDiagnostics(d.snapshot()).report() == d.report()


@pytest.mark.parametrize('seed',[11,23,47])
def test_native_raw_diagnostics_do_not_change_learning(world,tmp_path,seed):
    description,store = world
    cfg = make_cfg(description,epochs=1,train__seed=seed,train__nll_soft_cap=3.,train__nll_tail_tau=2.)
    before = T.train(copy.deepcopy(cfg),tmp_path/'before',device='cpu',weights=WEIGHTS,store=store)
    cfg['train']['loss_diagnostics'] = True
    cfg['train']['loss_horizon_diagnostics'] = True
    after = T.train(copy.deepcopy(cfg),tmp_path/'after',device='cpu',weights=WEIGHTS,store=store)
    a,b = [load_artifact(tmp_path/p/'model.rmf') for p in ('before','after')]
    assert a.tensors.keys() == b.tensors.keys()
    assert all(a.tensors[k].tobytes() == b.tensors[k].tobytes() for k in a.tensors)
    assert before['selection'] == after['selection']
    assert before['history'][0]['train_loss'] == after['history'][0]['train_loss']
    diag = after['history'][0]['loss_diagnostics']
    raw = diag['untempered']
    assert raw['coverage_fraction'] == 1.
    assert raw['max_valid_nll'] >= diag['max_valid_nll']
    cells = after['history'][0]['horizon_loss_diagnostics']
    assert sum(c['untempered']['valid_labels'] for c in cells.values()) == raw['valid_labels']
    assert max(c['untempered']['max_valid_nll'] for c in cells.values()) == raw['max_valid_nll']
    assert sum(c['untempered']['tempered_valid_labels'] for c in cells.values()) == raw['tempered_valid_labels']
