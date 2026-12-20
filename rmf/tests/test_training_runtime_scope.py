"""A completed/failed deterministic job must not slow later jobs by leaking Torch settings."""
import pytest
import torch

from rmf import trainer
from test_trainer_options import daily_store, release_cfg, _run, _crash_at, _Crash


def state():
    return (torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(), torch.get_num_threads())


@pytest.fixture(autouse=True)
def restore_runtime():
    previous=state()
    torch.use_deterministic_algorithms(False, warn_only=False)
    torch.set_num_threads(3)
    yield
    torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
    torch.set_num_threads(previous[2])


@pytest.mark.parametrize("ending", ["complete", "epoch_stop", "failure"])
def test_training_restores_runtime_after_every_exit(tmp_path, ending):
    store=daily_store()
    cfg=release_cfg(epochs=2, train__row_stride=8)
    before=state();observed=[]
    hooks={"fit_start":lambda r:observed.append(state())}
    if ending=="epoch_stop":hooks["stop_after_epoch"]=1
    if ending=="failure":hooks["step_end"]=_crash_at(2)
    if ending=="failure":
        with pytest.raises(_Crash):_run(cfg,tmp_path/ending,store,hooks=hooks)
    else:_run(cfg,tmp_path/ending,store,hooks=hooks)
    assert observed==[(True,True,1)]
    assert state()==before, "determinism/thread settings leaked into the next job"


def test_next_nondeterministic_job_keeps_its_ambient_runtime(tmp_path):
    store=daily_store()
    cfg=release_cfg(epochs=1, train__row_stride=8)
    _run(cfg,tmp_path/'first',store)
    cfg['train']['deterministic']=False
    observed=[]
    _run(cfg,tmp_path/'next',store,hooks={"fit_start":lambda r:observed.append(state())})
    assert observed==[(False,False,3)]


def test_strict_caller_determinism_is_not_downgraded(tmp_path):
    torch.use_deterministic_algorithms(True,warn_only=False)
    before=state()
    _run(release_cfg(epochs=1,train__row_stride=8),tmp_path/'strict',daily_store())
    assert state()==before


def test_nested_runtime_scope_restores_each_caller():
    from rmf.training_runtime import preserve_torch_runtime
    before=state()
    with preserve_torch_runtime():
        torch.use_deterministic_algorithms(True,warn_only=True)
        torch.set_num_threads(1)
        outer=state()
        with pytest.raises(RuntimeError), preserve_torch_runtime():
            torch.use_deterministic_algorithms(False)
            torch.set_num_threads(2)
            raise RuntimeError('inner fit failed')
        assert state()==outer
    assert state()==before
