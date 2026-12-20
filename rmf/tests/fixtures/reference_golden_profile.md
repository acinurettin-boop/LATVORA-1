# Pilot B numeric reference

`test_records.py::test_default_flow_keeps_the_reference_runtime_model_id` trains from scratch with the current source and
compares the result for exact equality with the model id `2f89f87c…` of the released `latvora-v1.9.1` tag, in the same
CPU environment. `reference_golden_profile.json` records the processor, the CPU instruction-set capability, the hash of
the Torch CPU library, the numeric dependencies and the thread settings. Only the `runtime` field decides whether the
environment matches.

An earlier rerun of the same synthetic training with older sources gave the historical id
`da5b268f…`. A later change corrected the loss and gradient arithmetic. The configuration and the supported
queries stayed the same; the bits of 62 of 66 tensors and the calibration changed. The largest absolute tensor
difference was below 2.39e-7.

In a matching environment the fixed-id check runs automatically. In other environments only this check is skipped, and
the mismatching environment fields are named. `RMF_REFERENCE_GOLDEN=1` makes the match mandatory: a mismatch fails the
test before the reference training starts. The portable configuration, same-environment paired model id, provenance
neutrality and v1 serialisation checks keep running.

Run from the repository root, in a PowerShell window with the verified Python environment active:

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:RMF_REFERENCE_GOLDEN = '1'
python -B -c "import sys, torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); sys.path.insert(0, 'rmf/src'); import pytest; raise SystemExit(pytest.main(['-q', 'rmf/tests/test_records.py::test_default_flow_keeps_the_reference_runtime_model_id']))"
```
