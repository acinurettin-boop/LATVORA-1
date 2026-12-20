# Security policy

## Supported versions

Only the latest release receives fixes.

## Reporting a vulnerability

Please report security problems privately through GitHub's
[private vulnerability reporting](https://github.com/acinurettin-boop/LATVORA-1/security/advisories/new). Do not open a
public issue for a security problem.

## Notes for users

* Artifacts (`*.rmf`) and checkpoints are loaded with `torch.load(weights_only=True)` and an integrity hash. Still,
  load only files from sources you trust.
* LATVORA does not download data or models and makes no network requests.
* No trained weights are distributed by this project. A file presented as official LATVORA weights does not come
  from this repository.
