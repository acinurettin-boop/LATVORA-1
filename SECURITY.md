# Security policy

## Supported versions

Only the latest release receives fixes.

## Reporting a vulnerability

Please report security problems privately through GitHub's
[private vulnerability reporting](https://github.com/0xaci/LATVORA-1/security/advisories/new). Do not open a
public issue for a security problem.

## Notes for users

* Artifacts (`*.rmf`) and checkpoints are loaded with `torch.load(weights_only=True)` and an integrity hash. Still,
  load only files from sources you trust.
* LATVORA does not download data or models and makes no network requests.
* The only weights published by this project are the example files of the
  [weights-crypto-4h-v1 release](https://github.com/0xaci/LATVORA-1/releases/tag/weights-crypto-4h-v1). Compare the
  SHA-256 values in its notes before use.
