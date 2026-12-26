## What this changes

<!-- One logical change. A few lines: what, and why. -->

## Evidence

<!-- Exactness: golden hashes unchanged, or which format version changes and why.
Performance: the command, the machine, before/after, and the noise floor.
Untested? Say so. -->

## Checklist

- [ ] **I license this contribution under the CLA in [`CLA.md`](../CLA.md)**; my entry
      is in [`.cla/signatures.md`](../.cla/signatures.md). I keep my copyright.
- [ ] Every commit signed off (`git commit -s`): `./scripts/check-dco.sh`
- [ ] `make test` passes; zero warnings under `-Wall -Wextra`
- [ ] New files carry the SPDX pair and the `@file` header block
- [ ] Touches `ingot/cuda/` or `ingot/codec/`: `ingot/scripts/gpu_check.sh` ran on a K80 die at the
      PR head (job id and `result.txt` in the body), or this PR touches neither
