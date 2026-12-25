# Contributing to Ingot

## Licensing of contributions — read this first

Ingot ships under **AGPL-3.0-or-later** (see [`LICENSE`](./LICENSE)).

> **Contributions are made under the Contributor License Agreement in
> [`CLA.md`](./CLA.md)**, which grants me a broad copyright and patent license,
> including the right to sublicense your contribution under any terms and to
> transfer that right along with the project.

**You keep your copyright.** The CLA is a license, not an assignment. Your
contribution stays yours to use, publish, sell, or license to anyone else.

Signing takes one commit: add your entry to
[`.cla/signatures.md`](./.cla/signatures.md) in your first pull request.
Organizations whose employees contribute on company time sign
[`CLA-CORPORATE.md`](./CLA-CORPORATE.md) by email instead. A CLA signed for
Foundry does not cover Ingot.

If you would rather not sign, open an issue describing the change instead of a
pull request.

### Sign your commits (DCO)

Every commit must carry a `Signed-off-by` line certifying the
[Developer Certificate of Origin](https://developercertificate.org/):

```bash
git commit -s -m "scope: summary"
```

Use your real name and the same address as your CLA roster entry; CI matches on
it. These checks run in CI on every pull request, and you can run them first:

```bash
./scripts/check-dco.sh     # every commit signed off, matching its author
./scripts/check-cla.sh     # every author on the CLA roster
./scripts/check-headers.sh # every source file you ADD has SPDX + the @file block
```

CI also runs `public-scan`, a content check for private paths, internal names and
credentials. Its rules are not published, so on a fork pull request a maintainer
runs it instead.

### License header on new files

Every source file (`.c`, `.h`, `.cu`, `.cuh`) starts with the SPDX pair and the
`@file` block; copy it from any file in `ingot/core/`:

```c
/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
```

Do not edit the copyright line on existing files. `git log` and
`.cla/signatures.md` are the record of who wrote what.

## Build and test

```bash
git clone https://github.com/dcherrera/Ingot.git
cd Ingot
make test                # CPU suites (cc, or CC=gcc / CC=clang)
make -C ingot cuda       # K80 kernels and GPU tests (nvcc 11.4, sm_37)
```

Tests use the macros in `ingot/tests/ingot_test.h`. Add a target for a new test
in `ingot/Makefile` and to `test`.

## Pull requests

- **One logical change per PR.** Title `scope: imperative summary`, lowercase
  scope, at most 72 characters; a body of a few lines saying what and why.
- **Exactness is the bar.** Decoding gives back the original bytes. A codec or
  container change keeps every golden hash, or the PR says which format version
  changes and why.
- **A test you call green:** show it can go red. Delete the `.o` and the test
  binary first, or you may be running the old one.
- **Performance claims:** the command, the machine, before and after, and the
  noise floor.
- **GPU:** a change to `ingot/cuda/` or `ingot/codec/` is run on a K80 with
  `ingot/scripts/gpu_check.sh`; the PR names the result.
- Builds clean with `-Wall -Wextra -Werror` under gcc 15 and clang, and runs on
  x86-64-v2 (no AVX).
- No tool, assistant or generator attribution anywhere.

## Reporting bugs

Open an issue with what you expected, what happened, a minimal reproduction, and
your platform and compiler version.
