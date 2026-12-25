# Ingot

Exact model file compression. An `.ingot` file decodes to the original model file, byte for
byte (same sha256): BF16 safetensors at about 10.5 bits per weight, GGUF quants (Q8_0, K-quants)
smaller as well. Files decode as a stream, so a downloader can rebuild the original while the
`.ingot` arrives. Also here: IngotTS (compressed training-data shards with our own Zstandard
decoder) and the K80 (sm_37) CUDA kernels that decode `.ingot` tensors on the GPU at load.

Details, the CLI and the library: [`ingot/README.md`](ingot/README.md). Format:
[`ingot/FORMAT.md`](ingot/FORMAT.md).

## Build and test

```
make                   # the CLI (ingot/build/ingot)
make test              # C suites + CLI checks (CC=gcc or CC=clang)
make -C ingot cuda     # CUDA kernels and GPU tests (nvcc 11.4, sm_37)
```

Plain C11, no dependencies. The code lives under `ingot/`; the repository root is the include
root (`#include "ingot/core/..."`). Projects that use Ingot add it as a submodule at
`third_party/ingot` and pass `-Ithird_party/ingot`.

## History

Ingot was developed in [Foundry](https://github.com/dcherrera/Foundry) and moved here with its
full history. Foundry's `ingot/` is frozen at 42d7c5b0 and stays there as the record; all new
work happens in this repository.

## License

AGPL-3.0-or-later ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Contributions under the CLA in
[`CLA.md`](CLA.md) with a DCO sign-off; see [`CONTRIBUTING.md`](CONTRIBUTING.md).
