# Atlas-Nomad-Research

Research notes, draft specifications and workflow templates for ternary weight packing and edge-AI deployment concepts.

> **Repository status (verified 2026-12-31):** This repository is a **documentation and draft collection** plus a minimal reference `atlas_packer.py` (synthetic 2-bit ternary packing benchmark). It contains **no `proposals/` directory** and no runnable agent system. Executable prototype scripts from the April 2026 experiment live in the [`BitNet` fork](https://github.com/xxxn3m3s1sxxx/BitNet) under `utils/`, and active TQ1.0 packing/inference experiments live in [`ATLAS-TQ1_0`](https://github.com/xxxn3m3s1sxxx/ATLAS-TQ1_0).

## Mission

Explore compact representations of ternary neural network weights (`{-1, 0, +1}`) for memory-constrained and edge deployment scenarios.

## Core Topics

### 1. ATLAS Packer (minimal reference + external prototype scripts)
Bit-native packing of ternary weights into 2-bit codes (4 values per byte). This repo includes a minimal `atlas_packer.py` reference (synthetic benchmark / roundtrip check); the larger experiment scripts live externally.

Corrected raw-weight payload math for a 1.58B-parameter ternary model (weights only, **before** block scales, metadata or GGUF headers — see [docs/atlas_packer.md](docs/atlas_packer.md) for details):

| Format | Bits / value | Raw payload for 1.58B weights | Factor vs FP32 (6.32 GB) | Factor vs FP16 (3.16 GB) |
|---|---:|---:|---:|---:|
| FP32 (reference) | 32 | 6.32 GB | 1× | — |
| FP16 / BF16 (reference) | 16 | 3.16 GB | 2× | 1× |
| 8-bit integer | 8 | 1.58 GB | 4× | 2× |
| **2-bit packed (4 values / byte)** | **2** | **0.395 GB** | **16×** | **8×** |

The earlier wording in this README (`4x compression` and `6.32GB → 1.58GB` next to `2-bit packed`) mixed 8-bit and 2-bit arithmetic: `1.58 GB` for 1.58B values is **1 byte (8 bits) per value**, which is 4× against FP32 and 2× against FP16. True 2-bit packing gives `0.395 GB` (16× against FP32, 8× against FP16).

Lossless packing of already-ternary values is distinct from quantizing arbitrary FP16 weights to `{-1, 0, +1}` — the latter is **lossy quantization**.

### 2. NOMAD-1 (design concept only)
An earlier concept outline described a 237-node knowledge graph with specialized agent roles (Scout, Scholar, Builder, Healer, Goose) and environment separation ideas ("Migration Shield").

**Audit note:** None of that agent/knowledge-graph code exists in this repository, and the previous README's live-looking status table (`RAM 11.9GB (76%)`, `Mode FIELD (USB)`, `Nodes 237`) was unverifiable from repository contents and has been removed. Treat these items as historical design notes, not measurements of running software shipped here.

### 3. Deep Audit Framework (concept only)
Concept title for automated model inspection; no audit framework implementation is included in this repository.

## Actual Repository Contents

Files tracked in this repository (`git ls-files`):

| Path | Purpose and status |
|---|---|
| `README.md` | This file |
| `LICENSE` | MIT License |
| `atlas_packer.py` | Minimal reference implementation (2-bit payload packing, 4 values/byte) with `benchmark synthetic` CLI for local/workflow smoke checks |
| `docs/atlas_packer.md` | Draft technical specification of 2-bit ternary encoding/packing and intended Python API |
| `PULL_REQUEST_template.md` | Draft PR description from the April 2026 prototype. Stored at repo root (not `.github/PULL_REQUEST_TEMPLATE.md`), so GitHub does not apply it automatically as a PR template |
| `workflows/bitnet-test.yml` | Reference CI draft (not `.github/workflows/`; not executed by GitHub Actions from this path) |
| `workflows/heartbeat.yml` | Reference CI draft (not `.github/workflows/`; not executed by GitHub Actions from this path) |

Note: `proposals/` does **not** exist in this repository.

## Python API validation

- `pack_ternary(values)` accepts integer values in `{-1, 0, +1}` only (`numbers.Integral`, excluding `bool`/`np.bool_`). Floats, strings, booleans, and out-of-range integers raise `ValueError("non-ternary value: ...")` before packing. Quantize float weights with `quantize_ternary` first.
- `quantize_ternary(values, threshold=0.1)` requires `threshold >= 0` (otherwise `ValueError`); comparisons are strict (`> threshold` / `< -threshold`).
- `compression_ratio_fp32(original_count, packed)` requires `original_count >= 1` and non-empty `packed` (otherwise `ValueError`); ratio is payload-only `(original_count * 4) / len(packed)`.
- `unpack_ternary(data, count)` requires `count >= 0` and enough payload bytes; code `0b11` decodes to `0` (reserved/unused). Padding uses ternary `0` (`0b01`), not `0b11`.

## Audit Findings on the Included Drafts (reproduced 2026-12-31 on master; D2 fixes merged on master)

The items below describe issues that were reproduced on `master` before the D2 fix was merged. They are kept as historical audit notes; the current `master` state is listed in **Current state (verified on master)**.

Historical findings (pre-D2):
1. **`workflows/*.yml` were not in the GitHub Actions path and their triggers did not target `master`:** GitHub Actions only loads workflows from `.github/workflows/`. The draft files lived under `workflows/` and their triggers targeted `main`/`develop` instead of `master`.
2. **Both YAML files were syntactically invalid as committed:** Embedded Python lines inside `run: |` blocks started at column 0, terminating the YAML block scalar early. `yaml.safe_load` raised `yaml.scanner.ScannerError` on both files.
3. **`workflows/heartbeat.yml` inline Python failed on its own test data and used 32-bit packing:** the test data included non-ternary values (`0.5`, `-0.3`) while asserting detection would pass; the inline packer stored 4 codes in a 32-bit integer (8 bits/value, not 2 bits/value); and it installed `struct` from PyPI even though `struct` is a Python standard-library module.
4. **`workflows/bitnet-test.yml` imported a missing module:** it imported `atlas_packer` before that module existed in the repository and used a ratio threshold calibrated for 1 byte/value.
5. **Where working prototype functions actually existed:**
   In the [`BitNet` fork (`main`)](https://github.com/xxxn3m3s1sxxx/BitNet), [`utils/atlas_ternary_packer.py`](https://github.com/xxxn3m3s1sxxx/BitNet/blob/main/utils/atlas_ternary_packer.py) implements `quantize_ternary`, `pack_ternary` and `unpack_ternary` using 1 byte per 4 codes (real 2-bit packing). Executing that file directly (`python utils/atlas_ternary_packer.py`) exits 0 and prints:
   ```text
   Original: 32 bytes (8 x float32)
   Packed:   2 bytes (8 x 2-bit)
   Compression: 16.0x
   Round-trip OK: True
   ```
   Note that this `16.0x` is measured against **float32** test input (against float16 input the same packing is **8x**), and the file's own module docstring still says `4x` - another leftover inconsistency.

   Its companion script [`utils/atlas_tq1_0_validation.py`](https://github.com/xxxn3m3s1sxxx/BitNet/blob/main/utils/atlas_tq1_0_validation.py) reports `Memory Reduction: 87.50%` (float16 to 2-bit = 8x, correct for raw weight payload) and `"BIT-EXACT RECONSTRUCTION SUCCESSFUL"`, **but** it checks `np.array_equal(ternary, restored)` - equality with the already-quantized ternary values, **not** with the original float16 weights. Converting general float16 weights to `{-1, 0, +1}` is lossy. Also, despite its filename/log label, this script packs 4 codes per byte (2 bits/value) and is **not** llama.cpp's `TQ1_0` block format (which packs 5 trits per byte in base 3, ~1.6 bit/trit plus block scales).

**Current state (verified on master):**
- `workflows/bitnet-test.yml` and `workflows/heartbeat.yml` parse with `yaml.safe_load` and use `master`/PR triggers. The inline Python blocks are valid, `struct` is not installed from PyPI, and the heartbeat test uses non-ternary input as a false case.
- `workflows/bitnet-test.yml` imports `quantize_ternary, pack_ternary, unpack_ternary, compression_ratio_fp32` from `atlas_packer.py` and runs `python atlas_packer.py benchmark synthetic --count 10000 --seed 0`.
- `atlas_packer.py` exists in the repository root and provides `quantize_ternary`, `pack_ternary`, `unpack_ternary`, `compression_ratio_fp32`, and a `benchmark synthetic` CLI.
- `workflows/*.yml` are still reference drafts under `workflows/` (not `.github/workflows/`) and are **not executed automatically** by GitHub Actions from this repository path.
- `proposals/` does not exist in this repository.

## `atlas_packer.py` benchmark behavior

- `python atlas_packer.py benchmark synthetic --count <N> [--seed S]` generates synthetic ternary-like float32 input, quantizes to `{-1, 0, +1}`, packs payload bytes (2 bits/value, 4 values/byte), unpacks, and reports `payload_bytes`, `original_bytes`, `compression_vs_fp32`, and `roundtrip`.
- `--count` must be a positive integer (`count >= 1`); invalid counts return exit code `2` with a clear stderr message (no traceback). Unsupported sources return exit code `2`.
- For a valid synthetic run, the benchmark exits `0` only when `roundtrip=ok` and `payload_bytes == (count + 3) // 4` (the expected 2-bit packed size). It exits `1` with a stderr message on roundtrip failure or payload-size mismatch.
- The reported `compression_vs_fp32` is payload-only. It is `16.00x` when `count` is divisible by 4; for `count % 4 != 0` it is lower because the final packed byte includes padding bits (for example `count=61` => `payload_bytes=16`, ratio `15.25x`) while the roundtrip remains exact.
- Automated tests: `python -m pytest -q -W default -p no:cacheprovider` (105 passed on 2027-01-01, Python 3.14.3, Windows; see `tests/test_atlas_packer.py`).

## Documentation & Related Repositories

- [`docs/atlas_packer.md`](docs/atlas_packer.md) — draft encoding/packing specification in this repo
- [`xxxn3m3s1sxxx/BitNet`](https://github.com/xxxn3m3s1sxxx/BitNet) — fork containing the two prototype scripts under `utils/` (source of closed [microsoft/BitNet#548](https://github.com/microsoft/BitNet/pull/548))
- [`xxxn3m3s1sxxx/ATLAS-TQ1_0`](https://github.com/xxxn3m3s1sxxx/ATLAS-TQ1_0) — separate repository with TQ1.0 packing and CPU inference code

## License

MIT License — see [`LICENSE`](LICENSE).

## Contact

Open an issue in this repository for discussion or collaboration proposals.
