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

## Audit Findings on the Included Drafts (reproduced 2026-12-31 on master; fixed in this PR branch)

1. **GitHub Actions never runs `workflows/*.yml`:** GitHub Actions only loads workflows from `.github/workflows/`. Both files restrict triggers to `main` (`bitnet-test.yml`: `[main]`, `heartbeat.yml`: `[main, develop]`), never `master` (this repository's default branch).
2. **Both YAML files are syntactically invalid as committed:** Embedded Python lines inside `run: |` blocks start at column 0 (`workflows/heartbeat.yml` lines 27–28+, `workflows/bitnet-test.yml` lines 31–32), terminating the YAML block scalar early. Running `yaml.safe_load` on both files raises `yaml.scanner.ScannerError`.
3. **`workflows/heartbeat.yml` inline Python fails on its own test data:**
   - Executed locally (extracting the `python -c` body into a `.py` file in an isolated temp directory): exits with code **1** and `AssertionError: Detection failed` at `TEST 1/4`. Its `test_data` includes `0.5` and `-0.3`, which its own `detect_ternary` (threshold `0.1`, allowed `{-1.0, 0.0, 1.0}`) correctly rejects.
   - Its inline `pack_ternary` appends `struct.pack('<I', bits)` — **4 bytes (32 bits)** per 4 codes, i.e. **8 bits per value**, not 2 bits. That is why its TEST 3 expects only `4x` against `float32`.
   - It also runs `pip install numpy struct`; `struct` is part of the Python standard library, not a package to install from PyPI.
4. **`workflows/bitnet-test.yml` imports a missing module:** It runs `from atlas_packer import quantize_ternary, pack_ternary` and asserts `ratio >= 3.9` on `test.nbytes / len(packed)` where `test` is `float32` (`4*N` bytes) — a threshold calibrated for ~1 byte per value, while no `atlas_packer.py` module exists in this repository.
5. **Where working prototype functions actually exist:**
   In the [`BitNet` fork (`main`)](https://github.com/xxxn3m3s1sxxx/BitNet), [`utils/atlas_ternary_packer.py`](https://github.com/xxxn3m3s1sxxx/BitNet/blob/main/utils/atlas_ternary_packer.py) implements `quantize_ternary`, `pack_ternary` and `unpack_ternary` using a `np.uint8` array (**1 byte per 4 codes — real 2-bit packing**). Executing that file directly (`python utils/atlas_ternary_packer.py`) exits 0 and prints:
   ```text
   Original: 32 bytes (8 x float32)
   Packed:   2 bytes (8 x 2-bit)
   Compression: 16.0x
   Round-trip OK: True
   ```
   Note that this `16.0x` is measured against **float32** test input (against float16 input the same packing is **8×**), and the file's own module docstring still says `4x` — another leftover inconsistency.

   Its companion script [`utils/atlas_tq1_0_validation.py`](https://github.com/xxxn3m3s1sxxx/BitNet/blob/main/utils/atlas_tq1_0_validation.py) reports `Memory Reduction: 87.50%` (float16 → 2-bit = 8×, correct for raw weight payload) and `"BIT-EXACT RECONSTRUCTION SUCCESSFUL"`, **but** it checks `np.array_equal(ternary, restored)` — equality with the already-quantized ternary values, **not** with the original float16 weights. Converting general float16 weights to `{-1, 0, +1}` is lossy. Also, despite its filename/log label, this script packs 4 codes per byte (2 bits/value) and is **not** llama.cpp's `TQ1_0` block format (which packs 5 trits per byte in base 3, ~1.6 bit/trit plus block scales).



**Fixes applied in this PR branch (local evidence, 2026-12-31):**
- `workflows/heartbeat.yml`: YAML repaired (Python block indented inside `run: |`), `pip install struct` removed (`struct` is stdlib), trigger set to `master`/PR, detection test uses non-ternary input (`0.5/-0.3`) as a *false* case (no self-contradictory assertion), packing is real 2-bit payload (4 values/byte) with explicit 4x-vs-int8 / 16x-vs-FP32 math, roundtrip covers 100/1000/10000.
- `workflows/bitnet-test.yml`: YAML repaired, `pip install struct` removed, imports now target existing `atlas_packer.py`, benchmark runs `python atlas_packer.py benchmark synthetic --count 10000 --seed 0` (no external GGUF/model), ratio check asserts payload-only `>= 15.9x` vs FP32 (16x expected for 2-bit).
- `atlas_packer.py`: minimal reference module/CLI added (`quantize_ternary`, `pack_ternary`, `unpack_ternary`, `compression_ratio_fp32`, `benchmark synthetic`).
- Status remains **draft/reference**: files stay under `workflows/` (not `.github/workflows/`) and are not auto-executed by GitHub Actions from this repo path.

## Documentation & Related Repositories

- [`docs/atlas_packer.md`](docs/atlas_packer.md) — draft encoding/packing specification in this repo
- [`xxxn3m3s1sxxx/BitNet`](https://github.com/xxxn3m3s1sxxx/BitNet) — fork containing the two prototype scripts under `utils/` (source of closed [microsoft/BitNet#548](https://github.com/microsoft/BitNet/pull/548))
- [`xxxn3m3s1sxxx/ATLAS-TQ1_0`](https://github.com/xxxn3m3s1sxxx/ATLAS-TQ1_0) — separate repository with TQ1.0 packing and CPU inference code

## License

MIT License — see [`LICENSE`](LICENSE).

## Contact

Open an issue in this repository for discussion or collaboration proposals.
