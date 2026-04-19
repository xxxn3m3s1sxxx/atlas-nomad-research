# ATLAS Packer - Technical Specification

## Overview

Native bit-packing converter for ternary state models (BitNet).

## Compression Algorithm

### Encoding (4-state → 2-bit)
```
-1 → 0b00
 0 → 0b01
+1 → 0b10
undefined → 0b11
```

### Packing
4 values packed into 1 byte (32-bit word):
```
bits = (val0) | (val1 << 2) | (val2 << 4) | (val3 << 6)
```

## Performance

| Metric | Value |
|--------|-------|
| Compression | 4x |
| Round-trip | 100% |
| VRAM savings | 75% |

## Usage

```bash
python atlas_packer.py benchmark <model.gguf>
python atlas_packer.py pack <input.gguf> <output.gguf>
```

## API

```python
from atlas_packer import quantize_ternary, pack_ternary, unpack_ternary

# Convert floats to ternary
ternary = quantize_ternary(weights)

# Pack to 2-bit
packed = pack_ternary(ternary)

# Unpack back
restored = unpack_ternary(packed, original_size)
```