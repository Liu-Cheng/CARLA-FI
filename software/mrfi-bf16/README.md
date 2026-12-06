# Native BF16 support for MRFI

This local MRFI build extends the existing `FloatFixedBitFlip` and `FloatRandomBitFlip` methods. Both automatically recognize `torch.bfloat16`. No external injector registration is needed. The package version is `2.1.0+bf16.1`, based on upstream commit `f4e0d856148750518a83ac469647b9b0d604afa4`. This is a project-local modification, not an upstream MRFI release.

BF16 values are viewed as `torch.int16`, XORed, and viewed as BF16 on the same device. Bit 15 is the sign, bits 7–14 the exponent, and bits 0–6 the fraction. Default BF16 injection performs no numerical conversion through FP32. Input values are not changed in place. NaN and infinity bit patterns are preserved unless `suppress_invalid=True` explicitly requests zeroing nonfinite results.

```python
import torch
from mrfi.error_mode import FloatFixedBitFlip, FloatRandomBitFlip

x = torch.tensor([1.0, 2.0], dtype=torch.bfloat16, device="cuda")
y = FloatFixedBitFlip(x, bit=15)       # [-1.0, -2.0], x remains unchanged
z = FloatFixedBitFlip(x, bit=[0, 7])   # one specified bit per selected value
r = FloatRandomBitFlip(x)             # one random bit per selected value
```

MRFI configurations continue to use the standard method names. Omitting `floattype` uses each selected tensor's actual dtype. Explicit `floattype="bfloat16"` or `torch.bfloat16` is also supported. As with the existing API, explicitly selecting a different representation converts values to that representation before injection and converts the output back. This is different from flipping a native bit in the original representation.

## Apply and validate

From an upstream checkout at the commit above, apply `mrfi-native-bf16.patch`, then install it in the selected Python environment. The patch also gives the local build its version and points packaging at the README present in the source distribution.

```sh
git apply /path/to/mrfi-bf16/mrfi-native-bf16.patch
python -m pip install --no-index --no-deps --no-build-isolation .
python -m unittest discover -v -s /path/to/mrfi-bf16 -p test_bfloat16.py
```

The test suite does not require pytest. CUDA tests are skipped when CUDA is unavailable, which is reported explicitly. The recorded deployment ran all 22 tests in each environment, including 11 CPU and 11 CUDA tests, with no skips. See `validation.json` and the two installed-package test logs. Tests were run again against the installed packages with the source directory excluded from the import path. Both environments also passed `pip check`.

Coverage includes all 16 BF16 bit positions, signed zero, subnormal values, infinities and NaN payloads, exact double-flip restoration, random single-bit changes and seed reproducibility, noncontiguous/scalar/empty tensors, input ownership, invalid arguments, explicit representation conversion, and FP16/FP32/FP64 regressions. Small MRFI modules exercise native activation hooks, parameter hooks, and `golden_run()` behavior. The tests do not validate full SimLingo or TransFuser++ injection, a driving loop, or a safety claim.

The implementation also fixes an input-aliasing problem in the prior CPU NumPy path by copying the numerical buffer before mutation. Float bit injection is nondifferentiable and returns detached results.

Additional offline validation on SimLingo and TransFuser++ is available in [model-validation](model-validation/README.md). It compares FP32 with BF16 configurations, verifies same-precision MRFI transparency, and inspects actual internal activation bit flips. It does not measure closed-loop driving safety.

The patch is derived from MRFI under the MIT license reproduced in `LICENSE.MRFI`. Test code and validation records are included for reproducing this project modification.
