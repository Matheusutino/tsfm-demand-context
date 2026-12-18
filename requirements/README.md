# Pinned runtime environments

| File | Purpose | Environment |
|---|---|---|
| `chronos2.lock` | Complete original CUDA, Chronos-2, data processing and test stack | `.venv-chronos` |
| `timesfm3.lock` | Source-pinned TimesFM add-on to that base stack | `.venv-chronos` |
| `moirai11.lock` | Complete Uni2TS/Moirai stack with PyTorch 2.4.1 and NumPy 1.26 | `.venv-moirai` |
| `toto313m.lock` | Complete Toto-compatible stack, including pandas below 3 | `.venv-toto` |

The model configurations use the corresponding identifiers in `configs/`.
The Chronos lock was previously named `environment.lock`; its resolved contents
have not changed. TimesFM's lock is an add-on rather than a standalone environment.
Toto's isolated environment preserves the original Chronos/TimesFM dependency set.
Installation commands and CUDA wheel indexes are specified in the English README
and backend documentation. These files pin dependencies, not forecasting settings.
