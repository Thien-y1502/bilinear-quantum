# Bilinear Quantum 5.0.1

Version **5.0.1** is a security-hardened native compiled binary wheel release
for Python 3.11, 3.12, and 3.13 on Windows (`win_amd64`), Linux
(`manylinux_x86_64`), and macOS Apple Silicon (`macosx_arm64`) — 9 precompiled
native wheels in total.

## Highlights

- **Native compiled binary distribution:** All proprietary core and internal
  implementation modules are compiled into stripped platform-native extensions
  (`.pyd` on Windows, `.so` on Linux and macOS), leaving only the thin
  pure-Python `bilinear_quantum` public facade exposed.
- **Stable 34-task public API:** Preserves all 34 public task constructors
  (`classify`, `regress`, `cluster`, `generate`, `optimize`, and sibling tasks),
  `BLQModel`, `BLQResult`, `bilinear_quantum.runtime`, and the public PyTorch
  building blocks under `bilinear_quantum.nn`.
- **Clean dependency boundary:** Core installation requires only `numpy`,
  `scipy`, `torch`, and `scikit-learn`; optional quantum-provider integrations
  remain isolated under `[sim]`, `[ibm]`, and `[qi]`.

## Claim boundaries

This release provides a simulator-first public Python interface. It does not
claim application-dataset state-of-the-art performance or asymptotic quantum
advantage.

## Install

```bash
python -m pip install --upgrade bilinear-quantum
```
