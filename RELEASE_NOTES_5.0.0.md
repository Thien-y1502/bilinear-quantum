# Bilinear Quantum 5.0.0

Version 5.0.0 upgrades `bilinear-quantum` to the Structured Bilinear Quantum
Operator Learning (`SBQO`) dual-mode core (`SBQO_V5_DUAL_MODE`) while
preserving the stable 34-task `bilinear_quantum` facade and `bilinear_quantum.nn`
(`bq.nn`) neural API.

The release contains:

- the 34 task-level constructors (`classify`, `regress`, `cluster`, and so on)
  routed through `SBQO_V5_DUAL_MODE`;
- `blq.algebra` (Jordan-Lie products, polynomial-dimension DLA registries,
  trainability diagnostics, and Hirota-lift certification including
  `DualJordanLieHirota`);
- `blq.nn` Mode A exact two-register circuits, finite-shot `ShotEstimator`,
  and Mode B polynomial-cost block simulators (`WedderburnBlockSimulator`,
  `AdjointBilinearSimulator`, `GaussianCayleySimulator`,
  `FiltrationSimulator`, `DualJordanLieHirotaHead`);
- `blq.nn.hardware` (`QPUCircuitCompiler`, `ReadoutMitigator`,
  `quantize_angles_pi36`, OpenQASM 2.0/3.0 export, and web-count parsers) with
  `qiskit`, `pennylane`, and provider SDKs separated into optional extras
  (`[sim]`, `[ibm]`, `[qi]`).

Bounded real-QPU validation on QuTech `Tuna-9` (`n in {2, 3, 4}`, `M in {6, 10}`)
and `IQM Garnet` (`n in {2, 3}`, `M in {2, 4}`) verifies small-scale circuit
identities and Lie-channel discrimination under readout mitigation and observed
hardware attenuation. This release does not claim application-dataset SOTA or
asymptotic quantum advantage; all hardware observations remain strictly bounded
to the small-scale circuit-identity protocol.

Install from PyPI (`https://pypi.org/project/bilinear-quantum/5.0.0/`):

```bash
python -m pip install --upgrade bilinear-quantum==5.0.0
```

Verified wheel artifact:

- `bilinear_quantum-5.0.0-py3-none-any.whl` (`89,435` bytes)
- SHA-256: `ce82e45bfd6e28a72d843dfdba82d72a09fa6e51cadc6194fb60b8559133f72b`
