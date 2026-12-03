# Changelog

## 5.0.0

- Upgraded the library to the Structured Bilinear Quantum Operator Learning
  (`SBQO`) dual-mode core (`SBQO_V5_DUAL_MODE`) exposing both `bilinear_quantum`
  and `blq` (`blq.algebra`, `blq.nn`, `blq.nn.hardware`, `blq.tasks`).
- Added Mode A exact two-register quantum circuit execution (CSWAP Jordan/Lie
  channels, ancilla-free Bell SWAP, finite-shot & local-depolarizing
  `ShotEstimator`, and Qiskit/PennyLane/Aer parity backends) alongside Mode B
  polynomial-dimension dynamical Lie algebra and Wedderburn block propagation
  (`WedderburnBlockSimulator`, `AdjointBilinearSimulator`,
  `GaussianCayleySimulator`, `FiltrationSimulator`, and
  `DualJordanLieHirotaHead`).
- Added Jordan-Lie operator algebra, trainability diagnostics, and Hirota
  differential-lift certification (`DualJordanLieHirota`,
  `maurer_cartan_hirota_hessian`).
- Added `blq.nn.hardware` (`QPUCircuitCompiler`, `ReadoutMitigator`,
  `quantize_angles_pi36`, `enforce_spark_budget`,
  `parse_openquantum_web_counts`) while moving heavy provider SDKs (`qiskit`,
  `pennylane`, `qiskit-aer`, `qiskit-ibm-runtime`, `quantuminspire`) into
  optional extras (`[sim]`, `[ibm]`, `[qi]`).
- Preserved all 34 stable `bilinear_quantum` task constructors and `bq.nn`
  neural modules, routing them through the `SBQO_V5_DUAL_MODE` core.
- Bounded real-QPU validation on QuTech `Tuna-9` and `IQM Garnet` covers
  small-scale (`n in {2, 3, 4}`, `M in {2, 4, 10}`, `128-512` shots)
  algebraic and circuit-channel identities only; application-dataset SOTA and
  asymptotic quantum advantage are explicitly not claimed.

## 4.2.0

- Added the public `bilinear_quantum.nn` namespace for reusable BQDL v5 Torch
  layers, blocks, networks, and neural task heads.
- Preserved the 34 stable top-level task constructors and the documented
  `import bilinear_quantum as blq` interface.
- Added PennyLane to the optional simulator dependency group for later parity
  validation.
- Hardware-QPU execution, application-dataset SOTA, and quantum advantage are
  not claims of this release.

## 4.1.0

- Routed all 34 public APIs through the shared BQDL v5 two-register PyTorch
  state-vector core.
- Kept the compact public facade while adding auditable v5 resource metadata.
- No QPU, application-dataset SOTA, or quantum-advantage claim is made.

## 4.0.2

- Wired all 34 task constructors into the public `bilinear_quantum` facade.
- Added stable generation (`sample`) and optimization (`optimize`) helpers.
- Added a clean-install smoke check covering all 34 public entry points.
- Kept provider and hardware execution optional; no QPU or quantum-advantage
  claim is made by the package release.

## 4.0.0

- Established the first public 34-task Bilinear Quantum API line.
- Added optional simulator and provider dependency groups.
