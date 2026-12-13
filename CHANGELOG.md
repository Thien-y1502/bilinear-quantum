# Changelog

## 5.0.1

- Shipped 9 native compiled binary wheels (`win_amd64`, `manylinux_x86_64`, and
  `macosx_arm64` for Python 3.11, 3.12, and 3.13) keeping implementation
  internals behind the compiled package boundary while exposing the thin
  pure-Python `bilinear_quantum` public facade.
- Preserved full compatibility across all 34 public task constructors
  (`classify` through `learn_quantum_process`), `BLQModel`, `BLQResult`,
  `bilinear_quantum.runtime`, and the public `bilinear_quantum.nn` PyTorch
  modules.
- Sanitized public documentation and package metadata to document only the
  authorized public `bilinear_quantum` interface.
- Application-dataset state-of-the-art performance and asymptotic quantum
  advantage are explicitly not claimed.

## 5.0.0

- Upgraded the internal execution engine behind the 34 stable `bilinear_quantum`
  task constructors and `bilinear_quantum.nn` neural modules.
- Moved optional quantum-provider SDKs (`qiskit`, `pennylane`, `qiskit-aer`,
  `qiskit-ibm-runtime`, `quantuminspire`) into optional extras (`[sim]`,
  `[ibm]`, `[qi]`).
- Superseded by native compiled binary wheel release **5.0.1**.

## 4.2.0

- Added the public `bilinear_quantum.nn` namespace for reusable PyTorch layers,
  blocks, networks, and neural task heads.
- Preserved all 34 stable top-level task constructors.
- Added PennyLane to the optional simulator extra; the default wheel remains
  PyTorch simulation.
- QPU execution, application-dataset SOTA, and quantum advantage remain
  explicitly outside this release claim boundary.

## 4.1.0

- Upgraded the shared PyTorch simulation core behind all 34 public task
  constructors while preserving the stable `import bilinear_quantum as bq`
  contract.
- Simulator evidence only: QPU execution, application-dataset SOTA, and quantum
  advantage are not claimed.

## 4.0.2

- Wired all 34 task constructors into the public facade.
- Added public generation sampling and optimization helpers.
- Added a clean-install smoke check covering all 34 entry points.
- Kept provider and hardware execution optional; no QPU or quantum-advantage
  claim is made by this package release.

## 4.0.0

- Established the first public 34-task Bilinear Quantum API interface.
- Added a consistent task-level usage model and optional simulator/provider
  dependency groups.
- Hardware-QPU execution remains outside the scope of this release.
