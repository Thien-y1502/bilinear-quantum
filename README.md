# Bilinear Quantum

`bilinear-quantum` provides a task-oriented Python interface and dual-mode
Structured Bilinear Quantum Operator Learning (`SBQO`) core (`blq`) backed by
Jordan-Lie operator algebra.

Version **5.0.0** exposes both the 34-task `bilinear_quantum` facade (`import
bilinear_quantum as bq`; legacy `import bilinear_quantum as blq` remains
compatible when `blq` is not imported directly) and the modular `blq` core
(`blq.algebra`, `blq.nn`, `blq.nn.hardware`, `blq.tasks`) behind a unified
dual-mode execution engine:

- **Mode A (Exact two-register quantum circuits):** Differentiable angle/ansatz
  state preparation across left and right quantum registers with controlled-SWAP
  (Jordan and Lie channels) and ancilla-free transversal Bell-SWAP readout, plus
  finite-shot / local-depolarizing estimation (`ShotEstimator`) and OpenQASM
  2.0/3.0 compilation (`blq.nn.hardware`).
- **Mode B (Polynomial-cost block simulator):** Polynomial-dimension dynamical
  Lie algebra (`poly(n)-DLA`) and Wedderburn block-sector propagation
  (`WedderburnBlockSimulator`, `AdjointBilinearSimulator`,
  `GaussianCayleySimulator`, `FiltrationSimulator`, and
  `DualJordanLieHirotaHead` in `blq.nn`) for scalable classical simulation and
  Hirota-lift certification (`DualJordanLieHirota` in `blq.algebra`).

## Install

Requires Python `>=3.10`. Install or upgrade from PyPI:

```bash
python -m pip install --upgrade bilinear-quantum==5.0.0
```

Or install the latest release:

```bash
python -m pip install --upgrade bilinear-quantum
```

Optional simulator and hardware-provider dependency groups:

```bash
python -m pip install "bilinear-quantum[sim]"          # PennyLane, Qiskit, Aer
python -m pip install "bilinear-quantum[ibm]"          # Qiskit + IBM Runtime
python -m pip install "bilinear-quantum[qi]"           # Qiskit + Quantum Inspire
python -m pip install "bilinear-quantum[ml]"           # scikit-learn compatibility alias (included in core)
python -m pip install "bilinear-quantum[dev]"          # Optional local verification tools (build, pytest, sympy, twine)
python -m pip install "bilinear-quantum[experiments]"  # Optional local benchmarking/plotting utilities
```

## Quick start

```python
import bilinear_quantum as bq

model = bq.classify(x_train, y_train)
prediction = model.predict(x_test)
report = model.evaluate(x_test, y_test)
print(report.summary())
print(model.resources()["core"])  # SBQO_V5_DUAL_MODE
```

Every task constructor accepts `data`, an optional `target`, and optional
keyword configuration. A fitted model provides `predict`, `evaluate`,
`summary`, `resources`, and `save`.

For unsupervised tasks, omit the target:

```python
clusters = bq.cluster(x_train)
cluster_ids = clusters.predict(x_test)
```

Task-specific helpers are available where meaningful:

```python
generator = bq.generate(x_train)
samples = generator.sample(16)

optimizer = bq.optimize(candidates, objective_values)
best = optimizer.optimize()
```

## Composable neural, algebra, and hardware APIs

Use `bilinear_quantum.nn` (`bq.nn`) for drop-in PyTorch dual-mode modules,
`blq.nn` for Mode A / Mode B engines and `DualJordanLieHirotaHead`,
`blq.algebra` for Jordan-Lie, `poly(n)-DLA`, and `DualJordanLieHirota`
constructions, and `blq.nn.hardware` for transpilation and readout mitigation:

```python
import torch
import bilinear_quantum as bq
import blq

# Dual-mode PyTorch neural blocks (Mode A for qubits <= 4, Mode B for qubits > 4)
layer = bq.nn.BilinearQuantumLayer(features=8, qubits=2, outputs=2)
out = layer(torch.randn(4, 8))

net_b = bq.nn.BilinearQuantumNetwork(features=8, qubits=8, outputs=2)
assert net_b.active_mode == "mode_b"

# Core algebra and Mode B Wedderburn block simulator
alg = blq.algebra.SymmetricSpinAlgebra(2)
sim = blq.nn.WedderburnBlockSimulator(n_qubits=8)  # algebra_dim == 165

# Hardware utilities (core-only; Qiskit required only for transpile/QASM export)
mitigator = blq.nn.hardware.ReadoutMitigator(p10=[0.02, 0.03], p01=[0.02, 0.03])
```

## Backend selection

The runtime accepts a backend, execution mode (`"auto"`, `"mode_a"`, or
`"mode_b"`), finite-shot budget, and depolarizing noise rate without requiring
provider packages in the base install:

```python
import bilinear_quantum as bq

with bq.runtime.use("mode_a", shots=128):
    model = bq.classify(x_train, y_train)

with bq.runtime.use("aer", shots=128):
    model_aer = bq.classify(x_train, y_train)
```

## The 34 public task APIs

| API | Typical use |
|---|---|
| `classify` | Single-label classification |
| `regress` | Continuous-value regression |
| `multilabel` | Multiple labels per sample |
| `cluster` | Unsupervised clustering |
| `embed` | Representation learning |
| `rank` | Ranking and ordered scoring |
| `retrieve` | Similarity retrieval |
| `recommend` | Recommendation scoring |
| `detect_objects` | Object detection |
| `segment_semantic` | Semantic segmentation |
| `segment_instances` | Instance segmentation |
| `estimate_pose` | Pose and keypoint estimation |
| `track_objects` | Temporal object tracking |
| `denoise` | Noise reduction |
| `super_resolve` | Resolution enhancement |
| `inpaint` | Missing-region reconstruction |
| `forecast` | Future-value forecasting |
| `impute` | Missing-value imputation |
| `detect_anomalies` | Anomaly detection |
| `detect_events` | Event detection |
| `sequence_label` | Sequence labelling |
| `align_sequences` | Sequence alignment |
| `node_classify` | Graph node classification |
| `link_predict` | Graph link prediction |
| `graph_predict` | Graph prediction |
| `graph_match` | Graph matching |
| `fuse_modalities` | Multimodal fusion |
| `generate` | Generation tasks |
| `density_estimate` | Density estimation |
| `learn_dynamics` | Dynamical-system learning |
| `discover_operator` | Operator discovery |
| `solve_pde` | PDE solution/surrogate tasks |
| `optimize` | Optimization tasks |
| `learn_quantum_process` | Quantum-process learning |

## Bounded real-QPU validation & claim boundaries

Version 5.0.0 includes optional hardware circuit compilation, readout-error
mitigation (`ReadoutMitigator`), and OpenQASM 2.0/3.0 export in `blq.nn.hardware`,
alongside bounded superconducting QPU validation experiments of Mode A circuit
identities and algebraic channel separation under hardware noise:

- **QuTech Tuna-9 (`Tuna-9_cz_clean`, 214 circuits, 0 errors):**
  - `D1-A7` purity regression (`M=10` pairs, `512` shots, `n=2`): mitigated
    `R^2=0.5791`, MAE `0.0924` vs `NC_CNOT_Brick_No_Id` `0.4152` (paired
    Wilcoxon `p=0.003906`, Cliff's `delta=0.920`).
  - `D1-A8` antisymmetric/Lie-channel discrimination (`M=10` pairs per depth,
    `512` shots): accuracy `80%` at `n=2` and `70%` at `n=3`, with heavy
    hardware signal attenuation (`0.056` mitigated at `n=2`, `0.059` mitigated at
    `n=3`).
  - `D2` witness circuits (`M=10` at `n=2` with `256` shots; `M=10` at `n=3`
    with `128-256` shots; `M=6` at `n=4` with `256` shots): positive separation at
    `n=2` (mitigated attenuation `0.125`), crossing into the hardware noise floor
    at `n=3` (`-0.089`) and remaining in the noise floor at `n=4` (`-0.066`).
- **IQM Garnet (22 circuits across 15 Spark credits, 256 shots per circuit):**
  - `D1-A7` purity regression (`M=2` extreme pairs, `n=2`): mitigated
    `R^2=0.9775`, MAE `0.0320` vs `NC_CNOT_Brick_No_Id` `0.3164`.
  - `D1-A8` Lie-channel separation (`M=4` pairs, `n=2`): `4/4` (`100%`)
    accuracy with mitigated attenuation `0.704`.
  - `D2` witness (`M=2` pairs, `n=3`, `42` CZ gates): `2/2` (`100%`) signal
    retention (`+0.1146` vs `-0.1797` mitigated) with attenuation factor `0.739`
    compared to `SWAP_Only` null.
  - Because pair counts on `IQM Garnet` are small (`M in {2, 4}`), pair-level
    Wilcoxon tests (`p=0.50` on `D1-A7`, `p=0.25` on `D1-A8`, `p=1.0` on `D2`)
    are statistically underpowered, and shot-level separation is reported
    alongside pair-level counts.

These small-scale (`n in {2, 3, 4}`, `M in {2, 4, 10}`, `128-512` shots)
superconducting experiments validate Mode A circuit identities and
`blq.nn.hardware` utilities under hardware noise. Note that
`model.resources()["qpu_validated"]` remains `False` for the Python task-level
estimator itself, and these results do **not** establish application-dataset
state-of-the-art performance or asymptotic quantum advantage.

## Colab smoke test

```python
!python -m pip install -U bilinear-quantum==5.0.0

import numpy as np
import bilinear_quantum as bq
import blq

print(bq.__version__)
core = {"BLQModel", "BLQResult", "runtime", "nn"}
print("task count:", len([n for n in bq.__all__ if n not in core]))

rng = np.random.default_rng(0)
x_train = rng.normal(size=(24, 4))
y_train = (x_train[:, 0] > 0).astype(int)
model = bq.classify(x_train, y_train)
assert model.resources()["core"] == "SBQO_V5_DUAL_MODE"
```

Use a fresh runtime when comparing versions. Keep train/test preprocessing and
baseline evaluation identical when reporting experimental results.

## Scope and reproducibility

This public repository distributes documentation, license terms, and compiled
release records for `bilinear-quantum` (compiled distributions are published on
PyPI and attached to GitHub Releases). Algorithmic details, benchmark
protocols, and validation artifacts should be identified by the exact package
version and corresponding release record when results are reported.

## License

See [CHANGELOG.md](CHANGELOG.md) for release history. Use is governed by the
[Bilinear Quantum Proprietary License Agreement (BQPLA)](LICENSE); third-party
dependencies retain their own licenses.

Package: https://pypi.org/project/bilinear-quantum/
Public docs repo: https://github.com/Thien-y1502/bilinear-quantum
