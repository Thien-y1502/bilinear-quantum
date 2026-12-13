# Bilinear Quantum

**Bilinear Quantum** (`bilinear-quantum`) is a Python library for learning
bilinear interactions with quantum and structured-algebraic operators. It
offers two complementary interfaces over a single dual-mode runtime: a
high-level functional API covering 34 machine-learning and scientific-computing
tasks, and a composable PyTorch neural namespace (`bilinear_quantum.nn`) for
building custom models.

The core idea is straightforward. Many learning tasks depend on pairwise or
cross-register interactions—comparing two embeddings, coupling two physical
fields, or scoring an input against a learned reference. Small quantum circuits
express both symmetric (Jordan) and antisymmetric (Lie) bilinear observables
natively, but full statevector simulation grows exponentially with qubit count.
Bilinear Quantum handles this split automatically behind one API:

- **Mode A (circuit / statevector execution):** Used by default for small
  registers (`qubits <= 4`) or whenever requested explicitly. Evaluates exact
  statevector evolution, optional finite-shot sampling (`shots`), depolarizing
  noise (`noise_p`), and optional Qiskit or PennyLane circuit interoperability.
- **Mode B (structured algebraic execution):** Used automatically for larger
  registers (`qubits >= 5`) or when selected via runtime options. Evaluates
  structured bilinear representations in polynomial time, keeping the same
  public API and PyTorch autograd behavior as register width grows.

---

## Installation

Bilinear Quantum `5.0.1` ships as precompiled native binary wheels for Python
3.11, 3.12, and 3.13 across Windows (`win_amd64`), Linux (`manylinux_x86_64`),
and macOS Apple Silicon (`macosx_arm64`). Core dependencies are `numpy`,
`scipy`, `torch`, and `scikit-learn`.

```bash
python -m pip install --upgrade bilinear-quantum
```

If you plan to run circuit backends or external quantum providers, install the
matching optional extra:

```bash
python -m pip install "bilinear-quantum[sim]"   # Qiskit, Qiskit Aer, and PennyLane
python -m pip install "bilinear-quantum[ibm]"   # IBM Quantum Runtime provider
python -m pip install "bilinear-quantum[qi]"    # Quantum Inspire provider
```

---

## Quick Start

### 1. Fit, predict, evaluate, and inspect resources

Every high-level task function accepts input data (and a target when
supervised) and returns a fitted `BLQModel`.

```python
import numpy as np
import bilinear_quantum as bq

rng = np.random.default_rng(42)
x_train = rng.normal(size=(120, 8))
y_train = (x_train[:, 0] * x_train[:, 1] > 0).astype(int)
x_test = rng.normal(size=(40, 8))
y_test = (x_test[:, 0] * x_test[:, 1] > 0).astype(int)

model = bq.classify(x_train, y_train, qubits=3)
preds = model.predict(x_test)
probs = model.predict_proba(x_test)

result = model.evaluate(x_test, y_test)
print(result.summary())
print(model.resources())

model.save("saved_classifier")
```

Calling `model.resources()` reports the active execution mode (`mode_a` or
`mode_b`), register width, parameter count, runtime backend, and whether the
run was validated on physical quantum hardware (`qpu_validated`).

### 2. Scope execution mode, shot budget, and noise

Use `bilinear_quantum.runtime.use` as a context manager to override backend
routing, execution mode, finite-shot sampling, or noise rate without changing
model code. Calling `bq.runtime.current()` returns the active configuration.

```python
import bilinear_quantum as bq

# Explicit small-register finite-shot simulation (Mode A)
with bq.runtime.use("auto", mode="mode_a", shots=512, noise_p=0.01):
    noisy_model = bq.classify(x_train, y_train, qubits=2)
    print(bq.runtime.current())
    print(noisy_model.resources())

# Wider register automatically routed to structured polynomial execution (Mode B)
with bq.runtime.use("auto", mode="mode_b"):
    wide_model = bq.regress(x_train, x_train[:, 0] * x_train[:, 1], qubits=8)
```

### 3. Build custom PyTorch models with `bilinear_quantum.nn`

All layers under `bilinear_quantum.nn` (`bq.nn`) subclass `torch.nn.Module`,
support standard autograd and optimizers, and expose `.resources()` and
`.active_mode`.

```python
import torch
import torch.nn as nn
import bilinear_quantum as bq

class HybridInteractionNet(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.stem = nn.Linear(in_dim, 8)
        self.quantum_block = bq.nn.BilinearQuantumLayer(
            features=8,
            outputs=4,
            qubits=3,
            depth=2,
        )
        self.head = nn.Linear(4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.stem(x))
        return self.head(self.quantum_block(h))

net = HybridInteractionNet(in_dim=12, num_classes=3)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-2)

x_batch = torch.randn(16, 12)
y_batch = torch.randint(0, 3, (16,))

logits = net(x_batch)
loss = nn.functional.cross_entropy(logits, y_batch)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

For pairwise inputs (such as matching two modalities or comparing two feature
vectors), pass `pair_mode=True` and supply both `left` and `right` tensors:

```python
scorer = bq.nn.BilinearQuantumLayer(
    features=8,
    right_features=6,
    outputs=1,
    qubits=8,          # automatically selects Mode B
    pair_mode=True,
)
scores = scorer(torch.randn(10, 8), torch.randn(10, 6))
print(scorer.active_mode, scores.shape)
```

Ready-made PyTorch modules in `bilinear_quantum.nn`:

- **Core blocks:** `BilinearQuantumLayer`, `BilinearQuantumBlock`, `BilinearQuantumNetwork`
- **Supervised & representation heads:** `BilinearQuantumClassifier`, `BilinearQuantumRegressor`, `BilinearQuantumMultiLabelClassifier`, `BilinearQuantumClusterer`, `BilinearQuantumEmbedder`, `BilinearQuantumPairScorer`
- **Sequence, attention & multimodal:** `BilinearQuantumAttention`, `BilinearQuantumSequenceModel`, `BilinearQuantumForecaster`, `BilinearQuantumMultimodalFusion`
- **Graph, generative & vision:** `BilinearQuantumGraphEncoder`, `BilinearQuantumMessagePassing`, `BilinearQuantumGenerator`, `BilinearQuantumAutoencoder`, `BilinearQuantumObjectDetector`, `BilinearQuantumSegmenter`, `BilinearQuantumPoseEstimator`

### 4. Unsupervised, generative, optimization, and scientific tasks

Tasks without targets omit `y`, and domain-specific models expose dedicated
helpers such as `.transform()`, `.retrieve()`, `.recommend()`, `.sample()`, and
`.optimize()`:

```python
# Unsupervised clustering and representation learning
clusters = bq.cluster(x_train).predict(x_test)
embeddings = bq.embed(x_train, y_train).transform(x_test)

# Sampling and black-box optimization
samples = bq.generate(x_train).sample(16)
best = bq.optimize(candidates, objective_values).optimize()

# Scientific operator and PDE surrogates
op_model = bq.discover_operator(u_in, u_out, qubits=6)
pde_model = bq.solve_pde(coords_train, field_train, qubits=6)
```

---

## Task Catalog (34 Public APIs)

All 34 entry points share the same `BLQModel` lifecycle (`fit`, `predict`,
`evaluate`, `summary`, `resources`, `save`):

| Domain | Public Task Functions |
|---|---|
| **Tabular & Representation** | `classify`, `regress`, `multilabel`, `cluster`, `embed` |
| **Ranking & Retrieval** | `rank`, `retrieve`, `recommend` |
| **Computer Vision** | `detect_objects`, `segment_semantic`, `segment_instances`, `estimate_pose`, `track_objects`, `denoise`, `super_resolve`, `inpaint` |
| **Time Series & Sequences** | `forecast`, `impute`, `detect_anomalies`, `detect_events`, `sequence_label`, `align_sequences` |
| **Graphs & Multimodal** | `node_classify`, `link_predict`, `graph_predict`, `graph_match`, `fuse_modalities` |
| **Generative & Scientific** | `generate`, `density_estimate`, `learn_dynamics`, `discover_operator`, `solve_pde`, `optimize`, `learn_quantum_process` |

---

## Scope, Boundaries, and Reproducibility Notes

- **Simulator-first execution:** Default runs execute on local CPU/PyTorch
  simulators. Optional `[ibm]` and `[qi]` extras connect to external quantum
  providers when configured by the user, and `model.resources()` explicitly
  distinguishes simulated runs from hardware-validated runs.
- **No blanket advantage claims:** Bilinear Quantum is built for controlled
  algorithmic study and practical hybrid modeling. It does not claim universal
  state-of-the-art accuracy across arbitrary application benchmarks or
  asymptotic quantum speedup over classical baselines.
- **Compiled binary distribution:** Core engine internals are distributed as
  platform-native compiled extensions (`.pyd` / `.so`) behind the public
  `bilinear_quantum` interface.

---

## License and Contact

Use of compiled distributions is governed by the
[Bilinear Quantum Binary License](LICENSE) (Version 1.0, Copyright 2026 Nguyen
Minh Tuan and Bui Phi Hung). Third-party dependencies (`numpy`, `scipy`,
`torch`, `scikit-learn`, and optional quantum SDKs) remain under their
respective open-source licenses.

- **Security disclosures:** See [SECURITY.md](SECURITY.md)
- **Release history:** See [CHANGELOG.md](CHANGELOG.md)
- **Repository:** https://github.com/Thien-y1502/bilinear-quantum
- **Package:** https://pypi.org/project/bilinear-quantum/
