# CPU-Only Public Demo (scikit-learn / NumPy / SciPy — No PyTorch Required)

This self-contained example verifies the published mathematical identities and antisymmetric Jordan–Lie separation from the paper *Structured Bilinear Quantum Operator Learning* using only `numpy`, `scipy`, `scikit-learn`, and `matplotlib`.

```bash
pip install -r examples_cpu/requirements_cpu.txt
python examples_cpu/run_sklearn_demo.py
```

If the public PyPI package (`pip install bilinear-quantum==5.0.1`) is installed in your environment, you can also exercise the documented top-level public API (`bq.classify`, `model.resources()`) via:

```bash
python examples_cpu/run_sklearn_demo.py --use-public-api
```

Outputs are written to `examples_cpu/outputs_cpu/sbqo_jordan_lie_demo.{pdf,png}`.
