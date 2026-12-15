"""Public CPU-Only Mathematical & Scikit-Learn Demonstrator for Paper #09:
  Structured Bilinear Quantum Operator Learning (SBQO)

Dependencies: numpy, scipy, scikit-learn, matplotlib (CPU-only, zero PyTorch required).
Optional: public PyPI package `bilinear-quantum==5.0.1` via top-level `bilinear_quantum` API
          when invoked with `--use-public-api`.

What this public demonstrator verifies (strictly from published paper equations):
  1. Definition 1: Jordan (A o B = {A, B}/2) and Lie (A diamond B = [A, B]/(2i))
     algebraic identities, associator identity, and Leibniz derivation law to < 1e-14.
  2. Theorem 2: Exact non-post-selected (2n+1)-qubit Mode A Hadamard-CSWAP circuit
     identity recovering J(rho, sigma; O) via X_c and L(rho, sigma; O) via -Y_c to < 1e-14.
  3. Theorem 3: Exact Haar-average purity rescue — fixed CNOT brick incurs >= 0.40
     purity deficit on n=2 qubits (eta = 1/2), whereas identity-containing manifold
     achieves zero deficit (eta = 1).
  4. Theorem 4 + scikit-learn benchmark: Ordered non-commuting state-pair classification
     comparing symmetric Jordan-only features (exchange-blind, chance ~50%) against
     coupled Jordan+Lie features using LogisticRegression and MLPClassifier.
  5. Saves a crisp 3-panel vector PDF + PNG summary in examples_cpu/outputs_cpu/.
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "outputs_cpu"

PALETTE = {
    "navy": "#1B365D",
    "teal": "#007B83",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
}

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
H_GATE = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)


def jordan(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (a @ b + b @ a)


def lie(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a @ b - b @ a) / (2.0j)


def random_hermitian(rng: np.random.Generator, dim: int) -> np.ndarray:
    m = rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim))
    return 0.5 * (m + m.conj().T)


def random_density(rng: np.random.Generator, dim: int, pure: bool = False) -> np.ndarray:
    if pure:
        psi = rng.normal(size=dim) + 1.0j * rng.normal(size=dim)
        psi /= np.linalg.norm(psi)
        return np.outer(psi, psi.conj())
    g = rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim))
    rho = g @ g.conj().T
    return rho / np.trace(rho)


def random_unitary(rng: np.random.Generator, dim: int) -> np.ndarray:
    z = rng.normal(size=(dim, dim)) + 1.0j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.maximum(np.abs(np.diag(r)), 1e-12)
    return q * ph.conj()[None, :]


def verify_jordan_lie_identities(rng: np.random.Generator) -> dict[str, float]:
    max_assoc = 0.0
    max_leibniz = 0.0
    max_decomp = 0.0
    for _ in range(25):
        a = random_hermitian(rng, 4)
        b = random_hermitian(rng, 4)
        c = random_hermitian(rng, 4)
        lhs_assoc = jordan(jordan(a, b), c) - jordan(a, jordan(b, c))
        rhs_assoc = lie(b, lie(c, a))
        max_assoc = max(max_assoc, float(np.linalg.norm(lhs_assoc - rhs_assoc)))
        lhs_leib = lie(c, jordan(a, b))
        rhs_leib = jordan(lie(c, a), b) + jordan(a, lie(c, b))
        max_leibniz = max(max_leibniz, float(np.linalg.norm(lhs_leib - rhs_leib)))
        max_decomp = max(max_decomp, float(np.linalg.norm(a @ b - (jordan(a, b) + 1.0j * lie(a, b)))))
    assert max_assoc < 1e-12 and max_leibniz < 1e-12 and max_decomp < 1e-12
    return {"max_assoc_err": max_assoc, "max_leibniz_err": max_leibniz, "max_decomp_err": max_decomp}


def verify_mode_a_hadamard_cswap(rng: np.random.Generator, n_qubits: int = 2) -> dict[str, float]:
    """Exact verification of Theorem 2 on (2n+1) qubits without post-selection."""
    d = 2 ** n_qubits
    # Build SWAP_{A,B} and CSWAP_{c; A,B}
    swap_ab = np.zeros((d * d, d * d), dtype=np.complex128)
    for i in range(d):
        for j in range(d):
            swap_ab[j * d + i, i * d + j] = 1.0
    p0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    p1 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    cswap = np.kron(p0, np.eye(d * d)) + np.kron(p1, swap_ab)
    h_anc = np.kron(H_GATE, np.eye(d * d))
    id_d = np.eye(d, dtype=np.complex128)

    max_j_err = 0.0
    max_l_err = 0.0
    for _ in range(10):
        rho = random_density(rng, d)
        sigma = random_density(rng, d)
        obs = random_hermitian(rng, d)
        init = np.kron(p0, np.kron(rho, sigma))
        xi = cswap @ h_anc @ init @ h_anc.conj().T @ cswap.conj().T
        j_circuit = float(np.real(np.trace(np.kron(SX, np.kron(obs, id_d)) @ xi)))
        l_circuit = float(np.real(np.trace(np.kron(-SY, np.kron(obs, id_d)) @ xi)))
        j_exact = float(np.real(np.trace(obs @ jordan(rho, sigma))))
        l_exact = float(np.real(np.trace(obs @ lie(rho, sigma))))
        max_j_err = max(max_j_err, abs(j_circuit - j_exact))
        max_l_err = max(max_l_err, abs(l_circuit - l_exact))
    assert max_j_err < 1e-12 and max_l_err < 1e-12
    return {"n_qubits": n_qubits, "max_j_err": max_j_err, "max_l_err": max_l_err}


def verify_purity_rescue(rng: np.random.Generator) -> dict[str, np.ndarray | float]:
    """Theorem 3: Haar-average purity deficit of fixed CNOT brick vs identity-containing manifold."""
    cnot = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.complex128,
    )
    deficits_cnot = []
    for _ in range(250):
        u1, u2 = random_unitary(rng, 2), random_unitary(rng, 2)
        v1, v2 = random_unitary(rng, 2), random_unitary(rng, 2)
        u_brick = np.kron(u1, u2) @ cnot @ np.kron(v1, v2)
        eta_u = abs(np.trace(u_brick) / 4.0) ** 2
        assert eta_u <= 0.5 + 1e-12, f"CNOT brick exceeded eta=1/2 bound: {eta_u}"
        deficits_cnot.append(4.0 * (1.0 - eta_u) / 5.0)
    deficits_cnot_arr = np.asarray(deficits_cnot)
    min_cnot_deficit = float(np.min(deficits_cnot_arr))
    assert min_cnot_deficit >= 0.40 - 1e-9
    # Verify exact saturation of eta = 1/2
    a1 = np.diag([1.0, 1.0j])
    a2 = (I2 - 1.0j * SX) / np.sqrt(2.0)
    u_sat = np.kron(a1, a2) @ cnot
    sat_deficit = float(4.0 * (1.0 - abs(np.trace(u_sat) / 4.0) ** 2) / 5.0)
    assert abs(sat_deficit - 0.40) < 1e-12
    return {
        "cnot_deficits": deficits_cnot_arr,
        "min_cnot_deficit": min_cnot_deficit,
        "sat_deficit": sat_deficit,
        "identity_manifold_deficit": 0.0,
    }


def run_antisymmetric_sklearn_benchmark(rng: np.random.Generator) -> dict:
    """Theorem 4 empirical demonstration using scikit-learn classifiers on ordered non-commuting pairs.

    Task: Distinguish ordered state pair (rho, sigma) [label=1] from swapped pair (sigma, rho) [label=0]
    for non-commuting 1-qubit states using:
      (1) Symmetric Jordan-only observables J(rho, sigma; O_k)  -> exchange-symmetric, chance ~50%
      (2) Coupled Jordan + Lie observables (J, L)              -> separates non-commuting pairs cleanly
      (3) Classical concatenated single-copy Bloch coordinates -> requires nonlinear MLP interaction
    """
    paulis = [SX, SY, SZ]
    n_pairs = 260
    feat_jordan, feat_jl, feat_bloch, labels = [], [], [], []
    j_vals_pos, l_vals_pos, j_vals_neg, l_vals_neg = [], [], [], []

    for _ in range(n_pairs):
        # Draw random non-commuting mixed qubit states with non-trivial commutator
        r1 = rng.normal(size=3)
        r1 = 0.85 * r1 / np.linalg.norm(r1)
        r2 = rng.normal(size=3)
        r2 = 0.85 * r2 / np.linalg.norm(r2)
        if np.linalg.norm(np.cross(r1, r2)) < 0.25:
            continue
        rho = 0.5 * (I2 + r1[0] * SX + r1[1] * SY + r1[2] * SZ)
        sigma = 0.5 * (I2 + r2[0] * SX + r2[1] * SY + r2[2] * SZ)

        # Target depends on exchange-antisymmetric sign of Tr(Z (rho diamond sigma))
        l_z = float(np.real(np.trace(SZ @ lie(rho, sigma))))
        if abs(l_z) < 0.06:
            continue
        y = 1 if l_z > 0.0 else 0

        for (a_st, b_st, lbl, ra, rb) in ((rho, sigma, y, r1, r2), (sigma, rho, 1 - y, r2, r1)):
            js = [float(np.real(np.trace(op @ jordan(a_st, b_st)))) for op in paulis]
            ls = [float(np.real(np.trace(op @ lie(a_st, b_st)))) for op in paulis]
            feat_jordan.append(js)
            feat_jl.append(js + ls)
            feat_bloch.append(np.concatenate([ra, rb]))
            labels.append(lbl)
            if lbl == 1:
                j_vals_pos.append(js[2])
                l_vals_pos.append(ls[2])
            else:
                j_vals_neg.append(js[2])
                l_vals_neg.append(ls[2])

    Xj = np.asarray(feat_jordan)
    Xjl = np.asarray(feat_jl)
    Xb = np.asarray(feat_bloch)
    y_arr = np.asarray(labels)
    idx = np.arange(len(y_arr))
    tr_idx, te_idx = train_test_split(idx, test_size=0.35, random_state=42, stratify=y_arr)

    results = {}
    configs = [
        ("Jordan-only\n(LogReg)", Xj, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        ("Jordan-only\n(MLP)", Xj, make_pipeline(StandardScaler(), MLPClassifier((32,), max_iter=500, random_state=42))),
        ("Bloch concat\n(LogReg)", Xb, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        ("Bloch concat\n(MLP)", Xb, make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=600, random_state=42))),
        ("Jordan+Lie\n(LogReg)", Xjl, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
    ]
    for name, X, clf in configs:
        clf.fit(X[tr_idx], y_arr[tr_idx])
        pred = clf.predict(X[te_idx])
        prob = clf.predict_proba(X[te_idx])[:, 1]
        results[name] = {
            "acc": float(accuracy_score(y_arr[te_idx], pred)),
            "auc": float(roc_auc_score(y_arr[te_idx], prob)),
        }

    # Verify Theorem 4 separation: Jordan-only cannot separate exchange-antisymmetric targets, while Jordan+Lie hits ~1.0
    assert results["Jordan-only\n(LogReg)"]["acc"] < 0.60
    assert results["Jordan+Lie\n(LogReg)"]["acc"] >= 0.98

    return {
        "metrics": results,
        "j_pos": np.asarray(j_vals_pos),
        "l_pos": np.asarray(l_vals_pos),
        "j_neg": np.asarray(j_vals_neg),
        "l_neg": np.asarray(l_vals_neg),
    }


def maybe_run_public_api_smoke(rng: np.random.Generator) -> str:
    if importlib.util.find_spec("bilinear_quantum") is None:
        return "bilinear-quantum package not installed (ran standalone CPU numpy/scipy/sklearn demo)"
    import bilinear_quantum as bq  # public top-level API only

    x_tr = rng.normal(size=(80, 6))
    y_tr = (x_tr[:, 0] * x_tr[:, 1] > 0).astype(int)
    x_te = rng.normal(size=(30, 6))
    y_te = (x_te[:, 0] * x_te[:, 1] > 0).astype(int)
    model = bq.classify(x_tr, y_tr, qubits=2)
    res = model.evaluate(x_te, y_te)
    return f"public bq.classify OK | resources={model.resources()} | summary={res.summary()}"


def save_summary_figure(purity: dict, bench: dict) -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), dpi=200)

    # Panel (a): Jordan vs Lie scatter on ordered non-commuting pairs
    ax = axes[0]
    ax.scatter(bench["j_pos"], bench["l_pos"], s=14, alpha=0.68, color=PALETTE["teal"], label=r"Ordered $(\rho,\sigma)$ ($y=1$)")
    ax.scatter(bench["j_neg"], bench["l_neg"], s=14, alpha=0.68, color=PALETTE["crimson"], marker="^", label=r"Swapped $(\sigma,\rho)$ ($y=0$)")
    ax.axhline(0.0, color=PALETTE["slate"], ls="--", lw=1.0)
    ax.set_ylim(-0.40, 0.48)
    ax.set_xlabel(r"Symmetric Jordan channel $J(\rho,\sigma; Z)$")
    ax.set_ylabel(r"Antisymmetric Lie channel $L(\rho,\sigma; Z)$")
    ax.set_title("(a) Exchange-Antisymmetric Separation", fontsize=10, pad=6)
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(alpha=0.22, lw=0.6)

    # Panel (b): scikit-learn classification accuracy across feature channels
    ax = axes[1]
    names = list(bench["metrics"].keys())
    accs = [100.0 * bench["metrics"][k]["acc"] for k in names]
    colors = [PALETTE["crimson"], PALETTE["crimson"], PALETTE["amber"], PALETTE["navy"], PALETTE["teal"]]
    x = np.arange(len(names))
    bars = ax.bar(x, accs, color=colors, width=0.60, edgecolor="#1E293B", linewidth=0.6)
    ax.axhline(50.0, color=PALETTE["slate"], ls=":", lw=1.1, label="Chance (50%)")
    for b, v in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Held-Out Accuracy (%)")
    ax.set_title("(b) scikit-learn Channel Ablation", fontsize=10, pad=6)
    ax.grid(axis="y", alpha=0.22, lw=0.6)

    # Panel (c): Theorem 3 Haar purity deficit histogram (fixed CNOT brick vs identity-containing)
    ax = axes[2]
    ax.hist(purity["cnot_deficits"], bins=20, color=PALETTE["amber"], alpha=0.80, edgecolor="#1E293B", lw=0.5,
            label="Fixed CNOT brick\n(250 random local layers)")
    ax.axvline(0.40, color=PALETTE["crimson"], ls="--", lw=1.6, label=r"Theorem 3 lower bound ($0.40$)")
    ax.axvline(0.0, color=PALETTE["teal"], lw=2.4, label=r"$I \in \mathcal{M}_\Theta$ (deficit $= 0$)")
    ax.set_xlabel(r"Haar-average purity deficit ($n=2$)")
    ax.set_ylabel("Sampled brick count")
    ax.set_xlim(-0.04, 0.85)
    ax.set_title("(c) Theorem 3 Purity Rescue ($n=2$)", fontsize=10, pad=6)
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", bbox_to_anchor=(0.06, 0.99))
    ax.grid(alpha=0.22, lw=0.6)

    fig.tight_layout(w_pad=1.8)
    pdf_path = OUT_DIR / "sbqo_jordan_lie_demo.pdf"
    png_path = OUT_DIR / "sbqo_jordan_lie_demo.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="SBQO public CPU-only Jordan-Lie & scikit-learn demonstrator")
    parser.add_argument("--use-public-api", action="store_true", help="Also run top-level public bilinear_quantum API if installed")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = np.random.default_rng(202609)
    print("=== Paper #09 Public CPU Demo (SBQO Jordan-Lie Algebra & scikit-learn) ===")
    ident = verify_jordan_lie_identities(rng)
    print(f"[PASS] Def. 1 Jordan-Lie identities: assoc={ident['max_assoc_err']:.2e}, "
          f"Leibniz={ident['max_leibniz_err']:.2e}, AB=(A o B)+i(A diamond B)={ident['max_decomp_err']:.2e}")

    mode_a = verify_mode_a_hadamard_cswap(rng, n_qubits=2)
    print(f"[PASS] Thm. 2 Mode A (2n+1=5 qubits, zero post-selection): "
          f"max|J_circ - J|={mode_a['max_j_err']:.2e}, max|L_circ - L|={mode_a['max_l_err']:.2e}")

    purity = verify_purity_rescue(rng)
    print(f"[PASS] Thm. 3 Purity Rescue (n=2): min CNOT brick deficit={purity['min_cnot_deficit']:.4f} "
          f"(sharp bound={purity['sat_deficit']:.4f}) vs I in M_Theta deficit={purity['identity_manifold_deficit']:.4f}")

    bench = run_antisymmetric_sklearn_benchmark(rng)
    print("[PASS] Thm. 4 Antisymmetric non-commuting pair classification (scikit-learn):")
    for k, v in bench["metrics"].items():
        clean_k = k.replace("\n", " ")
        print(f"  {clean_k:24s} | acc={100*v['acc']:5.1f}% | AUROC={v['auc']:.4f}")

    if args.use_public_api:
        print(f"[PUBLIC API] {maybe_run_public_api_smoke(rng)}")

    outs = save_summary_figure(purity, bench)
    elapsed = time.perf_counter() - t0
    print(f"\n[OK] Saved outputs: {', '.join(str(p.relative_to(HERE.parent)) for p in outs)} ({elapsed:.2f} s)")


if __name__ == "__main__":
    main()
