"""
Tests for fluxq/solvers/qaoa_solver.py.

Plan test 1 (docs/qaoa-plan.md, section 8): for EVERY bitstring of the
stage 1 and stage 2 QUBOs, the Ising energy equals x @ Q @ x.

Plan test 2: the diagonal of the Qiskit cost operator equals x @ Q @ x at
every basis index, where bit j of the index is x[j]. These tests SKIP when
Qiskit is not installed; a skip is not a pass (run pytest with -rs).

Plan test 3: with gamma = 0 the QAOA state is uniform, so <H> is the mean of
E over all bitstrings. This alone cannot detect swapped or wrongly signed
angles (beta = 0 also gives a uniform distribution), so a second test compares
nonzero angles with a numpy-only simulation of the same circuit.

Plan test 5: our Ising operator equals the one qiskit-optimization builds
from the same QUBO, term by term, including the constant.

Plan test 4: stage 1 end to end, p=1. It checks the exact reference, the
search and the measures. It does NOT require QAOA to perform well. Run with
-s to see the numbers.

Probability tolerance, with its reason: a few hundred gates, each with
float64 rounding near 1e-16, should stay far below 1e-12 (absolute).

Tolerance, with its reason: the Ising energy and x @ Q @ x add the same
terms in a different order, so they can differ by float64 rounding.
Rounding error of a sum of a few hundred terms is at most about
(number of terms) * 1.1e-16 * sum|terms|, which for these matrices is
below 1e-13 * sum|Q|. The tolerance used is 1e-12 * sum|Q|, i.e. about
10 times that bound. The tiny hand-checked cases use dyadic numbers
(3, 4, 5, halves, quarters), which float64 represents exactly, so they are
compared with exact equality.
"""
import sys

import numpy as np
import pytest

from fluxq.data.grid_builder import make_toy_generators
from fluxq.qubo.builder import QUBOBuilder, LambdaConfig
from fluxq.qubo.validator import actual_total_cost, check_mut_mdt_feasibility, power_imbalance
from fluxq.solvers.qaoa_solver import (
    qubo_to_ising,
    ising_energies,
    ising_to_sparse_pauli_op,
    qaoa_probabilities,
    optimize_p1,
    success_metrics,
)

QISKIT_SKIP = "Qiskit is not installed. Run 'pip install qiskit' to run all tests."
QISKIT_OPT_SKIP = (
    "qiskit-optimization is not installed. Run 'pip install qiskit-optimization' to run all tests."
)


def all_bitstrings(n):
    """All 2^n bitstrings; bit j of the row index is x[j] (as in brute_force)."""
    idx = np.arange(1 << n, dtype=np.uint32)
    return ((idx[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.float64)


def stage1_Q():
    """Stage 1: 3 toy units, T=3, MUT/MDT off, demand 250 350 300, lambda_1 = 2 x suggest_lambda()."""
    gens = make_toy_generators()
    b = QUBOBuilder(gens, 3, enable_mut_mdt=False)
    lam1 = 2.0 * b.suggest_lambda()
    Q = b.build(np.array([250.0, 350.0, 300.0]), LambdaConfig(lambda_1=lam1))
    return Q, b.n_vars


def stage2_Q():
    """Stage 2: coal_baseload + gas_combined, T=4, MUT/MDT on, demand 200 350 350 150."""
    gens = make_toy_generators()[:2]
    b = QUBOBuilder(gens, 4, enable_mut_mdt=True)
    lam1 = 2.0 * b.suggest_lambda()
    l34 = 2400.0
    link = b.suggest_lambda_link(l34, l34)
    assert link == 7200.0
    Q = b.build(
        np.array([200.0, 350.0, 350.0, 150.0]),
        LambdaConfig(lambda_1=lam1, lambda_3=l34, lambda_4=l34, lambda_link=link),
    )
    return Q, b.n_vars


STAGES = pytest.mark.parametrize(
    "make_Q, expected_n",
    [(stage1_Q, 9), (stage2_Q, 14)],
    ids=["stage1_9_qubits", "stage2_14_qubits"],
)


def operator_diagonal(op):
    """
    Diagonal of the operator's matrix, after checking that nothing is off the
    diagonal. Sparse on purpose: a dense 14-qubit matrix is about 4.3 GB.
    """
    m = op.to_matrix(sparse=True).tocoo()
    assert np.all(m.data[m.row != m.col] == 0.0)
    return m.diagonal()


def test_hand_checked_two_variable_case():
    # E = 3 x0 + 5 x1 + 4 x0 x1
    Q = np.array([[3.0, 4.0], [0.0, 5.0]])
    constant, h, J = qubo_to_ising(Q)
    assert constant == 5.0
    assert np.array_equal(h, np.array([-2.5, -3.5]))
    assert np.array_equal(J, np.array([[0.0, 1.0], [0.0, 0.0]]))
    X = all_bitstrings(2)  # rows: (0,0), (1,0), (0,1), (1,1)
    assert np.array_equal(ising_energies(constant, h, J, X), np.array([0.0, 3.0, 5.0, 12.0]))


def test_rejects_lower_triangular_entry():
    Q = np.array([[1.0, 0.0], [2.0, 1.0]])
    with pytest.raises(ValueError):
        qubo_to_ising(Q)


def test_rejects_non_square():
    with pytest.raises(ValueError):
        qubo_to_ising(np.zeros((2, 3)))


@STAGES
def test_ising_equals_qubo_for_every_bitstring(make_Q, expected_n):
    Q, n = make_Q()
    assert n == expected_n
    constant, h, J = qubo_to_ising(Q)

    assert h.shape == (n,)
    assert J.shape == (n, n)
    assert np.all(np.tril(J) == 0.0)  # J holds only i < j entries

    X = all_bitstrings(n)
    e_qubo = np.einsum("bi,ij,bj->b", X, Q, X)
    e_ising = ising_energies(constant, h, J, X)

    tol = 1e-12 * np.abs(Q).sum()
    worst = np.max(np.abs(e_qubo - e_ising))
    assert worst <= tol, f"max |QUBO - Ising| = {worst:.3e} exceeds tolerance {tol:.3e}"

    # The unique ground state must be the same bitstring in both forms.
    ground_qubo = np.flatnonzero(e_qubo <= e_qubo.min() + tol)
    ground_ising = np.flatnonzero(e_ising <= e_ising.min() + tol)
    assert len(ground_qubo) == 1
    assert np.array_equal(ground_qubo, ground_ising)


def test_operator_rejects_bad_J():
    with pytest.raises(ValueError):
        ising_to_sparse_pauli_op(0.0, np.zeros(2), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        ising_to_sparse_pauli_op(0.0, np.zeros(2), np.array([[0.0, 0.0], [1.0, 0.0]]))
    with pytest.raises(ValueError):
        ising_to_sparse_pauli_op(0.0, np.zeros(2), np.eye(2))


def test_operator_without_qiskit_gives_clear_error(monkeypatch):
    # A None entry in sys.modules makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, "qiskit.quantum_info", None)
    with pytest.raises(ImportError, match="pip install qiskit"):
        ising_to_sparse_pauli_op(0.0, np.zeros(1), np.zeros((1, 1)))


def test_operator_hand_checked_two_variable_case():
    pytest.importorskip("qiskit", reason=QISKIT_SKIP)
    Q = np.array([[3.0, 4.0], [0.0, 5.0]])
    op = ising_to_sparse_pauli_op(*qubo_to_ising(Q))
    assert op.num_qubits == 2
    # x0 and x1 have different costs, so a swapped qubit order would fail here.
    assert np.array_equal(operator_diagonal(op), np.array([0.0, 3.0, 5.0, 12.0]))


@STAGES
def test_operator_diagonal_equals_qubo_for_every_bitstring(make_Q, expected_n):
    pytest.importorskip("qiskit", reason=QISKIT_SKIP)
    Q, n = make_Q()
    op = ising_to_sparse_pauli_op(*qubo_to_ising(Q))
    assert op.num_qubits == expected_n == n

    diag = operator_diagonal(op)
    assert diag.shape == (1 << n,)
    assert np.all(diag.imag == 0.0)

    X = all_bitstrings(n)
    e_qubo = np.einsum("bi,ij,bj->b", X, Q, X)
    tol = 1e-12 * np.abs(Q).sum()
    worst = np.max(np.abs(diag.real - e_qubo))
    assert worst <= tol, f"max |operator - QUBO| = {worst:.3e} exceeds tolerance {tol:.3e}"

    # Negative control: the reversed bit order must NOT match.
    X_rev = X[:, ::-1]
    e_rev = np.einsum("bi,ij,bj->b", X_rev, Q, X_rev)
    assert np.max(np.abs(diag.real - e_rev)) > tol


def numpy_qaoa_probabilities(E, gammas, betas, n):
    """
    Independent reference: start uniform; per layer apply exp(-i gamma E),
    then exp(-i beta X) on every qubit. No Qiskit.
    """
    psi = np.full(1 << n, 2.0 ** (-n / 2), dtype=np.complex128)
    for gamma, beta in zip(gammas, betas):
        psi = psi * np.exp(-1j * gamma * E)
        for q in range(n):
            pair = psi.reshape(-1, 2, 1 << q)  # axis 1 is bit q of the index
            a0 = pair[:, 0].copy()
            a1 = pair[:, 1].copy()
            pair[:, 0] = np.cos(beta) * a0 - 1j * np.sin(beta) * a1
            pair[:, 1] = np.cos(beta) * a1 - 1j * np.sin(beta) * a0
    return np.abs(psi) ** 2


@STAGES
def test_gamma_zero_gives_uniform_state_and_mean_energy(make_Q, expected_n):
    pytest.importorskip("qiskit", reason=QISKIT_SKIP)
    Q, n = make_Q()
    assert n == expected_n
    op = ising_to_sparse_pauli_op(*qubo_to_ising(Q))
    X = all_bitstrings(n)
    E = np.einsum("bi,ij,bj->b", X, Q, X)

    for betas in ([0.4], [0.4, 0.9]):
        probs = qaoa_probabilities(op, [0.0] * len(betas), betas)
        assert probs.shape == (1 << n,)
        assert np.max(np.abs(probs - 1.0 / (1 << n))) <= 1e-12
        assert abs(probs @ E - E.mean()) <= 1e-12 * np.abs(Q).sum()


@STAGES
def test_probabilities_match_numpy_reference(make_Q, expected_n):
    pytest.importorskip("qiskit", reason=QISKIT_SKIP)
    Q, n = make_Q()
    assert n == expected_n
    op = ising_to_sparse_pauli_op(*qubo_to_ising(Q))
    X = all_bitstrings(n)
    E = np.einsum("bi,ij,bj->b", X, Q, X)
    scale = np.abs(Q).max()  # keeps gamma * E to moderate phases

    for gammas, betas in (([0.7 / scale], [0.4]), ([0.7 / scale, 1.3 / scale], [0.4, 0.9])):
        probs = qaoa_probabilities(op, gammas, betas)
        ref = numpy_qaoa_probabilities(E, gammas, betas, n)
        assert np.ptp(ref) > 1e-6  # not uniform, so the comparison means something
        worst = np.max(np.abs(probs - ref))
        assert worst <= 1e-12, f"max probability difference = {worst:.3e}"


def test_probabilities_reject_bad_angle_lengths():
    with pytest.raises(ValueError):
        qaoa_probabilities(None, [], [])
    with pytest.raises(ValueError):
        qaoa_probabilities(None, [0.1, 0.2], [0.3])


def test_probabilities_without_qiskit_give_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit.quantum_info", None)
    with pytest.raises(ImportError, match="pip install qiskit"):
        qaoa_probabilities(None, [0.1], [0.2])


def pauli_coefficients(op):
    """{label: coefficient} with repeated labels summed."""
    coeffs = {}
    for label, c in zip(op.paulis.to_labels(), op.coeffs):
        coeffs[label] = coeffs.get(label, 0.0) + c
    return coeffs


@STAGES
def test_operator_matches_qiskit_optimization(make_Q, expected_n):
    pytest.importorskip("qiskit_optimization", reason=QISKIT_OPT_SKIP)
    from qiskit_optimization import QuadraticProgram

    Q, n = make_Q()
    assert n == expected_n
    constant, h, J = qubo_to_ising(Q)
    ours = pauli_coefficients(ising_to_sparse_pauli_op(constant, h, J))

    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(f"x{i}")
    qp.minimize(
        linear=np.diag(Q).tolist(),
        quadratic={
            (f"x{i}", f"x{j}"): float(Q[i, j])
            for i in range(n)
            for j in range(i + 1, n)
            if Q[i, j] != 0.0
        },
    )
    their_op, offset = qp.to_ising()
    assert their_op.num_qubits == n
    theirs = pauli_coefficients(their_op)

    # Their constant is returned separately; any identity term counts too.
    identity = "I" * n
    tol = 1e-12 * np.abs(Q).sum()
    assert abs(ours.pop(identity, 0.0) - (theirs.pop(identity, 0.0) + offset)) <= tol
    for label in set(ours) | set(theirs):
        diff = abs(ours.get(label, 0.0) - theirs.get(label, 0.0))
        assert diff <= tol, f"coefficient of {label} differs by {diff:.3e}"


def test_success_metrics_hand_checked():
    probs = np.array([0.125, 0.25, 0.125, 0.5])
    feasible = np.array([True, False, True, False])
    m = success_metrics(probs, np.array([0.0, 3.0, 5.0, 12.0]), feasible, 0.0)
    assert m["p_opt"] == 0.125
    assert m["p_feasible"] == 0.25
    assert m["r"] == (12.0 - 7.375) / 12.0
    assert m["r_uniform"] == (12.0 - 5.0) / 12.0
    assert m["p_opt_uniform"] == 0.25
    assert m["n_ground"] == 1

    # Two degenerate ground states: both must be counted.
    m = success_metrics(probs, np.array([0.0, 0.0, 5.0, 12.0]), feasible, 0.0)
    assert m["n_ground"] == 2
    assert m["p_opt"] == 0.375
    assert m["p_opt_uniform"] == 0.5


def test_stage1_end_to_end():
    pytest.importorskip("qiskit", reason=QISKIT_SKIP)
    pytest.importorskip("scipy", reason="scipy is not installed. Run 'pip install scipy'.")

    gens = make_toy_generators()
    demand = np.array([250.0, 350.0, 300.0])
    T = 3
    Q, n = stage1_Q()
    X = all_bitstrings(n)
    E = np.einsum("bi,ij,bj->b", X, Q, X)
    tol = 1e-12 * np.abs(Q).sum()

    # Unit outputs and demand are whole MW, so balance is checked exactly.
    balanced = np.array([np.all(power_imbalance(x, gens, demand, T) == 0.0) for x in X])
    mut_ok = np.array([check_mut_mdt_feasibility(x, gens, T)["feasible"] for x in X])

    # Exact reference: the values recorded when stage 1 was chosen.
    ground = np.flatnonzero(E <= E.min() + tol)
    assert len(ground) == 1
    assert balanced[ground[0]]
    assert actual_total_cost(X[ground[0]], gens, T)["total"] == 37050.0
    assert abs(np.sort(E)[1] - E.min() - 2000.0) <= tol

    op = ising_to_sparse_pauli_op(*qubo_to_ising(Q))
    best = optimize_p1(op, E)
    probs = qaoa_probabilities(op, [best["gamma"]], [best["beta"]])

    ref = numpy_qaoa_probabilities(E, [best["gamma"]], [best["beta"]], n)
    assert np.max(np.abs(probs - ref)) <= 1e-12
    assert abs(probs.sum() - 1.0) <= 1e-12
    assert abs(best["expectation"] - probs @ E) <= tol
    assert best["expectation"] <= best["grid_expectation"]
    assert best["grid_expectation"] <= E.mean() + tol  # gamma = 0 is on the grid

    m = success_metrics(probs, E, balanced, tol)
    m_mut = success_metrics(probs, E, balanced & mut_ok, tol)
    assert m["n_ground"] == 1
    assert m["p_opt_uniform"] == 1.0 / 512
    print(
        f"\nstage 1, p=1: gamma={best['gamma']:.6e} beta={best['beta']:.6f} "
        f"evaluations={best['evaluations']}\n"
        f"  P_opt={m['p_opt']:.6f} (uniform {m['p_opt_uniform']:.6f})\n"
        f"  P_balanced={m['p_feasible']:.6f} (uniform {balanced.mean():.6f})\n"
        f"  P_balanced_and_MUT_MDT={m_mut['p_feasible']:.6f} "
        f"(uniform {(balanced & mut_ok).mean():.6f})\n"
        f"  r={m['r']:.6f} (uniform {m['r_uniform']:.6f})"
    )