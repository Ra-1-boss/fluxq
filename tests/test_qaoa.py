"""
Tests for fluxq/solvers/qaoa_solver.py.

Plan test 1 (docs/qaoa-plan.md, section 8): for EVERY bitstring of the
stage 1 and stage 2 QUBOs, the Ising energy equals x @ Q @ x.

Plan test 2: the diagonal of the Qiskit cost operator equals x @ Q @ x at
every basis index, where bit j of the index is x[j]. These tests SKIP when
Qiskit is not installed; a skip is not a pass (run pytest with -rs).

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
from fluxq.solvers.qaoa_solver import qubo_to_ising, ising_energies, ising_to_sparse_pauli_op

QISKIT_SKIP = "Qiskit is not installed. Run 'pip install qiskit' to run all tests."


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