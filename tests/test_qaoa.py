"""
Tests for fluxq/solvers/qaoa_solver.py (numpy-only part).

Plan test 1 (docs/qaoa-plan.md, section 8): for EVERY bitstring of the
stage 1 and stage 2 QUBOs, the Ising energy equals x @ Q @ x.

Tolerance, with its reason: the Ising energy and x @ Q @ x add the same
terms in a different order, so they can differ by float64 rounding.
Rounding error of a sum of a few hundred terms is at most about
(number of terms) * 1.1e-16 * sum|terms|, which for these matrices is
below 1e-13 * sum|Q|. The tolerance used is 1e-12 * sum|Q|, i.e. about
10 times that bound. The tiny hand-checked case uses dyadic numbers
(3, 4, 5, halves, quarters), which float64 represents exactly, so it is
compared with exact equality.
"""
import numpy as np
import pytest

from fluxq.data.grid_builder import make_toy_generators
from fluxq.qubo.builder import QUBOBuilder, LambdaConfig
from fluxq.solvers.qaoa_solver import qubo_to_ising, ising_energies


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


@pytest.mark.parametrize(
    "make_Q, expected_n",
    [(stage1_Q, 9), (stage2_Q, 14)],
    ids=["stage1_9_qubits", "stage2_14_qubits"],
)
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