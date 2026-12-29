"""
QAOA support for FluxQ (work in progress).

This module holds the numpy-only QUBO -> Ising conversion and the builder of
the Qiskit cost operator. It must stay importable without Qiskit: Qiskit is
imported only inside the functions that need it (see docs/qaoa-plan.md,
sections 2 and 5).

Convention
----------
QUBO:  E(x) = sum_i Q[i,i] x_i + sum_{i<j} Q[i,j] x_i x_j  = x @ Q @ x,
       with Q upper-triangular (FluxQ convention).
Ising: substitute x_i = (1 - Z_i)/2, so bit 1 corresponds to Z eigenvalue -1.

    E = constant + sum_i h[i] Z_i + sum_{i<j} J[i,j] Z_i Z_j

    constant      = sum_i Q[i,i]/2 + sum_{i<j} Q[i,j]/4
    h[i]          = -Q[i,i]/2 - (1/4) * sum_{j != i} Q[min(i,j), max(i,j)]
    J[i,j] (i<j)  = Q[i,j]/4

Qubit order: qubit i carries x[i]. In the operator's matrix, bit j of the
basis index is x[j] (the same order as brute_force). This is checked in
tests/test_qaoa.py (plan, test 2).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def qubo_to_ising(Q: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Convert an upper-triangular QUBO matrix to Ising coefficients.

    Parameters
    ----------
    Q : np.ndarray, shape (n, n)
        Upper-triangular QUBO matrix, E(x) = x @ Q @ x.

    Returns
    -------
    constant : float
    h : np.ndarray, shape (n,)
        Coefficients of the single-Z terms.
    J : np.ndarray, shape (n, n)
        Upper-triangular (zero diagonal); J[i, j] with i < j is the
        coefficient of Z_i Z_j.

    Raises
    ------
    ValueError
        If Q is not a square 2-D array, or has a nonzero entry below the
        diagonal.
    """
    Q = np.asarray(Q, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Q must be a square 2-D array, got shape {Q.shape}.")
    if np.any(np.tril(Q, k=-1) != 0.0):
        raise ValueError("Q must be upper-triangular (nonzero entry below the diagonal).")

    diag = np.diag(Q)
    upper = np.triu(Q, k=1)

    constant = float(diag.sum() / 2.0 + upper.sum() / 4.0)
    # For upper-triangular Q: row sum of `upper` = sum_{j>i} Q[i,j],
    # column sum of `upper` = sum_{j<i} Q[j,i]; together = sum_{j != i}.
    h = -diag / 2.0 - (upper.sum(axis=1) + upper.sum(axis=0)) / 4.0
    J = upper / 4.0
    return constant, h, J


def ising_energies(constant: float, h: np.ndarray, J: np.ndarray, X: np.ndarray) -> np.ndarray:
    """
    Ising energy of each bitstring in X, using Z_i = 1 - 2 x_i.

    Parameters
    ----------
    constant, h, J : as returned by qubo_to_ising.
    X : np.ndarray, shape (batch, n)
        Each row is a 0/1 vector x.

    Returns
    -------
    np.ndarray, shape (batch,)
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != h.shape[0]:
        raise ValueError(f"X must have shape (batch, {h.shape[0]}), got {X.shape}.")
    Z = 1.0 - 2.0 * X
    return constant + Z @ h + np.einsum("bi,ij,bj->b", Z, J, Z)


def ising_to_sparse_pauli_op(constant: float, h: np.ndarray, J: np.ndarray):
    """
    Build the cost operator H = constant*I + sum h_i Z_i + sum J_ij Z_i Z_j.

    Parameters
    ----------
    constant, h, J : as returned by qubo_to_ising.

    Returns
    -------
    qiskit.quantum_info.SparsePauliOp on len(h) qubits.

    Raises
    ------
    ValueError
        If J does not match h, or has a nonzero entry on or below the diagonal.
    ImportError
        If Qiskit is not installed.
    """
    h = np.asarray(h, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    n = h.shape[0]
    if J.shape != (n, n):
        raise ValueError(f"J must have shape ({n}, {n}), got {J.shape}.")
    if np.any(np.tril(J) != 0.0):
        raise ValueError("J may only hold entries above the diagonal (i < j).")

    try:
        from qiskit.quantum_info import SparsePauliOp
    except ImportError as exc:
        raise ImportError(
            "Qiskit is required for QAOA support. Install it with: pip install qiskit"
        ) from exc

    terms = [("", [], float(constant))]
    terms += [("Z", [i], float(h[i])) for i in range(n)]
    terms += [
        ("ZZ", [i, j], float(J[i, j]))
        for i in range(n)
        for j in range(i + 1, n)
        if J[i, j] != 0.0
    ]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)