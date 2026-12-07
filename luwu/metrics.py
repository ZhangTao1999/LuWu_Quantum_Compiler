"""Circuit resource metrics, multi-objective scoring, and exact small-circuit unitary oracle."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict, Tuple

import numpy as np
import pyzx as zx


# Standard multi-objective weights for Clifford+T circuit optimization
CLIFFORD_T_OBJECTIVES: Dict[str, Dict[str, float]] = {
    "Obj1_T_heavy": {
        "lambda_T": 1.00,
        "lambda_2": 0.10,
        "lambda_total": 0.02,
        "p_2": 0.20,
        "p_G": 0.06,
    },
    "Obj2_CNOT_heavy": {
        "lambda_T": 0.20,
        "lambda_2": 1.00,
        "lambda_total": 0.05,
        "p_2": 2.00,
        "p_G": 0.45,
    },
    "Obj3_T_CNOT": {
        "lambda_T": 1.00,
        "lambda_2": 1.00,
        "lambda_total": 0.05,
        "p_2": 3.00,
        "p_G": 0.80,
    },
    "Obj4_T_CNOT_Gate": {
        "lambda_T": 1.00,
        "lambda_2": 1.00,
        "lambda_total": 0.25,
        "p_2": 3.00,
        "p_G": 1.20,
    },
}

CLIFFORD_OBJECTIVE: Dict[str, float] = {
    "lambda_T": 0.00,
    "lambda_2": 1.00,
    "lambda_total": 0.25,
    "p_2": 2.00,
    "p_G": 0.50,
}


@dataclass(frozen=True)
class CircuitStats:
    """Resource counts under both native readout convention and PyZX basic-gate decomposition."""

    qubits: int
    # Native gate convention (CNOT, CZ, SWAP each count as 1 two-qubit gate)
    t_count: int
    two_qubit: int
    cnot_count: int
    cz_count: int
    swap_count: int
    single_qubit: int
    total_gates: int
    depth: int
    # Basic-gate recount (c.to_basic_gates(), where SWAP = 3 CNOTs)
    basic_t_count: int
    basic_two_qubit: int
    basic_total_gates: int
    basic_depth: int = 0


def _safe_gate_tcount(g) -> int:
    """Safely return gate T-count, tolerating float phases where PyZX Gate.tcount() fails."""
    if hasattr(g, "tcount"):
        try:
            return int(g.tcount())
        except (AttributeError, TypeError):
            pass
    if hasattr(g, "phase") and _is_non_clifford_phase(g.phase):
        return 1
    return 0


def _is_non_clifford_phase(phase) -> bool:
    """Return True if phase (in multiples of pi) is not an integer multiple of 1/2."""
    if isinstance(phase, Fraction):
        p = phase % 2
        return (p * 2).denominator != 1
    val = float(phase) % 2.0
    nearest_half = round(val * 2.0) / 2.0
    return abs(val - nearest_half) > 1e-9


def _compute_depth(circuit: zx.Circuit) -> int:
    """Compute parallel circuit depth across qubits."""
    n = circuit.qubits
    if n == 0 or not circuit.gates:
        return 0
    qubit_layer = [0] * n
    for g in circuit.gates:
        touched = []
        for attr in ("control", "target", "ctrl1", "ctrl2"):
            if hasattr(g, attr):
                q = getattr(g, attr)
                if isinstance(q, int) and 0 <= q < n:
                    touched.append(q)
        # Deduplicate preserving valid indices
        touched = list(dict.fromkeys(touched))
        if not touched:
            continue
        new_t = max(qubit_layer[q] for q in touched) + 1
        for q in touched:
            qubit_layer[q] = new_t
    return max(qubit_layer, default=0)


def analyze_circuit(circuit: zx.Circuit) -> CircuitStats:
    """Extract comprehensive gate statistics from a PyZX Circuit."""
    cnot_cnt = 0
    cz_cnt = 0
    swap_cnt = 0
    other_2q_or_more = 0
    single_q = 0
    native_t = 0

    for g in circuit.gates:
        gname = getattr(g, "name", type(g).__name__).upper()
        if gname in ("CNOT", "CX"):
            cnot_cnt += 1
        elif gname == "CZ":
            cz_cnt += 1
        elif gname == "SWAP":
            swap_cnt += 1
        elif hasattr(g, "control") and hasattr(g, "target"):
            other_2q_or_more += 1
            native_t += _safe_gate_tcount(g)
        elif hasattr(g, "ctrl1"):
            # 3-qubit gate like CCZ / TOF; expand via basic gates for T/2Q accounting
            bg = g.to_basic_gates() if hasattr(g, "to_basic_gates") else [g]
            for sub in bg:
                sname = getattr(sub, "name", type(sub).__name__).upper()
                if sname in ("CNOT", "CX"):
                    cnot_cnt += 1
                elif sname == "CZ":
                    cz_cnt += 1
                elif sname == "SWAP":
                    swap_cnt += 1
                else:
                    single_q += 1
                    native_t += _safe_gate_tcount(sub)
            continue
        else:
            single_q += 1
            native_t += _safe_gate_tcount(g)

    two_q = cnot_cnt + cz_cnt + swap_cnt + other_2q_or_more
    total_g = two_q + single_q

    basic_circ = circuit.to_basic_gates()
    try:
        basic_t = basic_circ.tcount()
    except (AttributeError, TypeError):
        basic_t = sum(_safe_gate_tcount(g) for g in basic_circ.gates)
    basic_2q = basic_circ.twoqubitcount()
    basic_total = len(basic_circ.gates)
    basic_dep = _compute_depth(basic_circ)

    return CircuitStats(
        qubits=circuit.qubits,
        t_count=native_t,
        two_qubit=two_q,
        cnot_count=cnot_cnt,
        cz_count=cz_cnt,
        swap_count=swap_cnt,
        single_qubit=single_q,
        total_gates=total_g,
        depth=_compute_depth(circuit),
        basic_t_count=basic_t,
        basic_two_qubit=basic_2q,
        basic_total_gates=basic_total,
        basic_depth=basic_dep,
    )


def compute_reductions(
    init_stats: CircuitStats, final_stats: CircuitStats, use_basic: bool = False
) -> Tuple[int, int, int, int]:
    """Return (delta_T, delta_2Q, delta_total, delta_depth) where positive = reduction."""
    if use_basic:
        dt = init_stats.basic_t_count - final_stats.basic_t_count
        d2 = init_stats.basic_two_qubit - final_stats.basic_two_qubit
        dg = init_stats.basic_total_gates - final_stats.basic_total_gates
        d_depth = (
            init_stats.basic_depth - final_stats.basic_depth
            if (init_stats.basic_depth > 0 or final_stats.basic_depth > 0)
            else init_stats.depth - final_stats.depth
        )
    else:
        dt = init_stats.t_count - final_stats.t_count
        d2 = init_stats.two_qubit - final_stats.two_qubit
        dg = init_stats.total_gates - final_stats.total_gates
        d_depth = init_stats.depth - final_stats.depth
    return dt, d2, dg, d_depth


def normalized_objective_score(
    init_stats: CircuitStats,
    final_stats: CircuitStats,
    weights: Dict[str, float],
    use_basic: bool = False,
) -> float:
    """Compute normalized weighted resource-reduction score S."""
    dt, d2, dg, _ = compute_reductions(init_stats, final_stats, use_basic=use_basic)
    n_t0 = init_stats.basic_t_count if use_basic else init_stats.t_count
    n_20 = init_stats.basic_two_qubit if use_basic else init_stats.two_qubit
    n_g0 = init_stats.basic_total_gates if use_basic else init_stats.total_gates

    score = 0.0
    if weights.get("lambda_T", 0.0) != 0.0 and n_t0 > 0:
        score += weights["lambda_T"] * (dt / max(1, n_t0))
    if weights.get("lambda_2", 0.0) != 0.0:
        score += weights["lambda_2"] * (d2 / max(1, n_20))
    if weights.get("lambda_total", 0.0) != 0.0:
        score += weights["lambda_total"] * (dg / max(1, n_g0))
    return score


def penalized_raw_score(
    init_stats: CircuitStats,
    final_stats: CircuitStats,
    weights: Dict[str, float],
    use_basic: bool = False,
) -> float:
    """Compute raw-count penalized multi-objective score Q."""
    dt, d2, dg, _ = compute_reductions(init_stats, final_stats, use_basic=use_basic)
    lt = weights.get("lambda_T", 0.0)
    l2 = weights.get("lambda_2", 0.0)
    lg = weights.get("lambda_total", 0.0)
    p2 = weights.get("p_2", 0.0)
    pg = weights.get("p_G", 0.0)
    return (
        lt * dt
        + l2 * d2
        + lg * dg
        - p2 * max(0, -d2)
        - pg * max(0, -dg)
    )


def _phase_to_radians(phase: object) -> float:
    """Convert a Fraction/int/float phase (in multiples of pi) to radians mod 2*pi without overflow."""
    if isinstance(phase, (Fraction, int)):
        return math.pi * float(phase % 2)
    return math.pi * math.fmod(float(phase), 2.0)


def circuit_to_unitary_fast(circuit: zx.Circuit) -> np.ndarray:
    """Fast O(G * 4^n) gate-by-gate NumPy unitary computation (up to ~10 qubits in milliseconds)."""
    n = circuit.qubits
    if n == 0:
        return np.ones((1, 1), dtype=np.complex128)
    # State tensor U of shape (2,)*n + (2**n,), evolving output legs on left
    dim = 1 << n
    state = np.eye(dim, dtype=np.complex128).reshape(([2] * n) + [dim])
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    h_mat = np.array([[inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2]], dtype=np.complex128)

    for g in circuit.to_basic_gates().gates:
        gname = getattr(g, "name", type(g).__name__).upper()
        if gname == "HAD":
            q = g.target
            state = np.tensordot(h_mat, state, axes=([1], [q]))
            state = np.moveaxis(state, 0, q)
        elif gname in ("ZPHASE", "T", "S", "Z"):
            q = g.target
            ang = _phase_to_radians(getattr(g, "phase", 1.0))
            z_mat = np.array([[1.0, 0.0], [0.0, np.exp(1j * ang)]], dtype=np.complex128)
            state = np.tensordot(z_mat, state, axes=([1], [q]))
            state = np.moveaxis(state, 0, q)
        elif gname in ("XPHASE", "NOT", "X"):
            q = g.target
            ang = _phase_to_radians(getattr(g, "phase", 1.0))
            eip = np.exp(1j * ang)
            x_mat = 0.5 * np.array([[1.0 + eip, 1.0 - eip], [1.0 - eip, 1.0 + eip]], dtype=np.complex128)
            state = np.tensordot(x_mat, state, axes=([1], [q]))
            state = np.moveaxis(state, 0, q)
        elif gname in ("CNOT", "CX"):
            c, t = g.control, g.target
            if c == t:
                return circuit.to_matrix()
            # Swap state[:, ..., c=1, ..., t=0/1]
            idx0 = [slice(None)] * (n + 1)
            idx1 = [slice(None)] * (n + 1)
            idx0[c] = 1
            idx1[c] = 1
            idx0[t] = 0
            idx1[t] = 1
            tmp = state[tuple(idx0)].copy()
            state[tuple(idx0)] = state[tuple(idx1)]
            state[tuple(idx1)] = tmp
        elif gname == "CZ":
            c, t = g.control, g.target
            if c == t:
                return circuit.to_matrix()
            idx = [slice(None)] * (n + 1)
            idx[c] = 1
            idx[t] = 1
            state[tuple(idx)] *= -1.0
        else:
            # Fallback to PyZX tensor contraction for any non-basic gate
            return circuit.to_matrix()

    return state.reshape((dim, dim))


def fast_unitary_equivalent(c1: zx.Circuit, c2: zx.Circuit, atol: float = 1e-6) -> bool:
    """Check if two quantum circuits implement the same unitary up to global phase.

    Uses the directly phase-aligned normalized Frobenius distance
    ``min_phi ||U2 - exp(i*phi)*U1||_F / sqrt(2^n) <= atol``, which scales linearly
    with small rotation discrepancies (~|theta|/2) and avoids catastrophic
    cancellation of ``sqrt(1 - overlap^2)`` down to float64 machine precision.
    """
    if c1.qubits != c2.qubits:
        return False
    u1 = circuit_to_unitary_fast(c1)
    u2 = circuit_to_unitary_fast(c2)
    dim = 1 << c1.qubits
    overlap = complex(np.vdot(u1, u2))
    ov_abs = abs(overlap)
    phase_factor = (overlap / ov_abs) if ov_abs > 0.0 else (1.0 + 0.0j)
    frob_dist = float(np.linalg.norm(u2 - phase_factor * u1)) / math.sqrt(float(dim))
    return bool(math.isfinite(frob_dist) and frob_dist <= atol)

