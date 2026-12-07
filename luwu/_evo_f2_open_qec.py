"""F2 Open-System Discard-Euler, Projective Stabilizer & 3-Tier Parity-Safe CNOT Scheduler.

Implements three 100% general, algebraically exact compiler passes for LinearMapCircuit:

1. ``pass_discard_tail_and_color_euler``:
   Backward Z/X-drop dataflow across DISCARD, MZ, MX, and strict phase-safe POST_Z(0)/POST_X(0),
   deleting redundant trailing Z/X rotations, computing exact 2x2 minimal 1Q decompositions modulo
   trailing Z/X into CPTP safe tails, and trying Hadamard color-change ``CX(s,w) <-> CZ(s,w)``
   (flipping ``PX <-> PZ``) whenever ``(t_count, total_1q_gates)`` strictly decreases (verified < 1e-11).

2. ``pass_projective_stabilizer_meas_elim``:
   Exact Aaronson-Gottesman symplectic F_2-RREF stabilizer tracking across Clifford conjugation,
   commuting-subgroup projection across non-Clifford/discard/postselect/non-atomic ops, projective
   Pauli-measurement idempotence (Pi_P^2 = Pi_P), and weight-0 eigenstate contraction, with strict
   causality and zero-feedforward preservation guards.

3. ``pass_commuting_cnot_depth_schedule``:
   - Exact 2-tier Konig augmenting-path bipartite edge coloring (chi' = Delta) for pure 2-tier CX blocks.
   - Exact 3-tier (A_X -> D -> A_Z) parity-invariant edge coloring (Stage A fast greedy matching +
     Stage B bounded iterative MRV/DSATUR forward-checking CSP with X-low/Z-high bias + isomorphic
     round memoization), gated by mandatory exact O(|B|) GF(2) linear-map equality verification.
   - Contiguous single-hub commuting CX star scheduling via ASAP-timestamp + max-remaining-degree
     reordering without moving PZ/MZ (preserving peak_qubits_sequential).

Invariant: Every pass strictly preserves ``feedforward_ops == 0`` whenever the input has
``feedforward_ops == 0``, and preserves ``validate_linear_map_circuit``.
"""

from __future__ import annotations

import cmath
from fractions import Fraction
import math
import random
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    snap_angle_to_fraction,
    validate_linear_map_circuit,
)

__all__ = [
    "pass_discard_tail_and_color_euler",
    "pass_projective_stabilizer_meas_elim",
    "pass_commuting_cnot_depth_schedule",
]

# ---------------------------------------------------------------------------
# Shared Constants & Lightweight Helpers
# ---------------------------------------------------------------------------

_ZERO_BIT = AffineBit(0, frozenset())
_ONE_BIT = AffineBit(1, frozenset())
_ZERO_PHASE = AffinePhase(Fraction(0))
_HALF = Fraction(1, 2)
_THREE_HALVES = Fraction(3, 2)
_ONE = Fraction(1, 1)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)

Mat2 = Tuple[complex, complex, complex, complex]
_MAT2_I: Mat2 = (1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j)
_MAT2_H: Mat2 = (_INV_SQRT2 + 0.0j, _INV_SQRT2 + 0.0j, _INV_SQRT2 + 0.0j, -_INV_SQRT2 + 0.0j)

if hasattr(int, "bit_count"):
    def _popcount(x: int) -> int:
        return x.bit_count()
else:
    def _popcount(x: int) -> int:
        return bin(x).count("1")


def _record(trace: Optional[List[Dict[str, Any]]], rule: str, **detail: Any) -> None:
    if trace is not None:
        entry: Dict[str, Any] = {"rule": rule}
        if detail:
            entry["detail"] = detail
        trace.append(entry)


def _rebuild(
    circ: LinearMapCircuit,
    ops: Sequence[LMOp],
    *,
    scalar: Optional[LinearMapScalar] = None,
    classical_map: Optional[Dict[str, AffineBit]] = None,
) -> LinearMapCircuit:
    return LinearMapCircuit(
        inputs=circ.inputs,
        ops=tuple(ops),
        outputs=circ.outputs,
        classical_outputs=circ.classical_outputs,
        classical_map=dict(circ.classical_map) if classical_map is None else dict(classical_map),
        scalar=circ.scalar if scalar is None else scalar,
        regime=circ.regime,
        metadata=dict(circ.metadata),
    )


def _exp_ipi(p: Fraction) -> complex:
    q = p % 2
    if q == 0:
        return 1.0 + 0.0j
    if q == _HALF:
        return 0.0 + 1.0j
    if q == _ONE:
        return -1.0 + 0.0j
    if q == _THREE_HALVES:
        return 0.0 - 1.0j
    ang = math.pi * float(q)
    return complex(math.cos(ang), math.sin(ang))


def _mat2_mul(a: Mat2, b: Mat2) -> Mat2:
    a00, a01, a10, a11 = a
    b00, b01, b10, b11 = b
    return (
        a00 * b00 + a01 * b10,
        a00 * b01 + a01 * b11,
        a10 * b00 + a11 * b10,
        a10 * b01 + a11 * b11,
    )


def _mat2_dag(a: Mat2) -> Mat2:
    return (a[0].conjugate(), a[2].conjugate(), a[1].conjugate(), a[3].conjugate())


def _mat2_z(p: Fraction) -> Mat2:
    return (1.0 + 0.0j, 0.0j, 0.0j, _exp_ipi(p))


def _mat2_x(p: Fraction) -> Mat2:
    c = _exp_ipi(p)
    d = 0.5 * (1.0 + c)
    o = 0.5 * (1.0 - c)
    return (d, o, o, d)


def _gate_mat2(kind: str, phase: Fraction) -> Mat2:
    if kind == "H":
        return _MAT2_H
    if kind == "Z":
        return _mat2_z(phase)
    if kind == "X":
        return _mat2_x(phase)
    raise ValueError(f"Unexpected 1Q gate kind {kind!r}")


def _seq_mat2(gates: Sequence[Tuple[str, Fraction]]) -> Mat2:
    """Compute exact 2x2 matrix of circuit-order 1Q sequence g_0; g_1; ...; g_{k-1}."""
    m = _MAT2_I
    for kind, ph in gates:
        m = _mat2_mul(_gate_mat2(kind, ph), m)
    return m


def _is_diag_unitary(w: Mat2, tol: float = 1e-11) -> bool:
    return (
        abs(w[1]) < tol
        and abs(w[2]) < tol
        and abs(abs(w[0]) - 1.0) < tol
        and abs(abs(w[3]) - 1.0) < tol
    )


def _verify_mod_z(u: Mat2, v: Mat2, tol: float = 1e-11) -> bool:
    """Check whether u == e^{i*gamma} Z(phi) v for some real gamma, phi."""
    return _is_diag_unitary(_mat2_mul(u, _mat2_dag(v)), tol)


def _verify_mod_x(u: Mat2, v: Mat2, tol: float = 1e-11) -> bool:
    """Check whether u == e^{i*gamma} X(phi) v for some real gamma, phi."""
    w = _mat2_mul(_MAT2_H, _mat2_mul(_mat2_mul(u, _mat2_dag(v)), _MAT2_H))
    return _is_diag_unitary(w, tol)


def _is_non_clifford_frac(p: Fraction) -> bool:
    return ((p % 2) * 2).denominator != 1


def _seq_1q_cost(gates: Sequence[Tuple[str, Fraction]]) -> Tuple[int, int]:
    t_cnt = sum(1 for k, ph in gates if k in ("Z", "X") and _is_non_clifford_frac(ph))
    return (t_cnt, len(gates))


def _decompose_mod_z_direct(u: Mat2, tol: float = 1e-11) -> Optional[List[Tuple[str, Fraction]]]:
    """Find minimal 0/1/2-gate 1Q sequence V (circuit order) with U = e^{ig} Z(phi) V."""
    cands: List[List[Tuple[str, Fraction]]] = []

    # 0-gate candidate (diagonal U)
    if _verify_mod_z(u, _MAT2_I, tol):
        return []

    u00, u01 = u[0], u[1]
    a00, a01 = abs(u00), abs(u01)

    # Anti-diagonal U -> single Pauli X
    if a00 < 1e-11:
        cands.append([("X", _ONE)])

    # Pure Hadamard
    cands.append([("H", Fraction(0))])

    # General ZXZ modulo left Z -> [Z(a), X(b)] or [X(b)], plus [Z(a_h), H] when |u00|==|u01|
    if a00 > 1e-12 and a01 > 1e-12:
        r = a01 / a00
        theta = (2.0 * math.atan(r)) / math.pi  # in (0, 1)
        delta = cmath.phase(u01 / u00) / math.pi  # in (-1, 1]

        # Branch 1: b1 = +theta, a1 = delta + 1/2
        b1 = snap_angle_to_fraction(theta * math.pi, max_denom=10**7) % 2
        a1 = snap_angle_to_fraction((delta + 0.5) * math.pi, max_denom=10**7) % 2
        if b1 != 0:
            cands.append([("X", b1)] if a1 == 0 else [("Z", a1), ("X", b1)])

        # Branch 2: b2 = -theta (mod 2), a2 = delta - 1/2
        b2 = snap_angle_to_fraction((2.0 - theta) * math.pi, max_denom=10**7) % 2
        a2 = snap_angle_to_fraction((delta - 0.5) * math.pi, max_denom=10**7) % 2
        if b2 != 0:
            cands.append([("X", b2)] if a2 == 0 else [("Z", a2), ("X", b2)])

        # Hadamard family when |u00| == |u01| == 1/sqrt(2)
        if abs(a00 - a01) < 1e-9:
            ah = snap_angle_to_fraction(delta * math.pi, max_denom=10**7) % 2
            cands.append([("H", Fraction(0))] if ah == 0 else [("Z", ah), ("H", Fraction(0))])

    best: Optional[List[Tuple[str, Fraction]]] = None
    best_cost: Tuple[int, int] = (1 << 30, 1 << 30)
    for cand in cands:
        v = _seq_mat2(cand)
        if _verify_mod_z(u, v, tol):
            cost = _seq_1q_cost(cand)
            if cost < best_cost:
                best_cost = cost
                best = cand
    return best


def _decompose_mod_z(u: Mat2, tol: float = 1e-11) -> Optional[List[Tuple[str, Fraction]]]:
    """Find minimal-T, minimal-gate 1Q decomposition modulo trailing Z (verified < tol)."""
    best = _decompose_mod_z_direct(u, tol)
    best_cost = _seq_1q_cost(best) if best is not None else (1 << 30, 1 << 30)

    # If direct decomposition needs >= 2 non-Clifford gates, check 1-Clifford right-prefix
    # U = V_rem @ C1 (circuit order: C1; V_rem) in case only 1 non-Clifford gate is required.
    if best_cost[0] >= 2:
        for c1_gate in (("H", Fraction(0)), ("X", _HALF), ("X", _THREE_HALVES)):
            c1_mat = _gate_mat2(c1_gate[0], c1_gate[1])
            v_rem = _mat2_mul(u, _mat2_dag(c1_mat))
            rem = _decompose_mod_z_direct(v_rem, tol)
            if rem is None:
                continue
            cand = [c1_gate] + rem
            cost = _seq_1q_cost(cand)
            if cost < best_cost and _verify_mod_z(u, _seq_mat2(cand), tol):
                best_cost = cost
                best = cand
    return best


def _decompose_mod_x(u: Mat2, tol: float = 1e-11) -> Optional[List[Tuple[str, Fraction]]]:
    """Find minimal-T, minimal-gate 1Q decomposition modulo trailing X (verified < tol)."""
    u_tilde = _mat2_mul(_MAT2_H, _mat2_mul(u, _MAT2_H))
    z_gates = _decompose_mod_z(u_tilde, tol)
    if z_gates is None:
        return None
    x_gates: List[Tuple[str, Fraction]] = [
        ("X" if k == "Z" else ("Z" if k == "X" else "H"), ph)
        for k, ph in z_gates
    ]
    if not _verify_mod_x(u, _seq_mat2(x_gates), tol):
        return None
    return x_gates


# ===========================================================================
# PASS 1: Discard-Tail Backward Z/X-Drop & Hadamard Color-Change Euler
# ===========================================================================

def _compute_backward_drop_flags(
    ops: Sequence[LMOp],
) -> Tuple[List[bool], List[bool], List[bool], List[bool]]:
    """Compute per-op-index (after_z_cptp, after_x_cptp, after_z_post0, after_x_post0) on op.wire."""
    n = len(ops)
    after_z_cptp = [False] * n
    after_x_cptp = [False] * n
    after_z_post0 = [False] * n
    after_x_post0 = [False] * n

    z_cptp: Dict[str, bool] = {}
    x_cptp: Dict[str, bool] = {}
    z_post0: Dict[str, bool] = {}
    x_post0: Dict[str, bool] = {}

    for i in range(n - 1, -1, -1):
        op = ops[i]
        k = op.kind
        w = op.wire

        zc = z_cptp.get(w, False)
        xc = x_cptp.get(w, False)
        zp = z_post0.get(w, False)
        xp = x_post0.get(w, False)

        after_z_cptp[i] = zc
        after_x_cptp[i] = xc
        after_z_post0[i] = zp
        after_x_post0[i] = xp

        if k == "DISCARD":
            z_cptp[w] = True
            x_cptp[w] = True
            z_post0[w] = False
            x_post0[w] = False
        elif k == "MZ":
            z_cptp[w] = True
            x_cptp[w] = False
            z_post0[w] = False
            x_post0[w] = False
        elif k == "MX":
            z_cptp[w] = False
            x_cptp[w] = True
            z_post0[w] = False
            x_post0[w] = False
        elif k == "POST_Z":
            z_cptp[w] = False
            x_cptp[w] = False
            z_post0[w] = op.phase.is_zero()
            x_post0[w] = False
        elif k == "POST_X":
            z_cptp[w] = False
            x_cptp[w] = False
            z_post0[w] = False
            x_post0[w] = op.phase.is_zero()
        elif k in ("RESET_Z", "RESET_X"):
            z_cptp[w] = True
            x_cptp[w] = True
            z_post0[w] = False
            x_post0[w] = False
            w2 = op.other
            z_cptp[w2] = False
            x_cptp[w2] = False
            z_post0[w2] = False
            x_post0[w2] = False
        elif k in ("PZ", "PX"):
            z_cptp[w] = False
            x_cptp[w] = False
            z_post0[w] = False
            x_post0[w] = False
        elif k == "Z":
            if not (zc and xc):
                x_cptp[w] = False
            x_post0[w] = False
        elif k == "X":
            if not (zc and xc):
                z_cptp[w] = False
            z_post0[w] = False
        elif k == "H":
            if op.cond is None:
                z_cptp[w], x_cptp[w] = xc, zc
                z_post0[w], x_post0[w] = xp, zp
            else:
                if not (zc and xc):
                    z_cptp[w] = False
                    x_cptp[w] = False
                z_post0[w] = False
                x_post0[w] = False
        elif k == "CX":
            c, t = op.wire, op.other
            # Z commutes on control c; X commutes on target t
            x_cptp[c] = False
            x_post0[c] = False
            z_cptp[t] = False
            z_post0[t] = False
        elif k == "CZ":
            a, b = op.wire, op.other
            # Z commutes on both a and b
            x_cptp[a] = False
            x_post0[a] = False
            x_cptp[b] = False
            x_post0[b] = False
        else:
            z_cptp[w] = False
            x_cptp[w] = False
            z_post0[w] = False
            x_post0[w] = False

    return after_z_cptp, after_x_cptp, after_z_post0, after_x_post0


def _discard_tail_prune_sweep(
    ops_in: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], bool]:
    """Single backward sweep deleting redundant Z/X/H into DISCARD, MZ, MX, and strict POST_Z/X(0)."""
    n = len(ops_in)
    if n == 0:
        return [], False

    keep = [True] * n
    z_cptp: Dict[str, bool] = {}
    x_cptp: Dict[str, bool] = {}
    z_post0: Dict[str, bool] = {}
    x_post0: Dict[str, bool] = {}
    changed = False

    for i in range(n - 1, -1, -1):
        op = ops_in[i]
        k = op.kind
        w = op.wire

        zc = z_cptp.get(w, False)
        xc = x_cptp.get(w, False)
        zp = z_post0.get(w, False)
        xp = x_post0.get(w, False)

        if k == "DISCARD":
            z_cptp[w] = True
            x_cptp[w] = True
            z_post0[w] = False
            x_post0[w] = False
            continue
        if k == "MZ":
            z_cptp[w] = True
            x_cptp[w] = False
            z_post0[w] = False
            x_post0[w] = False
            continue
        if k == "MX":
            z_cptp[w] = False
            x_cptp[w] = True
            z_post0[w] = False
            x_post0[w] = False
            continue
        if k == "POST_Z":
            z_cptp[w] = False
            x_cptp[w] = False
            z_post0[w] = op.phase.is_zero()
            x_post0[w] = False
            continue
        if k == "POST_X":
            z_cptp[w] = False
            x_cptp[w] = False
            z_post0[w] = False
            x_post0[w] = op.phase.is_zero()
            continue
        if k in ("RESET_Z", "RESET_X"):
            z_cptp[w] = True
            x_cptp[w] = True
            z_post0[w] = False
            x_post0[w] = False
            w2 = op.other
            z_cptp[w2] = False
            x_cptp[w2] = False
            z_post0[w2] = False
            x_post0[w2] = False
            continue
        if k in ("PZ", "PX"):
            z_cptp[w] = False
            x_cptp[w] = False
            z_post0[w] = False
            x_post0[w] = False
            continue

        if k in ("Z", "X", "H"):
            # Any 1Q unitary (even conditional) directly before DISCARD cancels identically
            if zc and xc:
                keep[i] = False
                changed = True
                _record(trace, "discard_drop_1q", kind=k, wire=w)
                continue
            if k == "Z":
                if zc or zp:
                    keep[i] = False
                    changed = True
                    _record(trace, "tail_drop_z", wire=w, post0=(not zc and zp))
                    continue
                x_cptp[w] = False
                x_post0[w] = False
                continue
            if k == "X":
                if xc or xp:
                    keep[i] = False
                    changed = True
                    _record(trace, "tail_drop_x", wire=w, post0=(not xc and xp))
                    continue
                z_cptp[w] = False
                z_post0[w] = False
                continue
            # k == "H"
            if op.cond is None:
                z_cptp[w], x_cptp[w] = xc, zc
                z_post0[w], x_post0[w] = xp, zp
            else:
                z_cptp[w] = False
                x_cptp[w] = False
                z_post0[w] = False
                x_post0[w] = False
            continue

        if k == "CX":
            c, t = op.wire, op.other
            x_cptp[c] = False
            x_post0[c] = False
            z_cptp[t] = False
            z_post0[t] = False
            continue

        if k == "CZ":
            a, b = op.wire, op.other
            x_cptp[a] = False
            x_post0[a] = False
            x_cptp[b] = False
            x_post0[b] = False
            continue

        z_cptp[w] = False
        x_cptp[w] = False
        z_post0[w] = False
        x_post0[w] = False

    if not changed:
        return list(ops_in), False
    return [op for op, kflag in zip(ops_in, keep) if kflag], True


def _color_euler_tail_sweep(
    ops_in: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], bool]:
    """Optimize 1Q runs into CPTP Z/X-safe tails via modulo-Z/X Euler & Hadamard color-change."""
    n = len(ops_in)
    if n == 0:
        return [], False

    after_z_cptp, after_x_cptp, _, _ = _compute_backward_drop_flags(ops_in)

    # Build per-wire op index lists
    wire_ops: Dict[str, List[int]] = {}
    for i, op in enumerate(ops_in):
        wire_ops.setdefault(op.wire, []).append(i)
        if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other:
            wire_ops.setdefault(op.other, []).append(i)

    ops_mut: List[Optional[LMOp]] = list(ops_in)
    repl: Dict[int, List[LMOp]] = {}
    changed = False

    for w, idxs in wire_ops.items():
        m = len(idxs)
        pos = 0
        while pos < m:
            idx0 = idxs[pos]
            op0 = ops_mut[idx0]
            if (
                op0 is None
                or op0.kind not in ("Z", "X", "H")
                or op0.cond is not None
                or not op0.phase.is_const()
            ):
                pos += 1
                continue

            # Maximal contiguous unconditional constant-phase 1Q run on wire w
            run_start = pos
            while pos < m:
                op_c = ops_mut[idxs[pos]]
                if (
                    op_c is None
                    or op_c.kind not in ("Z", "X", "H")
                    or op_c.cond is not None
                    or not op_c.phase.is_const()
                ):
                    break
                pos += 1
            run_end = pos  # exclusive
            run_idxs = idxs[run_start:run_end]
            last_idx = run_idxs[-1]

            z_safe = after_z_cptp[last_idx]
            x_safe = after_x_cptp[last_idx]
            if not z_safe and not x_safe:
                continue

            run_gates: List[Tuple[str, Fraction]] = [
                (ops_in[j].kind, ops_in[j].phase.offset if ops_in[j].kind in ("Z", "X") else Fraction(0))
                for j in run_idxs
            ]
            orig_cost = _seq_1q_cost(run_gates)
            u_mat = _seq_mat2(run_gates)

            best_gates: Optional[List[Tuple[str, Fraction]]] = None
            best_cost = orig_cost
            best_color_change = False

            # Candidate A: Direct modulo-tail decomposition
            if z_safe and x_safe:
                cand_direct: Optional[List[Tuple[str, Fraction]]] = []
            elif z_safe:
                cand_direct = _decompose_mod_z(u_mat, tol=1e-11)
            else:
                cand_direct = _decompose_mod_x(u_mat, tol=1e-11)

            if cand_direct is not None:
                c_cost = _seq_1q_cost(cand_direct)
                if c_cost < best_cost:
                    best_cost = c_cost
                    best_gates = cand_direct
                    best_color_change = False

            # Candidate B: Hadamard color-change when preceded on w by prep(w, a); CX(s, w) or CZ(s, w)
            prep_idx = -1
            ent_idx = -1
            if run_start == 2:
                cand_prep_idx = idxs[0]
                cand_ent_idx = idxs[1]
                p_op = ops_mut[cand_prep_idx]
                e_op = ops_mut[cand_ent_idx]
                if (
                    p_op is not None
                    and e_op is not None
                    and p_op.kind in ("PZ", "PX")
                    and p_op.wire == w
                    and e_op.cond is None
                    and (
                        (e_op.kind == "CX" and e_op.other == w)
                        or (e_op.kind == "CZ" and (e_op.wire == w or e_op.other == w))
                    )
                ):
                    prep_idx = cand_prep_idx
                    ent_idx = cand_ent_idx
                    # Circuit: prep; ent; U  ==  flip(prep); flip(ent); H; U  =>  U_cc = U @ H
                    u_cc = _mat2_mul(u_mat, _MAT2_H)
                    if z_safe and x_safe:
                        cand_cc: Optional[List[Tuple[str, Fraction]]] = []
                    elif z_safe:
                        cand_cc = _decompose_mod_z(u_cc, tol=1e-11)
                    else:
                        cand_cc = _decompose_mod_x(u_cc, tol=1e-11)

                    if cand_cc is not None:
                        cc_cost = _seq_1q_cost(cand_cc)
                        if cc_cost < best_cost:
                            # Double-check exact 2x2 verification
                            v_cc = _seq_mat2(cand_cc)
                            ok_cc = (
                                (z_safe and x_safe)
                                or (z_safe and _verify_mod_z(u_cc, v_cc, tol=1e-11))
                                or (x_safe and _verify_mod_x(u_cc, v_cc, tol=1e-11))
                            )
                            if ok_cc:
                                best_cost = cc_cost
                                best_gates = cand_cc
                                best_color_change = True

            if best_gates is not None:
                if best_color_change:
                    p_op = ops_mut[prep_idx]
                    e_op = ops_mut[ent_idx]
                    assert p_op is not None and e_op is not None
                    new_pk = "PZ" if p_op.kind == "PX" else "PX"
                    ops_mut[prep_idx] = LMOp(kind=new_pk, wire=w, phase=p_op.phase)
                    if e_op.kind == "CX":
                        ops_mut[ent_idx] = LMOp(kind="CZ", wire=e_op.wire, other=w)
                    else:
                        s_wire = e_op.wire if e_op.other == w else e_op.other
                        ops_mut[ent_idx] = LMOp(kind="CX", wire=s_wire, other=w)
                    _record(
                        trace,
                        "discard_color_euler",
                        wire=w,
                        old_cost=orig_cost,
                        new_cost=best_cost,
                    )
                else:
                    _record(
                        trace,
                        "discard_tail_euler",
                        wire=w,
                        old_cost=orig_cost,
                        new_cost=best_cost,
                    )

                for j in run_idxs:
                    ops_mut[j] = None
                new_1q_ops = [
                    LMOp(
                        kind=gk,
                        wire=w,
                        phase=_ZERO_PHASE if gk == "H" else AffinePhase(gph),
                    )
                    for gk, gph in best_gates
                ]
                if new_1q_ops:
                    repl[last_idx] = new_1q_ops
                changed = True

    if not changed:
        return list(ops_in), False

    out_ops: List[LMOp] = []
    for i in range(n):
        if i in repl:
            out_ops.extend(repl[i])
        elif ops_mut[i] is not None:
            out_ops.append(ops_mut[i])
    return out_ops, True


def pass_discard_tail_and_color_euler(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass P3: Backward Z/X-drop across DISCARD/MZ/MX/POST_0 + modulo-tail 1Q Euler & color-change."""
    if not circ.ops:
        return circ, False

    orig_ff = compute_stats(circ)["feedforward_ops"]
    ops = list(circ.ops)
    any_changed = False

    for _ in range(4):
        round_changed = False
        ops, ch1 = _discard_tail_prune_sweep(ops, trace)
        if ch1:
            round_changed = True
        ops, ch2 = _color_euler_tail_sweep(ops, trace)
        if ch2:
            round_changed = True
        if round_changed:
            any_changed = True
        else:
            break

    if not any_changed:
        return circ, False

    cand = _rebuild(circ, ops)
    if orig_ff == 0 and compute_stats(cand)["feedforward_ops"] != 0:
        return circ, False
    validate_linear_map_circuit(cand)
    return cand, True


# ===========================================================================
# PASS 2: Exact Projective Stabilizer Measurement Elimination (Aaronson-Gottesman)
# ===========================================================================

def _pauli_comm_mul_sign(x1: int, z1: int, x2: int, z2: int) -> int:
    """Return s in {0, 1} such that P(x1, z1) * P(x2, z2) == (-1)^s P(x1^x2, z1^z2)
    for two COMMUTING canonical Hermitian Paulis P(x, z) = i^{|x&z|} X^x Z^z."""
    delta = (
        _popcount(x1 & z1)
        + _popcount(x2 & z2)
        + 2 * _popcount(z1 & x2)
        - _popcount((x1 ^ x2) & (z1 ^ z2))
    )
    return (delta & 3) >> 1


def _identify_clean_meas_ancillas(
    circ: LinearMapCircuit,
) -> Dict[str, Dict[str, Any]]:
    """Identify clean internal measurement ancilla wires (Z-type or X-type, direct or H-wrapped).

    A clean ancilla ``w`` is an internal wire (not in ``inputs`` or ``outputs``) matching:
      - Direct Z-type:    ``PZ(w, p0); [CX(d, w) | X(w, pauli)]*; MZ(w, m)``
      - H-wrapped Z-type: ``PX(w, p0); H(w); [CX(d, w) | X(w, pauli)]*; H(w); MX(w, m)``
      - Direct X-type:    ``PX(w, p0); [CX(w, d) | Z(w, pauli)]*; MX(w, m)``
      - H-wrapped X-type: ``PZ(w, p0); H(w); [CX(w, d) | Z(w, pauli)]*; H(w); MZ(w, m)``
    with ``p0.is_pauli_only()`` and ``cond is None`` on all ops on ``w``.
    Excludes any wire that is both a candidate ancilla and in another candidate's support.
    """
    ops = circ.ops
    io_wires: Set[str] = set(circ.inputs) | set(circ.outputs)

    wire_ops: Dict[str, List[int]] = {}
    for i, op in enumerate(ops):
        wire_ops.setdefault(op.wire, []).append(i)
        if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other:
            wire_ops.setdefault(op.other, []).append(i)

    candidates: Dict[str, Dict[str, Any]] = {}
    for w, idxs in wire_ops.items():
        if w in io_wires or len(idxs) < 2:
            continue
        first_op = ops[idxs[0]]
        last_op = ops[idxs[-1]]
        if first_op.kind not in ("PZ", "PX") or not first_op.phase.is_pauli_only():
            continue
        if last_op.kind not in ("MZ", "MX"):
            continue
        if first_op.wire != w or last_op.wire != w:
            continue

        # Detect direct vs H-wrapped body
        mid_start = 1
        mid_end = len(idxs) - 1
        check_type = ""

        if first_op.kind == "PZ" and last_op.kind == "MZ":
            if (
                len(idxs) >= 4
                and ops[idxs[1]].kind == "H"
                and ops[idxs[1]].cond is None
                and ops[idxs[-2]].kind == "H"
                and ops[idxs[-2]].cond is None
            ):
                check_type = "X"
                mid_start = 2
                mid_end = len(idxs) - 2
            else:
                check_type = "Z"
        elif first_op.kind == "PX" and last_op.kind == "MX":
            if (
                len(idxs) >= 4
                and ops[idxs[1]].kind == "H"
                and ops[idxs[1]].cond is None
                and ops[idxs[-2]].kind == "H"
                and ops[idxs[-2]].cond is None
            ):
                check_type = "Z"
                mid_start = 2
                mid_end = len(idxs) - 2
            else:
                check_type = "X"
        else:
            continue

        ok = True
        supp: Set[str] = set()
        for k_pos in range(mid_start, mid_end):
            op = ops[idxs[k_pos]]
            if op.cond is not None:
                ok = False
                break
            if check_type == "Z":
                if op.kind == "CX" and op.other == w and op.wire != w:
                    supp.add(op.wire)
                elif op.kind == "X" and op.wire == w and op.phase.is_pauli_only():
                    pass
                else:
                    ok = False
                    break
            else:  # X-type
                if op.kind == "CX" and op.wire == w and op.other != w:
                    supp.add(op.other)
                elif op.kind == "Z" and op.wire == w and op.phase.is_pauli_only():
                    pass
                else:
                    ok = False
                    break

        if ok:
            candidates[w] = {
                "type": check_type,
                "op_indices": idxs,
                "meas_idx": idxs[-1],
                "meas_bit": last_op.other,
                "supp": supp,
            }

    if not candidates:
        return {}

    # Exclude any wire that is both a candidate ancilla and in another candidate's support
    cand_set = set(candidates.keys())
    excluded: Set[str] = set()
    for w, info in candidates.items():
        overlap = info["supp"] & cand_set
        if overlap:
            excluded.add(w)
            excluded.update(overlap)

    if excluded:
        for w in excluded:
            candidates.pop(w, None)

    return candidates


def _subst_op(op: LMOp, bit_subst: Dict[str, AffineBit]) -> LMOp:
    """Substitute eliminated raw measurement bits into an LMOp's phase and cond."""
    if not bit_subst:
        return op
    ph = op.phase.substitute(bit_subst) if (op.phase.bits or op.phase.sign_bits) else op.phase
    cond = op.cond.substitute(bit_subst) if (op.cond is not None and op.cond.bits) else op.cond
    if ph == op.phase and cond == op.cond:
        return op
    return LMOp(kind=op.kind, wire=op.wire, other=op.other, phase=ph, cond=cond)


def pass_projective_stabilizer_meas_elim(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass P1: Exact Aaronson-Gottesman symplectic F_2-RREF stabilizer measurement elimination."""
    ops = circ.ops
    n_ops = len(ops)
    if n_ops == 0:
        return circ, False

    clean_ancillas = _identify_clean_meas_ancillas(circ)
    if not clean_ancillas:
        return circ, False

    orig_ff = compute_stats(circ)["feedforward_ops"]

    # Map measurement op index -> clean ancilla wire name, and compute scan cutoff
    meas_idx_to_anc: Dict[int, str] = {
        info["meas_idx"]: w for w, info in clean_ancillas.items()
    }
    last_check_idx = max(meas_idx_to_anc.keys())

    # Precompute earliest quantum op index using each raw bit (for strict causality guard)
    first_q_use: Dict[str, int] = {}
    for idx, op in enumerate(ops):
        if op.phase.bits:
            for b in op.phase.bits:
                if b not in first_q_use:
                    first_q_use[b] = idx
        if op.phase.sign_bits:
            for b in op.phase.sign_bits:
                if b not in first_q_use:
                    first_q_use[b] = idx
        if op.cond is not None and op.cond.bits:
            for b in op.cond.bits:
                if b not in first_q_use:
                    first_q_use[b] = idx

    # Assign contiguous integer IDs to all wires in the circuit
    wire_to_id: Dict[str, int] = {}
    for w in circ.inputs:
        if w not in wire_to_id:
            wire_to_id[w] = len(wire_to_id)
    for op in ops:
        if op.wire not in wire_to_id:
            wire_to_id[op.wire] = len(wire_to_id)
        if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other:
            if op.other not in wire_to_id:
                wire_to_id[op.other] = len(wire_to_id)
    n_w = len(wire_to_id)

    # Stabilizer group state:
    # Either stored in `gens` (during gate updates) or in MSB XOR-basis `pivots` (during meas queries).
    # Each generator (x_mask, z_mask, ab) means (-1)^ab P(x_mask, z_mask) |\psi> = |\psi>.
    gens_x: List[int] = []
    gens_z: List[int] = []
    gens_a: List[AffineBit] = []
    pivots: Dict[int, Tuple[int, int, AffineBit]] = {}
    pivots_valid = True  # True when `pivots` accurately reflects the current stabilizer group

    def _sync_to_gens() -> None:
        nonlocal gens_x, gens_z, gens_a, pivots_valid
        if pivots_valid:
            gens_x = [e[0] for e in pivots.values()]
            gens_z = [e[1] for e in pivots.values()]
            gens_a = [e[2] for e in pivots.values()]
            pivots_valid = False

    def _insert_into_pivots(x: int, z: int, ab: AffineBit) -> bool:
        """Insert commuting generator (x, z, ab) into MSB XOR basis `pivots`.
        Returns False on exact contradiction (-I == +I), True otherwise."""
        symp = (x << n_w) | z
        while symp:
            p = symp.bit_length() - 1
            entry = pivots.get(p)
            if entry is not None:
                px, pz, pab = entry
                sgn = _pauli_comm_mul_sign(x, z, px, pz)
                x ^= px
                z ^= pz
                ab = ab ^ pab ^ sgn
                symp = (x << n_w) | z
            else:
                pivots[p] = (x, z, ab)
                return True
        if ab.is_one():
            return False
        return True

    def _sync_to_pivots() -> bool:
        nonlocal pivots, pivots_valid
        if pivots_valid:
            return True
        pivots = {}
        for x, z, ab in zip(gens_x, gens_z, gens_a):
            if not _insert_into_pivots(x, z, ab):
                return False
        pivots_valid = True
        return True

    def _query_pauli_in_pivots(tx: int, tz: int) -> Optional[AffineBit]:
        """Assuming (tx, tz) commutes with all of `pivots`, return det_ab if in span, else None."""
        rx, rz = tx, tz
        acc_ab = _ZERO_BIT
        acc_sgn = 0
        symp = (rx << n_w) | rz
        while symp:
            p = symp.bit_length() - 1
            entry = pivots.get(p)
            if entry is None:
                return None
            px, pz, pab = entry
            acc_sgn ^= _pauli_comm_mul_sign(rx, rz, px, pz)
            rx ^= px
            rz ^= pz
            acc_ab = acc_ab ^ pab
            symp = (rx << n_w) | rz
        return acc_ab ^ acc_sgn

    def _project_bit_zero(is_x_bit: bool, q_bit: int) -> None:
        """Project S onto the maximal commuting subgroup where bit `q_bit` in x (or z) is 0."""
        _sync_to_gens()
        n_g = len(gens_x)
        first_idx = -1
        for k in range(n_g):
            val = gens_x[k] if is_x_bit else gens_z[k]
            if val & q_bit:
                first_idx = k
                break
        if first_idx == -1:
            return
        fx, fz, fa = gens_x[first_idx], gens_z[first_idx], gens_a[first_idx]
        for k in range(first_idx + 1, n_g):
            val = gens_x[k] if is_x_bit else gens_z[k]
            if val & q_bit:
                sgn = _pauli_comm_mul_sign(gens_x[k], gens_z[k], fx, fz)
                gens_x[k] ^= fx
                gens_z[k] ^= fz
                gens_a[k] = gens_a[k] ^ fa ^ sgn
        # Delete generator `first_idx`
        last = n_g - 1
        if first_idx != last:
            gens_x[first_idx] = gens_x[last]
            gens_z[first_idx] = gens_z[last]
            gens_a[first_idx] = gens_a[last]
        gens_x.pop()
        gens_z.pop()
        gens_a.pop()

    def _close_wire_axis_in_pivots(is_x_axis: bool, q_id: int, val_ab: AffineBit) -> bool:
        """Close wire `q_id` along X (or Z) axis in `pivots` assuming opposite-axis bit is 0 everywhere.
        Substitutes P_w -> (-1)^{val_ab} I. Returns False on (-I == +I) contradiction."""
        q_bit = 1 << q_id
        piv_bit = (n_w + q_id) if is_x_axis else q_id
        popped = pivots.pop(piv_bit, None)
        for p in list(pivots.keys()):
            px, pz, pab = pivots[p]
            if is_x_axis:
                if px & q_bit:
                    pivots[p] = (px ^ q_bit, pz, pab ^ val_ab)
            else:
                if pz & q_bit:
                    pivots[p] = (px, pz ^ q_bit, pab ^ val_ab)
        if popped is not None:
            ex, ez, eab = popped
            if is_x_axis:
                ex ^= q_bit
            else:
                ez ^= q_bit
            eab = eab ^ val_ab
            if not _insert_into_pivots(ex, ez, eab):
                return False
        return True

    def _handle_discard(q_id: int) -> None:
        q_bit = 1 << q_id
        _project_bit_zero(True, q_bit)
        _project_bit_zero(False, q_bit)

    def _handle_seed_prep(kind: str, q_id: int, ph: AffinePhase) -> None:
        if not ph.is_pauli_only():
            return
        q_bit = 1 << q_id
        ab = AffineBit(int(ph.offset), ph.bits)
        x_new = q_bit if kind == "PX" else 0
        z_new = q_bit if kind == "PZ" else 0
        if pivots_valid:
            piv_bit = (n_w + q_id) if kind == "PX" else q_id
            pivots[piv_bit] = (x_new, z_new, ab)
        else:
            gens_x.append(x_new)
            gens_z.append(z_new)
            gens_a.append(ab)

    bit_subst: Dict[str, AffineBit] = {}
    bit_def_idx: Dict[str, int] = {}
    delete_indices: Set[int] = set()
    eliminated_ancillas: List[str] = []

    for idx in range(last_check_idx + 1):
        op = _subst_op(ops[idx], bit_subst)
        kind = op.kind
        w = op.wire
        q = wire_to_id[w]
        q_bit = 1 << q
        cond = op.cond
        ph = op.phase

        # Normalize constant cond for tracking
        if cond is not None:
            if cond.is_zero():
                continue
            if cond.is_one():
                cond = None
            elif kind in ("Z", "X") and ph.is_const() and ph.offset == _ONE:
                ph = AffinePhase(offset=Fraction(cond.const), bits=cond.bits)
                cond = None

        if kind in ("PZ", "PX"):
            _handle_seed_prep(kind, q, ph)
            continue

        if kind == "DISCARD":
            _handle_discard(q)
            continue

        if kind in ("RESET_Z", "RESET_X"):
            _handle_discard(q)
            q2 = wire_to_id[op.other]
            _handle_seed_prep("PZ" if kind == "RESET_Z" else "PX", q2, _ZERO_PHASE)
            continue

        if kind in ("POST_Z", "POST_X"):
            if ph.is_pauli_only():
                is_x_post = (kind == "POST_X")
                _project_bit_zero(not is_x_post, q_bit)
                if not _sync_to_pivots():
                    return circ, False
                val_ab = AffineBit(int(ph.offset), ph.bits)
                if not _close_wire_axis_in_pivots(is_x_post, q, val_ab):
                    return circ, False
            else:
                _handle_discard(q)
            continue

        if kind in ("MZ", "MX"):
            is_x_meas = (kind == "MX")
            raw_bit = op.other

            # Check if any generator anticommutes with P_m (Z_w has x_w == 1; X_w has z_w == 1)
            if pivots_valid:
                has_anti = any((e[1] if is_x_meas else e[0]) & q_bit for e in pivots.values())
            else:
                src = gens_z if is_x_meas else gens_x
                has_anti = any(v & q_bit for v in src)

            if has_anti:
                # Non-deterministic measurement: project out anticommuting subgroup, keep op
                _project_bit_zero(not is_x_meas, q_bit)
                if not _sync_to_pivots():
                    return circ, False
                bit_def_idx[raw_bit] = idx
                if not _close_wire_axis_in_pivots(is_x_meas, q, AffineBit(0, frozenset({raw_bit}))):
                    return circ, False
                continue

            # P_m commutes with all generators in S: check exact span membership in RREF/XOR basis
            if not _sync_to_pivots():
                return circ, False

            tx = q_bit if is_x_meas else 0
            tz = 0 if is_x_meas else q_bit
            det_ab = _query_pauli_in_pivots(tx, tz)

            can_elim = False
            anc_w = meas_idx_to_anc.get(idx)
            if det_ab is not None and anc_w is not None:
                # Strict causality guard: every bit in det_ab must be defined strictly before
                # any quantum op consuming `raw_bit`.
                use_idx = first_q_use.get(raw_bit, n_ops + 1)
                causal_ok = all(
                    (b in bit_def_idx and bit_def_idx[b] < use_idx)
                    for b in det_ab.bits
                )
                # Strict No-FF guard: if orig_ff == 0, never introduce quantum feedforward
                no_ff_ok = (orig_ff > 0) or (use_idx > n_ops) or (len(det_ab.bits) == 0)
                if causal_ok and no_ff_ok:
                    can_elim = True

            if can_elim and det_ab is not None and anc_w is not None:
                for del_i in clean_ancillas[anc_w]["op_indices"]:
                    delete_indices.add(del_i)
                bit_subst[raw_bit] = det_ab
                eliminated_ancillas.append(anc_w)
                _record(
                    trace,
                    "projective_stabilizer_meas_elim",
                    wire=anc_w,
                    bit=raw_bit,
                    det_const=det_ab.const,
                    det_bits=sorted(det_ab.bits),
                )
                if not _close_wire_axis_in_pivots(is_x_meas, q, det_ab):
                    return circ, False
            else:
                bit_def_idx[raw_bit] = idx
                if not _close_wire_axis_in_pivots(is_x_meas, q, AffineBit(0, frozenset({raw_bit}))):
                    return circ, False
            continue

        # --- Conditional non-Pauli gates: project onto commuting subgroup ---
        if cond is not None:
            if kind == "Z":
                _project_bit_zero(True, q_bit)
            elif kind == "X":
                _project_bit_zero(False, q_bit)
            elif kind == "H":
                _handle_discard(q)
            elif kind == "CX":
                qt_bit = 1 << wire_to_id[op.other]
                _project_bit_zero(True, q_bit)
                _project_bit_zero(False, qt_bit)
            elif kind == "CZ":
                qb_bit = 1 << wire_to_id[op.other]
                _project_bit_zero(True, q_bit)
                _project_bit_zero(True, qb_bit)
            continue

        # --- Unconditional Quantum Gates ---
        if kind == "H":
            _sync_to_gens()
            for k in range(len(gens_x)):
                xk = gens_x[k]
                zk = gens_z[k]
                has_x = bool(xk & q_bit)
                has_z = bool(zk & q_bit)
                if has_x and has_z:
                    gens_a[k] = gens_a[k] ^ 1
                elif has_x != has_z:
                    gens_x[k] = xk ^ q_bit
                    gens_z[k] = zk ^ q_bit
            continue

        if kind == "Z":
            if ph.is_zero():
                continue
            if ph.is_clifford():
                _sync_to_gens()
                off = ph.offset
                p_ab = AffineBit(1 if off == _ONE else 0, ph.bits)
                if off == _HALF:
                    # S: X -> +Y, Y -> -X, Z -> Z
                    for k in range(len(gens_x)):
                        if gens_x[k] & q_bit:
                            if gens_z[k] & q_bit:
                                gens_a[k] = gens_a[k] ^ 1
                            gens_z[k] ^= q_bit
                            if not p_ab.is_zero():
                                gens_a[k] = gens_a[k] ^ p_ab
                elif off == _THREE_HALVES:
                    # Sdg: X -> -Y, Y -> +X, Z -> Z
                    for k in range(len(gens_x)):
                        if gens_x[k] & q_bit:
                            if not (gens_z[k] & q_bit):
                                gens_a[k] = gens_a[k] ^ 1
                            gens_z[k] ^= q_bit
                            if not p_ab.is_zero():
                                gens_a[k] = gens_a[k] ^ p_ab
                else:
                    # Pure Pauli Z (possibly with affine bits)
                    if not p_ab.is_zero():
                        for k in range(len(gens_x)):
                            if gens_x[k] & q_bit:
                                gens_a[k] = gens_a[k] ^ p_ab
            else:
                # Non-Clifford Z rotation: only generators with x_q == 0 survive
                _project_bit_zero(True, q_bit)
            continue

        if kind == "X":
            if ph.is_zero():
                continue
            if ph.is_clifford():
                _sync_to_gens()
                off = ph.offset
                p_ab = AffineBit(1 if off == _ONE else 0, ph.bits)
                if off == _HALF:
                    # SX = H S H: Z -> -Y, Y -> +Z, X -> X
                    for k in range(len(gens_x)):
                        if gens_z[k] & q_bit:
                            if not (gens_x[k] & q_bit):
                                gens_a[k] = gens_a[k] ^ 1
                            gens_x[k] ^= q_bit
                            if not p_ab.is_zero():
                                gens_a[k] = gens_a[k] ^ p_ab
                elif off == _THREE_HALVES:
                    # SXdg = H Sdg H: Z -> +Y, Y -> -Z, X -> X
                    for k in range(len(gens_x)):
                        if gens_z[k] & q_bit:
                            if gens_x[k] & q_bit:
                                gens_a[k] = gens_a[k] ^ 1
                            gens_x[k] ^= q_bit
                            if not p_ab.is_zero():
                                gens_a[k] = gens_a[k] ^ p_ab
                else:
                    # Pure Pauli X (possibly with affine bits)
                    if not p_ab.is_zero():
                        for k in range(len(gens_x)):
                            if gens_z[k] & q_bit:
                                gens_a[k] = gens_a[k] ^ p_ab
            else:
                # Non-Clifford X rotation: only generators with z_q == 0 survive
                _project_bit_zero(False, q_bit)
            continue

        if kind == "CX":
            _sync_to_gens()
            c_bit = q_bit
            t_bit = 1 << wire_to_id[op.other]
            for k in range(len(gens_x)):
                xk = gens_x[k]
                zk = gens_z[k]
                xc = 1 if (xk & c_bit) else 0
                zt = 1 if (zk & t_bit) else 0
                if xc or zt:
                    if xc and zt:
                        xt = 1 if (xk & t_bit) else 0
                        zc = 1 if (zk & c_bit) else 0
                        if (xt ^ zc ^ 1) == 1:
                            gens_a[k] = gens_a[k] ^ 1
                    if xc:
                        gens_x[k] = xk ^ t_bit
                    if zt:
                        gens_z[k] = zk ^ c_bit
            continue

        if kind == "CZ":
            _sync_to_gens()
            a_bit = q_bit
            b_bit = 1 << wire_to_id[op.other]
            for k in range(len(gens_x)):
                xk = gens_x[k]
                xa = 1 if (xk & a_bit) else 0
                xb = 1 if (xk & b_bit) else 0
                if xa or xb:
                    zk = gens_z[k]
                    if xa and xb:
                        za = 1 if (zk & a_bit) else 0
                        zb = 1 if (zk & b_bit) else 0
                        if za ^ zb:
                            gens_a[k] = gens_a[k] ^ 1
                    if xb:
                        zk ^= a_bit
                    if xa:
                        zk ^= b_bit
                    gens_z[k] = zk
            continue

    if not eliminated_ancillas:
        return circ, False

    # Rebuild circuit with eliminated ancillas removed and `bit_subst` substituted everywhere
    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in delete_indices:
            continue
        op2 = _subst_op(op, bit_subst)
        if op2.cond is not None and op2.cond.is_const():
            if op2.cond.const == 0:
                continue
            op2 = LMOp(kind=op2.kind, wire=op2.wire, other=op2.other, phase=op2.phase, cond=None)
        if op2.kind in ("Z", "X") and op2.cond is None and op2.phase.is_zero():
            continue
        new_ops.append(op2)

    new_cmap = {c: ab.substitute(bit_subst) for c, ab in circ.classical_map.items()}
    cand = _rebuild(circ, new_ops, classical_map=new_cmap)

    # Strict No-FF invariant + structural validation
    if orig_ff == 0 and compute_stats(cand)["feedforward_ops"] != 0:
        return circ, False
    validate_linear_map_circuit(cand)
    return cand, True


# ===========================================================================
# PASS 3: 2-Tier Konig, 3-Tier Parity-Invariant CSP & Single-Hub CNOT Scheduler
# ===========================================================================

def _sim_gf2_cnot_block(ops: Sequence[LMOp]) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    """Compute exact GF(2) linear map of a CX-only sequence in O(|B|) bit-vector ops."""
    wires: List[str] = []
    w2i: Dict[str, int] = {}
    for op in ops:
        if op.wire not in w2i:
            w2i[op.wire] = len(wires)
            wires.append(op.wire)
        if op.other not in w2i:
            w2i[op.other] = len(wires)
            wires.append(op.other)
    state = [1 << i for i in range(len(wires))]
    for op in ops:
        state[w2i[op.other]] ^= state[w2i[op.wire]]
    return tuple(wires), tuple(state)


def _verify_gf2_equal(orig_ops: Sequence[LMOp], cand_ops: Sequence[LMOp]) -> bool:
    """Mandatory exact GF(2) linear-map equality check between two CX blocks."""
    wires: List[str] = []
    w2i: Dict[str, int] = {}
    for op in orig_ops:
        if op.wire not in w2i:
            w2i[op.wire] = len(wires)
            wires.append(op.wire)
        if op.other not in w2i:
            w2i[op.other] = len(wires)
            wires.append(op.other)
    n = len(wires)
    s_orig = [1 << i for i in range(n)]
    for op in orig_ops:
        s_orig[w2i[op.other]] ^= s_orig[w2i[op.wire]]
    s_cand = [1 << i for i in range(n)]
    for op in cand_ops:
        ic = w2i.get(op.wire, -1)
        it = w2i.get(op.other, -1)
        if ic < 0 or it < 0:
            return False
        s_cand[it] ^= s_cand[ic]
    return s_orig == s_cand


def _block_end_depth_2q(ops: Sequence[LMOp], init_t2q: Dict[str, int]) -> Tuple[int, int]:
    """Return (max_end_2q, internal_depth_2q) for a CX block given incoming wire timestamps."""
    t_map = dict(init_t2q)
    t_zero: Dict[str, int] = {}
    max_t = 0
    max_int = 0
    for op in ops:
        c, t = op.wire, op.other
        nt = max(t_map.get(c, 0), t_map.get(t, 0)) + 1
        t_map[c] = nt
        t_map[t] = nt
        if nt > max_t:
            max_t = nt
        ni = max(t_zero.get(c, 0), t_zero.get(t, 0)) + 1
        t_zero[c] = ni
        t_zero[t] = ni
        if ni > max_int:
            max_int = ni
    return max_t, max_int


def _konig_bipartite_edge_color(
    edges: Sequence[Tuple[str, str]],
) -> List[List[int]]:
    """Exact Konig augmenting-path (Kempe chain) bipartite edge coloring using exactly Delta colors.

    Input ``edges`` must be a simple bipartite graph with disjoint left (control) and right (target)
    vertex sets. Returns list of Delta color classes, each a list of edge indices.
    """
    n_e = len(edges)
    if n_e == 0:
        return []

    deg: Dict[str, int] = {}
    for u, v in edges:
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    delta = max(deg.values())

    # adj_color[vertex][color] = (neighbor_vertex, edge_index)
    adj_color: Dict[str, Dict[int, Tuple[str, int]]] = {v: {} for v in deg}
    edge_color = [-1] * n_e

    for e_idx, (u, v) in enumerate(edges):
        au = adj_color[u]
        av = adj_color[v]

        # 1. Try a color free at both u and v
        free_both = -1
        for c in range(delta):
            if c not in au and c not in av:
                free_both = c
                break
        if free_both != -1:
            au[free_both] = (v, e_idx)
            av[free_both] = (u, e_idx)
            edge_color[e_idx] = free_both
            continue

        # 2. Pick c1 free at u and c2 free at v
        c1 = -1
        for c in range(delta):
            if c not in au:
                c1 = c
                break
        c2 = -1
        for c in range(delta):
            if c not in av:
                c2 = c
                break

        # 3. Trace maximal alternating (c1, c2) Kempe path starting from v
        path: List[Tuple[str, str, int, int]] = []  # (x, y, edge_idx, old_color)
        cur_v = v
        cur_c = c1
        while cur_c in adj_color[cur_v]:
            nxt_v, pe_idx = adj_color[cur_v][cur_c]
            path.append((cur_v, nxt_v, pe_idx, cur_c))
            cur_v = nxt_v
            cur_c = c2 if cur_c == c1 else c1

        # Remove old path entries from adj_color, then re-insert with swapped colors
        for x, y, _, old_c in path:
            adj_color[x].pop(old_c, None)
            adj_color[y].pop(old_c, None)
        for x, y, pe_idx, old_c in path:
            new_c = c2 if old_c == c1 else c1
            adj_color[x][new_c] = (y, pe_idx)
            adj_color[y][new_c] = (x, pe_idx)
            edge_color[pe_idx] = new_c

        # Now c1 is guaranteed free at both u and v (bipartite parity prevents path reaching u)
        au[c1] = (v, e_idx)
        av[c1] = (u, e_idx)
        edge_color[e_idx] = c1

    layers: List[List[int]] = [[] for _ in range(delta)]
    for e_idx, c in enumerate(edge_color):
        layers[c].append(e_idx)
    return layers


def _stage_a_parity_greedy(
    n_e: int,
    edges_u: Sequence[int],
    edges_v: Sequence[int],
    edges_is_z: Sequence[bool],
    n_v: int,
    v_deg_init: Sequence[int],
    edge_to_couples: Sequence[List[Tuple[int, int, bool]]],
    pair_init_rem: Sequence[int],
    target_par: Sequence[int],
    max_layers: int,
    priority_mode: int,
) -> Optional[Tuple[int, List[int]]]:
    """Stage A: Fast O(|E|*Delta) parity-constrained layer-by-layer greedy matching."""
    col = [-1] * n_e
    rem_deg = list(v_deg_init)
    pair_rem = list(pair_init_rem)
    pair_par = [0] * len(pair_init_rem)
    uncolored = list(range(n_e))

    layer = 0
    while uncolored:
        if layer >= max_layers:
            return None

        # Sort uncolored edges by priority heuristic
        if priority_mode == 0:
            # High critical-path vertex degree first, X-low bias
            uncolored.sort(
                key=lambda e: (
                    -max(rem_deg[edges_u[e]], rem_deg[edges_v[e]]),
                    -(rem_deg[edges_u[e]] + rem_deg[edges_v[e]]),
                    1 if edges_is_z[e] else 0,
                    e,
                )
            )
        elif priority_mode == 1:
            # Critical vertex degree + sum degree, Z-low bias
            uncolored.sort(
                key=lambda e: (
                    -max(rem_deg[edges_u[e]], rem_deg[edges_v[e]]),
                    -(rem_deg[edges_u[e]] + rem_deg[edges_v[e]]),
                    0 if edges_is_z[e] else 1,
                    e,
                )
            )
        else:
            # Middle-tier (shared data) degree first, X-low bias
            uncolored.sort(
                key=lambda e: (
                    -(rem_deg[edges_v[e]] if not edges_is_z[e] else rem_deg[edges_u[e]]),
                    -(rem_deg[edges_u[e]] + rem_deg[edges_v[e]]),
                    1 if edges_is_z[e] else 0,
                    e,
                )
            )

        used_v = [False] * n_v
        placed_any = False
        next_uncolored: List[int] = []

        for e in uncolored:
            u = edges_u[e]
            v = edges_v[e]
            if used_v[u] or used_v[v]:
                next_uncolored.append(e)
                continue

            # Check local parity feasibility for all undecided couples involving e
            ok = True
            for p, other_e, is_x_side in edge_to_couples[e]:
                if col[other_e] == -1:
                    if pair_rem[p] == 1:
                        inv = 1 if is_x_side else 0
                        if (pair_par[p] ^ inv) != target_par[p]:
                            ok = False
                            break
            if not ok:
                next_uncolored.append(e)
                continue

            # Commit edge e to this layer
            col[e] = layer
            used_v[u] = True
            used_v[v] = True
            rem_deg[u] -= 1
            rem_deg[v] -= 1
            placed_any = True
            for p, other_e, is_x_side in edge_to_couples[e]:
                if col[other_e] == -1:
                    pair_rem[p] -= 1
                    if is_x_side:
                        pair_par[p] ^= 1

        if not placed_any:
            return None
        uncolored = next_uncolored
        layer += 1

    # Verify all pair parities match target_par
    for p in range(len(pair_init_rem)):
        if pair_par[p] != target_par[p]:
            return None
    return layer, col


def _stage_b_parity_csp(
    n_e: int,
    edges_u: Sequence[int],
    edges_v: Sequence[int],
    edges_is_z: Sequence[bool],
    v_edges: Sequence[List[int]],
    pair_couples: Sequence[List[Tuple[int, int]]],
    target_par: Sequence[int],
    num_c: int,
    node_budget: int,
) -> Optional[List[int]]:
    """Stage B: Bounded iterative MRV/DSATUR CSP with bound-decided parity arc consistency & X-low/Z-high bias."""
    n_v = len(v_edges)
    e_pairs: List[List[int]] = [[] for _ in range(n_e)]
    for p, cs in enumerate(pair_couples):
        seen_p: Set[int] = set()
        for ex, ez in cs:
            if ex not in seen_p:
                e_pairs[ex].append(p)
                seen_p.add(ex)
            if ez not in seen_p:
                e_pairs[ez].append(p)
                seen_p.add(ez)

    full_mask = (1 << num_c) - 1
    dom = [full_mask] * n_e
    col = [-1] * n_e
    v_sat = [0] * n_v
    edge_deg = [len(v_edges[edges_u[e]]) + len(v_edges[edges_v[e]]) for e in range(n_e)]

    asc_colors = tuple(range(num_c))
    desc_colors = tuple(range(num_c - 1, -1, -1))
    dom_trail: List[Tuple[int, int]] = []

    def _undo(d_mark: int) -> None:
        while len(dom_trail) > d_mark:
            ei, old_d = dom_trail.pop()
            dom[ei] = old_d

    def _set_dom(ei: int, nd: int, q_edges: List[int]) -> bool:
        if nd == 0:
            return False
        if nd != dom[ei]:
            dom_trail.append((ei, dom[ei]))
            dom[ei] = nd
            q_edges.append(ei)
        return True

    def _assign_and_propagate(e_init: int, c_init: int) -> bool:
        col[e_init] = c_init
        c_bit = 1 << c_init
        if dom[e_init] != c_bit:
            dom_trail.append((e_init, dom[e_init]))
            dom[e_init] = c_bit

        q_edges: List[int] = [e_init]

        # 1. Vertex-disjointness forward checking
        for v in (edges_u[e_init], edges_v[e_init]):
            for e2 in v_edges[v]:
                if col[e2] == -1 and (dom[e2] & c_bit):
                    if not _set_dom(e2, dom[e2] & ~c_bit, q_edges):
                        return False

        # 2. Bound-decided parity arc-consistency propagation across affected (ax, az) pairs
        head = 0
        while head < len(q_edges):
            qe = q_edges[head]
            head += 1
            for p in e_pairs[qe]:
                undec_ex = -1
                undec_ez = -1
                undec_minx = 0
                undec_maxx = 0
                undec_minz = 0
                undec_maxz = 0
                n_undec = 0
                par = 0
                for ex, ez in pair_couples[p]:
                    dxm = dom[ex]
                    dzm = dom[ez]
                    minx = (dxm & -dxm).bit_length() - 1
                    maxx = dxm.bit_length() - 1
                    minz = (dzm & -dzm).bit_length() - 1
                    maxz = dzm.bit_length() - 1
                    # Since ex and ez share middle vertex d, col[ex] != col[ez] always!
                    if maxx <= minz:
                        par ^= 1
                    elif minx >= maxz:
                        pass
                    else:
                        n_undec += 1
                        if n_undec > 1:
                            break
                        undec_ex = ex
                        undec_ez = ez
                        undec_minx = minx
                        undec_maxx = maxx
                        undec_minz = minz
                        undec_maxz = maxz

                if n_undec == 0:
                    if par != target_par[p]:
                        return False
                elif n_undec == 1:
                    need = par ^ target_par[p]  # 1 => need col[ex] < col[ez]
                    if need == 1:
                        mx = (1 << undec_maxz) - 1
                        mz = ~((1 << (undec_minx + 1)) - 1)
                    else:
                        mx = ~((1 << (undec_minz + 1)) - 1)
                        mz = (1 << undec_maxx) - 1
                    if not _set_dom(undec_ex, dom[undec_ex] & mx, q_edges):
                        return False
                    if not _set_dom(undec_ez, dom[undec_ez] & mz, q_edges):
                        return False

        return True

    def _select_mrv_edge() -> int:
        best_e = -1
        best_size = num_c + 1
        best_sat = -1
        best_deg = -1
        for e in range(n_e):
            if col[e] != -1:
                continue
            ds = _popcount(dom[e])
            if ds == 1:
                return e
            sat = v_sat[edges_u[e]] + v_sat[edges_v[e]]
            deg = edge_deg[e]
            if (
                ds < best_size
                or (ds == best_size and sat > best_sat)
                or (ds == best_size and sat == best_sat and deg > best_deg)
            ):
                best_size = ds
                best_sat = sat
                best_deg = deg
                best_e = e
        return best_e

    def _ordered_colors(e: int) -> List[int]:
        d = dom[e]
        seq = desc_colors if edges_is_z[e] else asc_colors
        return [c for c in seq if (d >> c) & 1]

    nodes = 0
    first_e = _select_mrv_edge()
    if first_e == -1:
        return col

    # Iterative explicit-stack backtracking DFS (immune to Python recursion limits)
    # Frame: [chosen_e, candidate_colors, next_idx, d_mark]
    stack: List[List[Any]] = [[first_e, _ordered_colors(first_e), 0, -1]]
    assigned = 0

    while stack:
        frame = stack[-1]
        e = frame[0]
        cands = frame[1]
        ci = frame[2]

        if frame[3] != -1:
            col[e] = -1
            v_sat[edges_u[e]] -= 1
            v_sat[edges_v[e]] -= 1
            assigned -= 1
            _undo(frame[3])
            frame[3] = -1

        if ci >= len(cands):
            stack.pop()
            continue

        c = cands[ci]
        frame[2] = ci + 1
        nodes += 1
        if nodes > node_budget:
            while stack:
                fr = stack.pop()
                if fr[3] != -1:
                    col[fr[0]] = -1
                    v_sat[edges_u[fr[0]]] -= 1
                    v_sat[edges_v[fr[0]]] -= 1
                    _undo(fr[3])
            return None

        d_mark = len(dom_trail)
        frame[3] = d_mark
        v_sat[edges_u[e]] += 1
        v_sat[edges_v[e]] += 1

        if not _assign_and_propagate(e, c):
            col[e] = -1
            v_sat[edges_u[e]] -= 1
            v_sat[edges_v[e]] -= 1
            _undo(d_mark)
            frame[3] = -1
            continue

        assigned += 1
        if assigned == n_e:
            return col

        nxt_e = _select_mrv_edge()
        stack.append([nxt_e, _ordered_colors(nxt_e), 0, -1])

    return None


def _stage_c_tabu_min_conflicts(
    n_e: int,
    block: Sequence[LMOp],
    edges_u: Sequence[int],
    edges_v: Sequence[int],
    edges_is_z: Sequence[bool],
    v_edges: Sequence[List[int]],
    edge_to_couples: Sequence[List[Tuple[int, int, bool]]],
    pair_couples: Sequence[List[Tuple[int, int]]],
    target_par: Sequence[int],
    num_c: int,
    max_steps: int = 6000,
) -> Optional[List[int]]:
    """Deterministic Konig-seeded Tabu Min-Conflicts fallback for dense non-planar 3-tier graphs."""
    n_v = len(v_edges)
    n_p = len(pair_couples)
    x_idx = [e for e in range(n_e) if not edges_is_z[e]]
    z_idx = [e for e in range(n_e) if edges_is_z[e]]

    kx = _konig_bipartite_edge_color([(block[e].wire, block[e].other) for e in x_idx])
    kz = _konig_bipartite_edge_color([(block[e].wire, block[e].other) for e in z_idx])

    col = [0] * n_e
    for c, lyr in enumerate(kx):
        cc = c if c < num_c else (num_c - 1)
        for pos in lyr:
            col[x_idx[pos]] = cc
    z_shift = max(0, num_c - len(kz))
    for c, lyr in enumerate(kz):
        cc = (z_shift + c) if (z_shift + c) < num_c else (num_c - 1)
        for pos in lyr:
            col[z_idx[pos]] = cc

    v_cnt = [[0] * num_c for _ in range(n_v)]
    for e in range(n_e):
        v_cnt[edges_u[e]][col[e]] += 1
        v_cnt[edges_v[e]][col[e]] += 1

    pair_par = [0] * n_p
    for p, cs in enumerate(pair_couples):
        s = 0
        for ex, ez in cs:
            if col[ex] < col[ez]:
                s ^= 1
        pair_par[p] = s

    v_confs = sum(cnt * (cnt - 1) // 2 for row in v_cnt for cnt in row)
    p_confs = sum(1 for p in range(n_p) if pair_par[p] != target_par[p])
    bad_v_set: Set[int] = {v for v in range(n_v) if any(cnt > 1 for cnt in v_cnt[v])}
    bad_p_set: Set[int] = {p for p in range(n_p) if pair_par[p] != target_par[p]}

    tabu = [[0] * num_c for _ in range(n_e)]
    rng = random.Random(0)

    for step in range(1, max_steps + 1):
        if v_confs == 0 and p_confs == 0:
            return col

        if bad_v_set and (not bad_p_set or rng.random() < 0.5):
            v = rng.choice(tuple(bad_v_set))
            cand_es = [e for e in v_edges[v] if v_cnt[v][col[e]] > 1]
            if not cand_es:
                bad_v_set.discard(v)
                continue
            e = rng.choice(cand_es)
        else:
            p = rng.choice(tuple(bad_p_set))
            ex, ez = rng.choice(pair_couples[p])
            e = ex if rng.random() < 0.5 else ez

        old_c = col[e]
        u = edges_u[e]
        v = edges_v[e]
        couples_e = edge_to_couples[e]
        cur_vc = (v_cnt[u][old_c] - 1) + (v_cnt[v][old_c] - 1)

        best_delta = 1 << 30
        ties: List[int] = []
        best_all_delta = 1 << 30
        all_ties: List[int] = []

        for c in range(num_c):
            if c == old_c:
                continue
            d_vc = (v_cnt[u][c] + v_cnt[v][c]) - cur_vc
            d_pc = 0
            for p, oe, is_x in couples_e:
                co = col[oe]
                old_inv = 1 if (old_c < co if is_x else co < old_c) else 0
                new_inv = 1 if (c < co if is_x else co < c) else 0
                if old_inv != new_inv:
                    d_pc += -1 if pair_par[p] != target_par[p] else 1
            delta = 3 * d_vc + 2 * d_pc
            if delta < best_all_delta:
                best_all_delta = delta
                all_ties = [c]
            elif delta == best_all_delta:
                all_ties.append(c)
            if tabu[e][c] <= step or (v_confs + d_vc == 0 and p_confs + d_pc == 0):
                if delta < best_delta:
                    best_delta = delta
                    ties = [c]
                elif delta == best_delta:
                    ties.append(c)

        if not ties:
            ties = all_ties
            best_delta = best_all_delta

        if best_delta > 0 and rng.random() < 0.1:
            new_c = rng.randrange(num_c)
            while new_c == old_c:
                new_c = rng.randrange(num_c)
        else:
            new_c = rng.choice(ties)

        tabu[e][old_c] = step + 7
        v_confs += (v_cnt[u][new_c] + v_cnt[v][new_c]) - cur_vc
        v_cnt[u][old_c] -= 1
        v_cnt[v][old_c] -= 1
        v_cnt[u][new_c] += 1
        v_cnt[v][new_c] += 1
        col[e] = new_c

        for w_v in (u, v):
            if any(cnt > 1 for cnt in v_cnt[w_v]):
                bad_v_set.add(w_v)
            else:
                bad_v_set.discard(w_v)

        for p, oe, is_x in couples_e:
            co = col[oe]
            old_inv = 1 if (old_c < co if is_x else co < old_c) else 0
            new_inv = 1 if (new_c < co if is_x else co < new_c) else 0
            if old_inv != new_inv:
                was_bad = pair_par[p] != target_par[p]
                pair_par[p] ^= 1
                is_bad = pair_par[p] != target_par[p]
                if was_bad and not is_bad:
                    p_confs -= 1
                    bad_p_set.discard(p)
                elif not was_bad and is_bad:
                    p_confs += 1
                    bad_p_set.add(p)

    return None


def _solve_3tier_parity_block(
    block: Sequence[LMOp],
    memo: Dict[Tuple[Tuple[int, int], ...], Optional[List[int]]],
) -> Optional[List[LMOp]]:
    """Solve 3-tier (A_X -> D -> A_Z) parity-invariant edge coloring; returns reordered ops or None."""
    n_e = len(block)
    if n_e < 2:
        return None

    # Check simple edges & 3-tier partition
    ctrls = {op.wire for op in block}
    targs = {op.other for op in block}
    d_set = ctrls & targs
    if not d_set:
        return None
    ax_set = ctrls - targs
    az_set = targs - ctrls
    if not ax_set or not az_set:
        return None

    seen_edges: Set[Tuple[str, str]] = set()
    for op in block:
        u, v = op.wire, op.other
        if not ((u in ax_set and v in d_set) or (u in d_set and v in az_set)):
            return None
        if (u, v) in seen_edges:
            return None
        seen_edges.add((u, v))

    # Canonical isomorphic signature for memoization across identical QEC rounds
    w_sig_id: Dict[str, int] = {}
    sig_list: List[Tuple[int, int]] = []
    for op in block:
        iu = w_sig_id.get(op.wire)
        if iu is None:
            iu = len(w_sig_id)
            w_sig_id[op.wire] = iu
        iv = w_sig_id.get(op.other)
        if iv is None:
            iv = len(w_sig_id)
            w_sig_id[op.other] = iv
        sig_list.append((iu, iv))
    sig = tuple(sig_list)

    if sig in memo:
        perm = memo[sig]
        if perm is None:
            return None
        return [block[i] for i in perm]

    # Compute current internal depth and max vertex degree Delta
    _, orig_int_depth = _block_end_depth_2q(block, {})
    n_v = len(w_sig_id)
    v_edges: List[List[int]] = [[] for _ in range(n_v)]
    edges_u: List[int] = [0] * n_e
    edges_v: List[int] = [0] * n_e
    edges_is_z: List[bool] = [False] * n_e

    d_x_edges: Dict[int, List[int]] = {}
    d_z_edges: Dict[int, List[int]] = {}

    for e_idx, (op, (iu, iv)) in enumerate(zip(block, sig_list)):
        edges_u[e_idx] = iu
        edges_v[e_idx] = iv
        is_z = op.other in az_set
        edges_is_z[e_idx] = is_z
        v_edges[iu].append(e_idx)
        v_edges[iv].append(e_idx)
        if is_z:
            d_z_edges.setdefault(iu, []).append(e_idx)
        else:
            d_x_edges.setdefault(iv, []).append(e_idx)

    v_deg = [len(lst) for lst in v_edges]
    delta = max(v_deg)
    if orig_int_depth <= delta:
        memo[sig] = None
        return None

    # Build overlapping (ax, az) pair couples & exact target parities from original block order
    pair_map: Dict[Tuple[int, int], int] = {}
    pair_couples: List[List[Tuple[int, int]]] = []
    target_par: List[int] = []
    edge_to_couples: List[List[Tuple[int, int, bool]]] = [[] for _ in range(n_e)]

    for d_id, x_list in d_x_edges.items():
        z_list = d_z_edges.get(d_id)
        if not z_list:
            continue
        for ex in x_list:
            ax_id = edges_u[ex]
            for ez in z_list:
                az_id = edges_v[ez]
                key = (ax_id, az_id)
                p = pair_map.get(key)
                if p is None:
                    p = len(pair_couples)
                    pair_map[key] = p
                    pair_couples.append([])
                    target_par.append(0)
                pair_couples[p].append((ex, ez))
                if ex < ez:
                    target_par[p] ^= 1
                edge_to_couples[ex].append((p, ez, True))
                edge_to_couples[ez].append((p, ex, False))

    pair_init_rem = [len(cs) for cs in pair_couples]

    best_k = orig_int_depth
    best_col: Optional[List[int]] = None

    # Stage A: Fast O(|E|*Delta) parity-constrained greedy matching (3 priority modes)
    for mode in (0, 1, 2):
        res_a = _stage_a_parity_greedy(
            n_e,
            edges_u,
            edges_v,
            edges_is_z,
            n_v,
            v_deg,
            edge_to_couples,
            pair_init_rem,
            target_par,
            best_k,
            mode,
        )
        if res_a is not None:
            ka, cola = res_a
            if ka < best_k:
                best_k = ka
                best_col = cola
                if best_k == delta:
                    break

    # Stage B: Bounded MRV/DSATUR arc-consistency CSP trying num_c = delta (then delta+1 if helpful)
    if best_k > delta:
        budget = n_e + 600
        col_b = _stage_b_parity_csp(
            n_e,
            edges_u,
            edges_v,
            edges_is_z,
            v_edges,
            pair_couples,
            target_par,
            delta,
            budget,
        )
        if col_b is not None:
            best_k = delta
            best_col = col_b
        elif delta + 1 < best_k:
            col_b2 = _stage_b_parity_csp(
                n_e,
                edges_u,
                edges_v,
                edges_is_z,
                v_edges,
                pair_couples,
                target_par,
                delta + 1,
                budget,
            )
            if col_b2 is not None:
                best_k = delta + 1
                best_col = col_b2

    # Stage C: Deterministic Konig-seeded Tabu Min-Conflicts fallback for non-planar dense 3-tier graphs
    if best_k > delta + 1:
        cand_k = best_k - 1
        while cand_k > delta:
            col_c = _stage_c_tabu_min_conflicts(
                n_e,
                block,
                edges_u,
                edges_v,
                edges_is_z,
                v_edges,
                edge_to_couples,
                pair_couples,
                target_par,
                cand_k,
                max_steps=6000,
            )
            if col_c is not None:
                best_k = cand_k
                best_col = col_c
                cand_k -= 1
            else:
                break

    if best_col is None or best_k >= orig_int_depth:
        memo[sig] = None
        return None

    # Build layer-ordered edge permutation
    layers: List[List[int]] = [[] for _ in range(best_k)]
    for e_idx, c in enumerate(best_col):
        layers[c].append(e_idx)
    perm = [e_idx for lyr in layers for e_idx in lyr]
    cand_ops = [block[i] for i in perm]

    # Mandatory exact GF(2) linear-map verification before caching or accepting
    if not _verify_gf2_equal(block, cand_ops):
        memo[sig] = None
        return None

    memo[sig] = perm
    return cand_ops


def _is_single_hub_star(block: Sequence[LMOp]) -> Optional[Tuple[str, bool]]:
    """If `block` (len >= 2) is a simple commuting single-hub CX star, return (hub_wire, hub_is_ctrl)."""
    if len(block) < 2:
        return None
    # Check all CX(h, *) with distinct targets
    c0 = block[0].wire
    if all(op.wire == c0 for op in block):
        targs = [op.other for op in block]
        if len(set(targs)) == len(targs):
            return (c0, True)
    # Check all CX(*, h) with distinct controls
    t0 = block[0].other
    if all(op.other == t0 for op in block):
        ctrls = [op.wire for op in block]
        if len(set(ctrls)) == len(ctrls):
            return (t0, False)
    return None


def _schedule_single_hub_stars(
    ops_in: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], bool]:
    """Reorder contiguous single-hub commuting CX stars via ASAP-timestamp + max-remaining-degree.

    Never moves PZ/PX/MZ/MX or crosses any non-CX op, strictly preserving peak_qubits_sequential.
    """
    n = len(ops_in)
    if n < 2:
        return list(ops_in), False

    # Precompute total remaining 2Q degree of every wire from each position forward
    rem_2q_deg: Dict[str, int] = {}
    for op in ops_in:
        if op.kind in ("CX", "CZ"):
            rem_2q_deg[op.wire] = rem_2q_deg.get(op.wire, 0) + 1
            rem_2q_deg[op.other] = rem_2q_deg.get(op.other, 0) + 1

    t_2q: Dict[str, int] = {}
    out_ops: List[LMOp] = []
    any_star_reordered = False

    i = 0
    while i < n:
        op = ops_in[i]
        if op.kind == "CX" and op.cond is None:
            j = i
            while j < n and ops_in[j].kind == "CX" and ops_in[j].cond is None:
                j += 1
            block = ops_in[i:j]
            star_info = _is_single_hub_star(block)
            if star_info is not None:
                hub, hub_is_ctrl = star_info
                t_hub = t_2q.get(hub, 0)
                remaining = list(block)
                ordered: List[LMOp] = []
                # Greedy dynamic ASAP + max-remaining-degree selection
                while remaining:
                    best_pos = 0
                    best_key = (1 << 30, 1 << 30, 1 << 30, 1 << 30)
                    for idx_r, cop in enumerate(remaining):
                        leaf = cop.other if hub_is_ctrl else cop.wire
                        tl = t_2q.get(leaf, 0)
                        start_t = tl if tl > t_hub else t_hub
                        key = (start_t, -rem_2q_deg.get(leaf, 0), tl, idx_r)
                        if key < best_key:
                            best_key = key
                            best_pos = idx_r
                    chosen = remaining.pop(best_pos)
                    leaf = chosen.other if hub_is_ctrl else chosen.wire
                    nt = max(t_hub, t_2q.get(leaf, 0)) + 1
                    t_hub = nt
                    t_2q[hub] = nt
                    t_2q[leaf] = nt
                    rem_2q_deg[hub] -= 1
                    rem_2q_deg[leaf] -= 1
                    ordered.append(chosen)

                if ordered != list(block) and _verify_gf2_equal(block, ordered):
                    out_ops.extend(ordered)
                    any_star_reordered = True
                    _record(trace, "star_cnot_asap_schedule", hub=hub, size=len(block))
                else:
                    out_ops.extend(block)
            else:
                for cop in block:
                    nt = max(t_2q.get(cop.wire, 0), t_2q.get(cop.other, 0)) + 1
                    t_2q[cop.wire] = nt
                    t_2q[cop.other] = nt
                    rem_2q_deg[cop.wire] -= 1
                    rem_2q_deg[cop.other] -= 1
                    out_ops.append(cop)
            i = j
            continue

        if op.kind in ("CX", "CZ"):
            nt = max(t_2q.get(op.wire, 0), t_2q.get(op.other, 0)) + 1
            t_2q[op.wire] = nt
            t_2q[op.other] = nt
            rem_2q_deg[op.wire] -= 1
            rem_2q_deg[op.other] -= 1
        out_ops.append(op)
        i += 1

    return out_ops, any_star_reordered


def pass_commuting_cnot_depth_schedule(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass P2: Exact 2-tier Konig, 3-tier parity-invariant CSP, and single-hub CX depth scheduler."""
    ops = circ.ops
    n = len(ops)
    if n < 2:
        return circ, False

    orig_stats = compute_stats(circ)
    orig_ff = orig_stats["feedforward_ops"]

    # Phase 1: Schedule 2-tier (Konig) and 3-tier (parity-invariant Stage A + Stage B) CX blocks
    t_2q: Dict[str, int] = {}
    new_ops: List[LMOp] = []
    memo_3tier: Dict[Tuple[Tuple[int, int], ...], Optional[List[int]]] = {}
    changed_blocks = False

    i = 0
    while i < n:
        op = ops[i]
        if op.kind == "CX" and op.cond is None:
            j = i
            while j < n and ops[j].kind == "CX" and ops[j].cond is None:
                j += 1
            block = ops[i:j]

            if len(block) >= 2 and _is_single_hub_star(block) is None:
                ctrls = {cop.wire for cop in block}
                targs = {cop.other for cop in block}
                both = ctrls & targs

                if not both:
                    # Pure 2-tier bipartite block: exact Konig edge coloring (chi' = Delta)
                    edge_pairs = [(cop.wire, cop.other) for cop in block]
                    if len(set(edge_pairs)) == len(edge_pairs):
                        orig_end, orig_int = _block_end_depth_2q(block, t_2q)
                        layers = _konig_bipartite_edge_color(edge_pairs)
                        # Sort color classes by earliest incoming 2Q timestamp to reduce pipeline stalls
                        layers.sort(
                            key=lambda lyr: (
                                max((max(t_2q.get(block[e].wire, 0), t_2q.get(block[e].other, 0)) for e in lyr), default=0),
                                sum((t_2q.get(block[e].wire, 0) + t_2q.get(block[e].other, 0)) for e in lyr) / max(1, len(lyr)),
                            )
                        )
                        cand_block = [block[e] for lyr in layers for e in lyr]
                        cand_end, cand_int = _block_end_depth_2q(cand_block, t_2q)
                        if (
                            (cand_end, cand_int) < (orig_end, orig_int)
                            and _verify_gf2_equal(block, cand_block)
                        ):
                            block = tuple(cand_block)
                            changed_blocks = True
                            _record(
                                trace,
                                "konig_2tier_cnot_schedule",
                                size=len(block),
                                old_depth=orig_int,
                                new_depth=cand_int,
                            )
                else:
                    # Try exact 3-tier (A_X -> D -> A_Z) parity-invariant edge coloring
                    orig_end, orig_int = _block_end_depth_2q(block, t_2q)
                    cand_block_list = _solve_3tier_parity_block(block, memo_3tier)
                    if cand_block_list is not None:
                        # Also test reversed layer order if it keeps exact GF(2) equality and improves end_2q
                        cand_end, cand_int = _block_end_depth_2q(cand_block_list, t_2q)
                        rev_list = list(reversed(cand_block_list))
                        rev_end, rev_int = _block_end_depth_2q(rev_list, t_2q)
                        if (rev_end, rev_int) < (cand_end, cand_int) and _verify_gf2_equal(block, rev_list):
                            cand_block_list = rev_list
                            cand_end, cand_int = rev_end, rev_int
                        if (
                            (cand_end, cand_int) < (orig_end, orig_int)
                            and _verify_gf2_equal(block, cand_block_list)
                        ):
                            block = tuple(cand_block_list)
                            changed_blocks = True
                            _record(
                                trace,
                                "parity_3tier_cnot_schedule",
                                size=len(block),
                                old_depth=orig_int,
                                new_depth=cand_int,
                            )

            for cop in block:
                nt = max(t_2q.get(cop.wire, 0), t_2q.get(cop.other, 0)) + 1
                t_2q[cop.wire] = nt
                t_2q[cop.other] = nt
                new_ops.append(cop)
            i = j
            continue

        if op.kind in ("CX", "CZ"):
            nt = max(t_2q.get(op.wire, 0), t_2q.get(op.other, 0)) + 1
            t_2q[op.wire] = nt
            t_2q[op.other] = nt
        new_ops.append(op)
        i += 1

    cur_circ = _rebuild(circ, new_ops) if changed_blocks else circ
    cur_stats = compute_stats(cur_circ) if changed_blocks else orig_stats

    # Phase 2: Contiguous single-hub commuting CX star scheduling (accept strictly if depth improves)
    star_trace: List[Dict[str, Any]] = []
    star_ops, ch_star = _schedule_single_hub_stars(cur_circ.ops, star_trace)
    accepted_star = False
    if ch_star:
        star_circ = _rebuild(cur_circ, star_ops)
        star_stats = compute_stats(star_circ)
        if (
            (star_stats["depth_2q"], star_stats["depth_hw"], star_stats["depth_causal"])
            < (cur_stats["depth_2q"], cur_stats["depth_hw"], cur_stats["depth_causal"])
            and star_stats["peak_qubits_sequential"] <= cur_stats["peak_qubits_sequential"]
        ):
            cur_circ = star_circ
            cur_stats = star_stats
            accepted_star = True
            if trace is not None:
                trace.extend(star_trace)

    if not changed_blocks and not accepted_star:
        return circ, False

    if orig_ff == 0 and cur_stats["feedforward_ops"] != 0:
        return circ, False
    validate_linear_map_circuit(cur_circ)
    return cur_circ, True
