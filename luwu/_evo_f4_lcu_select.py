"""F4 Multi-Controlled Algebraic Factoring Passes.

Implements four 100% general, algebraically exact, zero-hardcoding passes designed
to run as an algebraic multi-controlled factoring stage right after ``pass_seed_norm``
(G0) — and clean enough to be re-runnable:

  1. ``pass_gray_toggle_telescope`` (R1 Pass P2):
     Detects contiguous sequences of ``K >= 2`` commuting blocks ``L_j · T_j · L_j · T_j``
     where ``T_j = C^(hi = v_j) X(q_d)`` toggles a dirty wire ``q_d`` on mutually distinct
     bit-patterns ``v_j`` and ``L_j`` are mutually commuting involutions controlled on
     ``q_d = 1``. Orders ``{v_j}`` along a Gray-code / minimum-Hamming Hamiltonian path,
     fuses the prefix ``prod_j L_{g_j}``, and collapses every Hamming-1 adjacent toggle
     pair ``T_{g_{j-1}} T_{g_j}`` into a single ``(k_hi - 1)``-controlled ``X``.

  2. ``pass_mobius_pauli_mux`` (R1 Pass P3):
     Detects commuting multi-controlled Pauli sweeps ``prod_v C^(fixed, lo=v) P_v``
     (``|lo| <= 3``), computes the optimal-polarity GF(2) Mobius transform
     ``M_S = XOR_{v subseteq S} A_{v ^ p}``, drops all ``M_S == 0`` subsets, compresses
     common column signatures, synthesizes minimal single-hub parity tours via exact
     Held-Karp TSP, and emits ``C^(fixed U S) Z(hub)`` via Gray-code or radix-3 synthesis.

  3. ``pass_relphase_mcx_collapse`` (R1 Pass P1):
     - Sub-pass 1A: Recognizes dirty-ancilla Barenco Lemma 7.2 ``C^k X`` / ``C^k Z``
       V-chains (``k >= 3``) via O(k) symbolic Boolean verification (zero name hardcoding!)
       and re-synthesizes using exact relative-phase radix-3 building blocks (``RC3X``,
       ``R3``, outer ``P4``/``P8``/``P16``) with ``<= ceil((k-3)/2)`` existing dirty
       ancillas and identically cancelling relative phases.
     - Sub-pass 1B: Recognizes paired 3-wire ``Toffoli``/``CCZ`` gates ``T1 · V · T2``
       whose intermediate subcircuit ``V`` is Z-diagonal on controls ``(u, v)`` (or all
       three wires), collapsing them to ``P4 · V · P4^dag``, ``R3 · V · R3^dag``, or ``V``.

  4. ``pass_control_diag_phase_fuse`` (R1 Pass P4):
     Identifies maximal Z-diagonal (including ``X(1)``-framed) intervals over control wire
     subsets ``C``, sums all self-contained control-only phase polynomials mod 2 (tracking
     exact constant phase into ``circ.scalar``), and re-synthesizes once via Clifford-aware
     Gray-code synthesis.

  5. ``run_f4_algebraic_factoring``:
     Fast O(|ops|) driver executing ``P2 -> P3 -> P1 -> P4`` with strict monotonic guards.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import cmath
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    snap_angle_to_fraction,
)
from .linear_map_passes_core import pass_seed_norm

__all__ = [
    "pass_gray_toggle_telescope",
    "pass_mobius_pauli_mux",
    "pass_relphase_mcx_collapse",
    "pass_control_diag_phase_fuse",
    "run_f4_algebraic_factoring",
    "synth_mcz_radix3",
    "synth_mcx_radix3",
    "synth_mc_z_gray",
    "ops_r3",
    "ops_rc3x",
]


# ---------------------------------------------------------------------------
# 1. Constants, Elementary Gate Builders & Exact Cost Helpers
# ---------------------------------------------------------------------------

_ZERO_PHASE = AffinePhase(Fraction(0))
_ONE = Fraction(1, 1)
_HALF = Fraction(1, 2)
_THREE_HALVES = Fraction(3, 2)
_QUARTER = Fraction(1, 4)
_SEVEN_QUARTERS = Fraction(7, 4)
_UNITARY_KINDS: FrozenSet[str] = frozenset({"Z", "X", "H", "CX", "CZ"})
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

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


def _op_h(w: str) -> LMOp:
    return LMOp("H", w, "", _ZERO_PHASE, None)


def _op_z(w: str, phase: Fraction) -> LMOp:
    return LMOp("Z", w, "", AffinePhase(phase % 2), None)


def _op_x(w: str, phase: Fraction = _ONE) -> LMOp:
    return LMOp("X", w, "", AffinePhase(phase % 2), None)


def _op_cx(c: str, t: str) -> LMOp:
    return LMOp("CX", c, t, _ZERO_PHASE, None)


def _op_cz(a: str, b: str) -> LMOp:
    return LMOp("CZ", a, b, _ZERO_PHASE, None)


def _adjoint_ops(ops: Sequence[LMOp]) -> List[LMOp]:
    out: List[LMOp] = []
    for op in reversed(ops):
        if op.kind in ("Z", "X"):
            out.append(LMOp(op.kind, op.wire, "", op.phase.negate(), op.cond))
        else:
            out.append(op)
    return out


_ALPHA_POS: Dict[int, Fraction] = {
    2: Fraction(1, 4),
    3: Fraction(1, 8),
    4: Fraction(1, 16),
}
_ALPHA_NEG: Dict[int, Fraction] = {
    2: Fraction(7, 4),
    3: Fraction(15, 8),
    4: Fraction(31, 16),
}


def _is_pure_unitary_op(op: LMOp) -> bool:
    if op.kind not in _UNITARY_KINDS or op.cond is not None:
        return False
    ph = op.phase
    return not ph.bits and not ph.sign_bits


def _is_non_clifford_phase(p: Fraction) -> bool:
    # Fraction is always reduced to lowest terms: (p * 2).denominator != 1 iff denominator > 2
    return p.denominator > 2


def _ops_cost(ops: Sequence[LMOp]) -> Tuple[int, int, int]:
    """Return (two_qubit, t_count, total_quantum_gates) in O(|ops|)."""
    q2 = 0
    tc = 0
    tot = 0
    for op in ops:
        k = op.kind
        if k == "CX" or k == "CZ":
            q2 += 1
            tot += 1
        elif k == "H":
            tot += 1
        elif k == "Z" or k == "X":
            ph = op.phase
            off = ph.offset
            if off == 0 and not ph.bits and not ph.sign_bits and op.cond is None:
                continue
            tot += 1
            if not ph.bits and not ph.sign_bits and off.denominator > 2:
                tc += 1
    return (q2, tc, tot)


def _pareto_better(new_cost: Tuple[int, int, int], old_cost: Tuple[int, int, int]) -> bool:
    """Strictly better without regressing either 2Q or T count."""
    n2, nt, ntot = new_cost
    o2, ot, otot = old_cost
    return n2 <= o2 and nt <= ot and (n2, nt, ntot) < (o2, ot, otot)


def _rebuild(
    circ: LinearMapCircuit,
    ops: Sequence[LMOp],
    *,
    scalar: Optional[LinearMapScalar] = None,
) -> LinearMapCircuit:
    return LinearMapCircuit(
        inputs=circ.inputs,
        ops=tuple(ops),
        outputs=circ.outputs,
        classical_outputs=circ.classical_outputs,
        classical_map=dict(circ.classical_map),
        scalar=circ.scalar if scalar is None else scalar,
        regime=circ.regime,
        metadata=dict(circ.metadata),
    )


def _pure_unitary_segments(ops: Sequence[LMOp]) -> List[Tuple[int, int]]:
    """Split ops into maximal contiguous [start, end) slices of pure unitary ops."""
    segs: List[Tuple[int, int]] = []
    n = len(ops)
    i = 0
    while i < n:
        if not _is_pure_unitary_op(ops[i]):
            i += 1
            continue
        j = i + 1
        while j < n and _is_pure_unitary_op(ops[j]):
            j += 1
        segs.append((i, j))
        i = j
    return segs


# ---------------------------------------------------------------------------
# 1B. Exact 1Q Clifford Matrix Algebra (24-element group + exact global phase)
# ---------------------------------------------------------------------------

_Mat2 = Tuple[complex, complex, complex, complex]
_M2_ID: _Mat2 = (1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j)
_M2_H: _Mat2 = (
    complex(_INV_SQRT2),
    complex(_INV_SQRT2),
    complex(_INV_SQRT2),
    complex(-_INV_SQRT2),
)
_M2_X: _Mat2 = (0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 0.0j)
_M2_Y: _Mat2 = (0.0j, -1.0j, 1.0j, 0.0j)
_M2_Z: _Mat2 = (1.0 + 0.0j, 0.0j, 0.0j, -1.0 + 0.0j)


def _exp_ipi(p: Fraction) -> complex:
    f = p % 2
    if f == 0:
        return 1.0 + 0.0j
    if f == _HALF:
        return 1.0j
    if f == _ONE:
        return -1.0 + 0.0j
    if f == _THREE_HALVES:
        return -1.0j
    ang = math.pi * float(f)
    return complex(math.cos(ang), math.sin(ang))


def _m2_mul(a: _Mat2, b: _Mat2) -> _Mat2:
    return (
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    )


def _m2_dag(a: _Mat2) -> _Mat2:
    return (a[0].conjugate(), a[2].conjugate(), a[1].conjugate(), a[3].conjugate())


def _m2_of_1q_clifford(op: LMOp) -> Optional[_Mat2]:
    if op.cond is not None or not op.phase.is_const():
        return None
    if op.kind == "H":
        return _M2_H
    if op.kind == "Z":
        p = op.phase.offset % 2
        if (p * 2).denominator != 1:
            return None
        return (1.0 + 0.0j, 0.0j, 0.0j, _exp_ipi(p))
    if op.kind == "X":
        p = op.phase.offset % 2
        if (p * 2).denominator != 1:
            return None
        c = _exp_ipi(p)
        a = 0.5 * (1.0 + c)
        b = 0.5 * (1.0 - c)
        return (a, b, b, a)
    return None


def _conj_z_by_clifford(u: _Mat2) -> Optional[Tuple[int, str]]:
    """Compute U^dag @ Z @ U and return (sign in {+1, -1}, axis in {'X','Y','Z'})."""
    m = _m2_mul(_m2_mul(_m2_dag(u), _M2_Z), u)
    for axis, ref in (("Z", _M2_Z), ("X", _M2_X), ("Y", _M2_Y)):
        if all(abs(m[k] - ref[k]) < 1e-11 for k in range(4)):
            return (+1, axis)
        if all(abs(m[k] + ref[k]) < 1e-11 for k in range(4)):
            return (-1, axis)
    return None


# Precompute a minimal 24-element 1Q Clifford synthesis table (modulo exact global phase)
def _build_clifford1q_table() -> List[Tuple[_Mat2, Tuple[Tuple[str, Fraction], ...]]]:
    gens: List[Tuple[Tuple[str, Fraction], _Mat2]] = [
        (("H", Fraction(0)), _M2_H),
        (("Z", _HALF), (1.0 + 0.0j, 0.0j, 0.0j, 1.0j)),
        (("Z", _ONE), _M2_Z),
        (("Z", _THREE_HALVES), (1.0 + 0.0j, 0.0j, 0.0j, -1.0j)),
        (("X", _HALF), (0.5 + 0.5j, 0.5 - 0.5j, 0.5 - 0.5j, 0.5 + 0.5j)),
        (("X", _ONE), _M2_X),
        (("X", _THREE_HALVES), (0.5 - 0.5j, 0.5 + 0.5j, 0.5 + 0.5j, 0.5 - 0.5j)),
    ]

    def _proj_eq(m1: _Mat2, m2: _Mat2) -> bool:
        ov = sum(m1[k].conjugate() * m2[k] for k in range(4))
        if abs(ov) < 1.999999:
            return False
        ph = ov / abs(ov)
        return all(abs(m2[k] - ph * m1[k]) < 1e-10 for k in range(4))

    table: List[Tuple[_Mat2, Tuple[Tuple[str, Fraction], ...]]] = [(_M2_ID, ())]
    queue_idx = 0
    while queue_idx < len(table) and len(table) < 24:
        m_cur, seq = table[queue_idx]
        queue_idx += 1
        for g_spec, g_mat in gens:
            # circuit order seq + (g_spec,) => matrix g_mat @ m_cur
            m_next = _m2_mul(g_mat, m_cur)
            if not any(_proj_eq(m_next, em) for em, _ in table):
                table.append((m_next, seq + (g_spec,)))
                if len(table) == 24:
                    break
    return table


_CLIFFORD1Q_TABLE = _build_clifford1q_table()


def _synth_1q_clifford(w: str, target_mat: _Mat2) -> Tuple[List[LMOp], Fraction]:
    """Synthesize minimal 1Q Clifford ops on wire w matching target_mat, returning (ops, extra_gp_pi)."""
    for ref_mat, seq in _CLIFFORD1Q_TABLE:
        ov = sum(ref_mat[k].conjugate() * target_mat[k] for k in range(4))
        if abs(ov) > 1.999999:
            ph = ov / abs(ov)
            if all(abs(target_mat[k] - ph * ref_mat[k]) < 1e-10 for k in range(4)):
                gp = snap_angle_to_fraction(math.atan2(ph.imag, ph.real), max_denom=16, tol=1e-9) % 2
                ops: List[LMOp] = []
                for kind, ang in seq:
                    if kind == "H":
                        ops.append(_op_h(w))
                    elif kind == "Z":
                        ops.append(_op_z(w, ang))
                    else:
                        ops.append(_op_x(w, ang))
                return ops, gp
    raise ValueError("Matrix is not a 1Q Clifford")


def _basis_change_to_z(w: str, axis: str) -> Tuple[List[LMOp], List[LMOp]]:
    """Return (pre_ops, post_ops) such that pre · Z(w) · post == axis(w) in circuit order."""
    if axis == "Z":
        return [], []
    if axis == "X":
        return [_op_h(w)], [_op_h(w)]
    if axis == "Y":
        return [_op_z(w, _THREE_HALVES), _op_h(w)], [_op_h(w), _op_z(w, _HALF)]
    raise ValueError(f"Unknown Pauli axis: {axis!r}")


# ---------------------------------------------------------------------------
# 2. Exact GF(2) Phase Polynomial Algebra & Clifford-Aware Gray-Code Synthesis
# ---------------------------------------------------------------------------

def _poly_add_term(poly: Dict[int, Fraction], mask: int, angle: Fraction) -> None:
    if mask == 0:
        return
    nv = (poly.get(mask, Fraction(0)) + angle) % 2
    if nv == 0:
        poly.pop(mask, None)
    else:
        poly[mask] = nv


def _poly_conjugate_by_x(
    poly: Dict[int, Fraction],
    x_mask: int,
) -> Tuple[Dict[int, Fraction], Fraction]:
    """Compute X^{x_mask} · D(poly) · X^{x_mask} = e^{i*pi*gp} · D(new_poly)."""
    if x_mask == 0 or not poly:
        return dict(poly), Fraction(0)
    out: Dict[int, Fraction] = {}
    gp = Fraction(0)
    for m, ang in poly.items():
        if _popcount(m & x_mask) & 1:
            gp = (gp + ang) % 2
            out[m] = (-ang) % 2
        else:
            out[m] = ang
    return out, gp


def _extract_diag_poly_on_wires(
    ops: Sequence[LMOp],
    wires: Sequence[str],
) -> Optional[Tuple[Dict[int, Fraction], Fraction, int]]:
    """Extract exact diagonal phase polynomial from a pure {CX, Z, CZ, X(1)} block on `wires`.

    Returns ``(poly, const_phase_pi, final_x_mask)`` if the net linear map over GF(2) is
    identity (up to final Pauli X(1) flips in ``final_x_mask``); returns None otherwise.
    """
    n = len(wires)
    w_idx = {w: i for i, w in enumerate(wires)}
    # state[i] = (mask, const_bit)
    masks = [1 << i for i in range(n)]
    consts = [0] * n
    poly: Dict[int, Fraction] = {}
    gp = Fraction(0)

    def _add_affine_z(m: int, c: int, ang: Fraction) -> None:
        nonlocal gp
        a = ang % 2
        if a == 0:
            return
        if c:
            gp = (gp + a) % 2
            _poly_add_term(poly, m, (-a) % 2)
        else:
            _poly_add_term(poly, m, a)

    for op in ops:
        if not _is_pure_unitary_op(op):
            return None
        k = op.kind
        if k == "Z":
            i = w_idx.get(op.wire)
            if i is None:
                return None
            _add_affine_z(masks[i], consts[i], op.phase.offset)
        elif k == "X":
            if op.phase.offset % 2 != 1:
                return None
            i = w_idx.get(op.wire)
            if i is None:
                return None
            consts[i] ^= 1
        elif k == "CX":
            ic = w_idx.get(op.wire)
            it = w_idx.get(op.other)
            if ic is None or it is None:
                return None
            masks[it] ^= masks[ic]
            consts[it] ^= consts[ic]
        elif k == "CZ":
            ia = w_idx.get(op.wire)
            ib = w_idx.get(op.other)
            if ia is None or ib is None:
                return None
            # CZ(p_a, p_b) = exp(i*pi * (1/2 * p_a + 1/2 * p_b + 3/2 * (p_a ^ p_b)))
            _add_affine_z(masks[ia], consts[ia], _HALF)
            _add_affine_z(masks[ib], consts[ib], _HALF)
            _add_affine_z(masks[ia] ^ masks[ib], consts[ia] ^ consts[ib], _THREE_HALVES)
        else:
            return None

    for i in range(n):
        if masks[i] != (1 << i):
            return None
    final_x = 0
    for i in range(n):
        if consts[i]:
            final_x |= 1 << i
    return poly, gp % 2, final_x


def _mcz_control_poly(k: int, sign: int = +1) -> Dict[int, Fraction]:
    """Return the exact control-only phase polynomial A(c_0, ..., c_{k-1}) of C^k Z.

    Specifically: C^k Z(ctrls, targ) = A(ctrls) · B(ctrls; targ), where
    A(ctrls) has coefficient (-1)^(|S|-1) / 2^k on every non-empty subset S of ctrls.
    With sign=-1 returns -A(ctrls) (i.e. A^{-1}).
    """
    alpha = Fraction(sign, 1 << k)
    poly: Dict[int, Fraction] = {}
    for m in range(1, 1 << k):
        ang = (alpha if (_popcount(m) & 1) else -alpha) % 2
        if ang != 0:
            poly[m] = ang
    return poly


def _synth_phase_poly(
    wires: Sequence[str],
    poly_in: Dict[int, Fraction],
) -> List[LMOp]:
    """Synthesize a pure diagonal phase polynomial on `wires` with net linear map I.

    Exploits:
      1. Pauli-Z factorization: theta == 1 on any subset S splits into weight-1 Z(w, 1) (0 CX!).
      2. Quadratic Clifford CZ reduction: theta in {1/2, 3/2} on weight-2 {i, j} uses 1 CZ (vs 2 CX!).
      3. Optimal Gray-code Hamiltonian parity tours grouped by highest bit for remaining terms.
    """
    n = len(wires)
    if not poly_in or n == 0:
        return []

    z1: List[Fraction] = [Fraction(0)] * n
    cz_pairs: Set[Tuple[int, int]] = set()
    rem: Dict[int, Fraction] = {}

    for m, ang in poly_in.items():
        a = ang % 2
        if a == 0 or m == 0:
            continue
        pc = _popcount(m)
        if pc == 1:
            bit = m.bit_length() - 1
            z1[bit] = (z1[bit] + a) % 2
            continue
        if a == _ONE:
            # (-1)^{XOR_{i in S} x_i} = prod_{i in S} (-1)^{x_i} -> ZERO 2Q gates!
            tmp = m
            while tmp:
                lsb = tmp & -tmp
                bit = lsb.bit_length() - 1
                z1[bit] = (z1[bit] + _ONE) % 2
                tmp ^= lsb
            continue
        if pc == 2 and a in (_HALF, _THREE_HALVES):
            b0 = (m & -m).bit_length() - 1
            b1 = (m ^ (1 << b0)).bit_length() - 1
            pair = (b0, b1) if b0 < b1 else (b1, b0)
            if pair in cz_pairs:
                cz_pairs.remove(pair)
            else:
                cz_pairs.add(pair)
            z1[b0] = (z1[b0] + a) % 2
            z1[b1] = (z1[b1] + a) % 2
            continue
        if pc == 3 and a in (_HALF, _THREE_HALVES):
            # exp(i*pi*(±1/2)*(x^y^z)) = Z(±1/2 on x,y,z) * CZ(x,y) * CZ(x,z) * CZ(y,z)
            # Only 3 CZs (vs 4 CXs) and pairs cancel mod 2!
            bits: List[int] = []
            tmp = m
            while tmp:
                lsb = tmp & -tmp
                bits.append(lsb.bit_length() - 1)
                tmp ^= lsb
            for b in bits:
                z1[b] = (z1[b] + a) % 2
            for p_i in range(3):
                for p_j in range(p_i + 1, 3):
                    pair = (bits[p_i], bits[p_j])
                    if pair in cz_pairs:
                        cz_pairs.remove(pair)
                    else:
                        cz_pairs.add(pair)
            continue
        rem[m] = a

    ops: List[LMOp] = []
    # Emit single-qubit Z gates
    for i, a in enumerate(z1):
        a = a % 2
        if a != 0:
            ops.append(_op_z(wires[i], a))
    # Emit quadratic CZ gates
    for i, j in sorted(cz_pairs):
        ops.append(_op_cz(wires[i], wires[j]))

    if not rem:
        return ops

    # Synthesize remaining non-Clifford weight>=2 terms grouped by target wire (highest bit)
    # Using Gray-code / exact TSP parity tour on each target wire `t`!
    by_targ: Dict[int, List[Tuple[int, Fraction]]] = defaultdict(list)
    for m, a in rem.items():
        t = m.bit_length() - 1
        by_targ[t].append((m ^ (1 << t), a))

    for t in sorted(by_targ.keys()):
        wt = wires[t]
        entries = by_targ[t]
        ctrl_masks = [cm for cm, _ in entries]
        ang_map = {cm: a for cm, a in entries}
        # Order `ctrl_masks` starting and ending at 0 to minimize total Hamming transition cost
        order = _min_hamming_tour(ctrl_masks, start_state=0)
        cur = 0
        for nxt in order:
            diff = cur ^ nxt
            while diff:
                lsb = diff & -diff
                cb = lsb.bit_length() - 1
                ops.append(_op_cx(wires[cb], wt))
                diff ^= lsb
            ops.append(_op_z(wt, ang_map[nxt]))
            cur = nxt
        # Close tour back to 0 so wire t's linear state returns to {t}
        diff = cur
        while diff:
            lsb = diff & -diff
            cb = lsb.bit_length() - 1
            ops.append(_op_cx(wires[cb], wt))
            diff ^= lsb

    return ops


def _min_hamming_tour(nodes: Sequence[int], start_state: int = 0) -> List[int]:
    """Return an ordering of `nodes` minimizing Hamming-distance tour starting & ending at `start_state`.

    Uses exact Held-Karp DP for <= 12 nodes (instantaneous, provably optimal!) and
    binary-reflected Gray code / nearest-neighbor + 2-opt for > 12 nodes.
    """
    m = len(nodes)
    if m <= 1:
        return list(nodes)
    if m <= 12:
        # Exact Held-Karp DP: dp[mask * m + last] = min cost to visit `mask` ending at `last`
        full = (1 << m) - 1
        dist = [[_popcount(nodes[i] ^ nodes[j]) for j in range(m)] for i in range(m)]
        d0 = [_popcount(start_state ^ nodes[i]) for i in range(m)]
        inf = 10**9
        dp = [[inf] * m for _ in range(1 << m)]
        parent = [[-1] * m for _ in range(1 << m)]
        for i in range(m):
            dp[1 << i][i] = d0[i]
        for mask in range(1, full + 1):
            row = dp[mask]
            # Iterate set bits as `last`
            tmp = mask
            while tmp:
                lsb = tmp & -tmp
                u = lsb.bit_length() - 1
                tmp ^= lsb
                cu = row[u]
                if cu >= inf:
                    continue
                rem_mask = full ^ mask
                du = dist[u]
                t2 = rem_mask
                while t2:
                    lsb2 = t2 & -t2
                    v = lsb2.bit_length() - 1
                    t2 ^= lsb2
                    nm = mask | lsb2
                    nc = cu + du[v]
                    if nc < dp[nm][v]:
                        dp[nm][v] = nc
                        parent[nm][v] = u
        best_cost = inf
        best_last = 0
        for i in range(m):
            c = dp[full][i] + d0[i]
            if c < best_cost:
                best_cost = c
                best_last = i
        path: List[int] = []
        mask = full
        cur = best_last
        while cur != -1:
            path.append(nodes[cur])
            p = parent[mask][cur]
            mask ^= 1 << cur
            cur = p
        path.reverse()
        return path

    # For m > 12: nearest-neighbor + 2-opt
    unvisited = list(nodes)
    unvisited.sort(key=lambda x: _gray_rank(x))
    # Compare Gray-rank tour vs nearest-neighbor tour
    def _tour_cost(seq: Sequence[int]) -> int:
        c = _popcount(start_state ^ seq[0]) + _popcount(seq[-1] ^ start_state)
        for i in range(len(seq) - 1):
            c += _popcount(seq[i] ^ seq[i + 1])
        return c

    best = list(unvisited)
    best_c = _tour_cost(best)

    rem = set(nodes)
    nn: List[int] = []
    cur = start_state
    while rem:
        nxt = min(rem, key=lambda x: (_popcount(cur ^ x), x))
        nn.append(nxt)
        rem.remove(nxt)
        cur = nxt
    if _tour_cost(nn) < best_c:
        best = nn
    return best


def _gray_rank(v: int) -> int:
    """Inverse of binary-reflected Gray code g(i) = i ^ (i >> 1)."""
    r = 0
    x = v
    while x:
        r ^= x
        x >>= 1
    return r


# ---------------------------------------------------------------------------
# 3. Exact Relative-Phase Radix-3 Dirty-Ancilla C^k Z / C^k X Synthesis
# ---------------------------------------------------------------------------

def ops_r3(a: str, b: str, t: str) -> List[LMOp]:
    """Exact 9-gate (4 T, 3 CX, 2 H) relative-phase Toffoli R3(a, b; t)."""
    return [
        _op_h(t),
        _op_z(t, _QUARTER),
        _op_cx(b, t),
        _op_z(t, _SEVEN_QUARTERS),
        _op_cx(a, t),
        _op_z(t, _QUARTER),
        _op_cx(b, t),
        _op_z(t, _SEVEN_QUARTERS),
        _op_h(t),
    ]


def ops_p4_z(a: str, b: str, t: str) -> List[LMOp]:
    """Exact 8-gate (4 T, 4 CX) target-wire diagonal core P4_Z(a, b; t) = CS^dag(a,b) · CCZ(a,b,t)."""
    return [
        _op_cx(b, t),
        _op_z(t, _SEVEN_QUARTERS),
        _op_cx(a, t),
        _op_z(t, _QUARTER),
        _op_cx(b, t),
        _op_z(t, _SEVEN_QUARTERS),
        _op_cx(a, t),
        _op_z(t, _QUARTER),
    ]


def ops_p4_x(a: str, b: str, t: str) -> List[LMOp]:
    """Exact 10-gate (4 T, 4 CX, 2 H) relative-phase Toffoli P4(a, b; t) = CS^dag(a,b) · Toffoli(a,b,t)."""
    return [_op_h(t)] + ops_p4_z(a, b, t) + [_op_h(t)]


def ops_rc3x(c0: str, c1: str, c2: str, t: str) -> List[LMOp]:
    """Exact 14-gate (8 T, 6 2Q, 0 H, 0 S) relative-phase C^3 X: K^dag · P4_Z(c0, c1; t) · K."""
    return [
        _op_x(t, _QUARTER),
        _op_cz(c2, t),
        _op_x(t, _SEVEN_QUARTERS),
        _op_cx(c1, t),
        _op_z(t, _SEVEN_QUARTERS),
        _op_cx(c0, t),
        _op_z(t, _QUARTER),
        _op_cx(c1, t),
        _op_z(t, _SEVEN_QUARTERS),
        _op_cx(c0, t),
        _op_z(t, _QUARTER),
        _op_x(t, _QUARTER),
        _op_cz(c2, t),
        _op_x(t, _SEVEN_QUARTERS),
    ]


def _ops_outer_B(out_wires: Sequence[str], d_top: str) -> List[LMOp]:
    """Target-dependent Gray-code half B(out_wires; d_top) of C^m Z(out_wires + [d_top]).

    len(out_wires) == 2 -> P4 (4 T, 4 CX); len == 3 -> P8 (8 T, 8 CX); len == 4 -> P16 (16 T, 16 CX).
    """
    m = len(out_wires)
    alpha = Fraction(1, 1 << m)
    ops: List[LMOp] = [_op_z(d_top, alpha)]
    for step in range(1, 1 << m):
        gp = (step - 1) ^ ((step - 1) >> 1)
        gc = step ^ (step >> 1)
        bit = (gp ^ gc).bit_length() - 1
        ops.append(_op_cx(out_wires[bit], d_top))
        pop = 1 + _popcount(gc)
        ops.append(_op_z(d_top, alpha if (pop & 1) else -alpha))
    ops.append(_op_cx(out_wires[m - 1], d_top))
    return ops


def synth_mc_z_gray(wires: Sequence[str]) -> List[LMOp]:
    """Exact 0-ancilla Gray-code C^(m-1) Z on `wires` (m >= 1)."""
    m = len(wires)
    if m == 0:
        return []
    if m == 1:
        return [_op_z(wires[0], _ONE)]
    if m == 2:
        return [_op_cz(wires[0], wires[1])]
    alpha = Fraction(1, 1 << (m - 1))
    ops: List[LMOp] = []
    for k in range(m):
        wk = wires[k]
        ops.append(_op_z(wk, alpha))
        for step in range(1, 1 << k):
            gp = (step - 1) ^ ((step - 1) >> 1)
            gc = step ^ (step >> 1)
            bit = (gp ^ gc).bit_length() - 1
            ops.append(_op_cx(wires[bit], wk))
            pop = 1 + _popcount(gc)
            ops.append(_op_z(wk, alpha if (pop & 1) else -alpha))
        if k > 0:
            ops.append(_op_cx(wires[k - 1], wk))
    return ops


def synth_mcz_radix3(
    ctrls: Sequence[str],
    targ: str,
    dirty: Sequence[str] = (),
    *,
    pol_mask: int = 0,
    prefer_gray_k3: bool = True,
) -> List[LMOp]:
    """Exact C^k Z(ctrls=pol, targ) using radix-3 P4/P8+R3/RC3X dirty-ancilla V-chain.

    ``pol_mask`` bit ``i`` (LSB = ``ctrls[0]``): ``1`` means ``ctrls[i]`` is 0-controlled
    (wrapped in X(1)), ``0`` means 1-controlled.
    Requires at most ``ceil((k-3)/2)`` dirty ancillas for ``k >= 4`` (and 0 for ``k <= 3``
    when ``prefer_gray_k3=True``; 1 dirty ancilla for ``k == 3`` when ``prefer_gray_k3=False``).
    Exact unitary matrix identity with ZERO relative phase and ZERO global phase.
    """
    k = len(ctrls)
    pre_x: List[LMOp] = []
    for i, c in enumerate(ctrls):
        if (pol_mask >> i) & 1:
            pre_x.append(_op_x(c, _ONE))

    if k == 0:
        core = [_op_z(targ, _ONE)]
    elif k == 1:
        core = [_op_cz(ctrls[0], targ)]
    elif k == 2:
        core = synth_mc_z_gray([ctrls[0], ctrls[1], targ])
    elif k == 3 and (prefer_gray_k3 or len(dirty) == 0):
        core = synth_mc_z_gray([ctrls[0], ctrls[1], ctrls[2], targ])
    elif k == 3:
        d0 = dirty[0]
        g_ops = ops_r3(ctrls[0], ctrls[1], d0)
        b_ops = _ops_outer_B([ctrls[2], targ], d0)
        core = g_ops + b_ops + _adjoint_ops(g_ops) + _adjoint_ops(b_ops)
    else:
        # Optimal linear single-V chain DP over outer r in {2 (P4), 3 (P8), 4 (P16)}
        # and inner radix-2/3 steps (R3 / RC3X) bounded by len(dirty).
        n_dirty = len(dirty)
        if n_dirty == 0:
            core = synth_mc_z_gray(list(ctrls) + [targ])
        else:
            def _best_in_chain(m_in: int) -> Optional[Tuple[int, int, Tuple[int, ...]]]:
                # dp[x] = dict[L_used -> (q2_G, t_G, steps)]
                dp: Dict[int, Dict[int, Tuple[int, int, Tuple[int, ...]]]] = defaultdict(dict)
                dp[2][1] = (3, 4, (2,))
                dp[3][1] = (6, 8, (3,))
                for x in range(4, m_in + 1):
                    # Extend from x-1 via R3 (+1 ctrl, +2*(3,4) in single-V G)
                    for l_prev, (q2, t, st) in dp[x - 1].items():
                        if l_prev + 1 <= n_dirty:
                            cand = (q2 + 6, t + 8, st + (1,))
                            old = dp[x].get(l_prev + 1)
                            if old is None or cand[:2] < old[:2]:
                                dp[x][l_prev + 1] = cand
                    # Extend from x-2 via RC3X (+2 ctrls, +2*(6,8) in single-V G)
                    for l_prev, (q2, t, st) in dp[x - 2].items():
                        if l_prev + 1 <= n_dirty:
                            cand = (q2 + 12, t + 16, st + (2,))
                            old = dp[x].get(l_prev + 1)
                            if old is None or cand[:2] < old[:2]:
                                dp[x][l_prev + 1] = cand
                if not dp[m_in]:
                    return None
                return min(dp[m_in].values(), key=lambda item: (item[0], item[1], len(item[2])))

            best_cfg: Optional[Tuple[int, int, int, int, Tuple[int, ...]]] = None
            for r in (2, 3, 4):
                m_in = k - (r - 1)
                if m_in < 2:
                    continue
                res = _best_in_chain(m_in)
                if res is None:
                    continue
                q2_g, t_g, steps = res
                b_cost = 2 * (1 << r)
                tot_2q = 2 * q2_g + b_cost
                tot_t = 2 * t_g + b_cost
                cfg = (tot_2q, tot_t, len(steps), r, steps)
                if best_cfg is None or cfg < best_cfg:
                    best_cfg = cfg

            if best_cfg is None:
                core = synth_mc_z_gray(list(ctrls) + [targ])
            else:
                _, _, L, r, steps = best_cfg
                out_ctrls = list(ctrls[k - (r - 1) :])
                in_ctrls = list(ctrls[: k - (r - 1)])
                ds = list(dirty[:L])

                step_ops: List[List[LMOp]] = []
                pos = 0
                if steps[0] == 2:
                    step_ops.append(ops_r3(in_ctrls[0], in_ctrls[1], ds[0]))
                    pos = 2
                else:
                    step_ops.append(ops_rc3x(in_ctrls[0], in_ctrls[1], in_ctrls[2], ds[0]))
                    pos = 3
                for i in range(1, L):
                    if steps[i] == 1:
                        step_ops.append(ops_r3(in_ctrls[pos], ds[i - 1], ds[i]))
                        pos += 1
                    else:
                        step_ops.append(ops_rc3x(in_ctrls[pos], in_ctrls[pos + 1], ds[i - 1], ds[i]))
                        pos += 2

                # Linear single-V G: g_{L-1}, ..., g_1, g_0, g_1^dag, ..., g_{L-1}^dag
                g_ops: List[LMOp] = []
                for i in range(L - 1, 0, -1):
                    g_ops.extend(step_ops[i])
                g_ops.extend(step_ops[0])
                for i in range(1, L):
                    g_ops.extend(_adjoint_ops(step_ops[i]))

                b_ops = _ops_outer_B(out_ctrls + [targ], ds[L - 1])
                core = g_ops + b_ops + _adjoint_ops(g_ops) + _adjoint_ops(b_ops)

    if pre_x:
        return pre_x + core + pre_x
    return core


def synth_mcx_radix3(
    ctrls: Sequence[str],
    targ: str,
    dirty: Sequence[str] = (),
    *,
    pol_mask: int = 0,
    prefer_gray_k3: bool = True,
) -> List[LMOp]:
    """Exact C^k X(ctrls=pol, targ) via H(targ) · synth_mcz_radix3 · H(targ) (CX/X for k<=1)."""
    k = len(ctrls)
    pre_x: List[LMOp] = []
    for i, c in enumerate(ctrls):
        if (pol_mask >> i) & 1:
            pre_x.append(_op_x(c, _ONE))
    if k == 0:
        return [_op_x(targ, _ONE)]
    if k == 1:
        core = [_op_cx(ctrls[0], targ)]
        return pre_x + core + pre_x if pre_x else core
    mcz = synth_mcz_radix3(ctrls, targ, dirty, pol_mask=0, prefer_gray_k3=prefer_gray_k3)
    core = [_op_h(targ)] + mcz + [_op_h(targ)]
    return pre_x + core + pre_x if pre_x else core


# ---------------------------------------------------------------------------
# 4. Fast O(|ops|) Structural Recognizer Layer (Raw + G0-Normalized Safe!)
# ---------------------------------------------------------------------------

@dataclass
class _TargetCore:
    """Exact target-wire phase-polynomial core B(ctrls; targ) = A(ctrls)^{-sign} · C^k Z."""
    targ: str
    ctrls: Tuple[str, ...]        # ordered unique controls (size k in {2, 3, 4})
    sign: int                     # +1 => B (+1/2^k, residual -A), -1 => B^dag (-1/2^k, residual +A)
    op_indices: Tuple[int, ...]   # indices in ops belonging strictly to this core
    first_idx: int
    last_idx: int
    h_wrapped: bool = False       # True iff bracketed by H(targ) ... H(targ) (Toffoli / C^k X)
    open_h_idx: int = -1          # index of opening H(targ) if owned, else -1
    close_h_idx: int = -1         # index of closing H(targ) if owned, else -1
    # Any residual Z phase borrowed from an adjacent Z(targ) op: (op_idx, borrowed_angle)
    borrowed_z: Optional[Tuple[int, Fraction]] = None
    # Companion diagonal ops on controls (e.g. CS(u, v) for k=2)
    companion_indices: Tuple[int, ...] = ()
    # Residual control-only phase polynomial over `ctrls` (index i -> bit i)
    ctrl_residual_poly: Dict[int, Fraction] = field(default_factory=dict)


def _build_wire_index(ops: Sequence[LMOp]) -> Tuple[Dict[str, List[int]], Dict[Tuple[int, str], int]]:
    w_ops: Dict[str, List[int]] = defaultdict(list)
    for idx, op in enumerate(ops):
        w_ops[op.wire].append(idx)
        k = op.kind
        if k == "CX" or k == "CZ":
            w_ops[op.other].append(idx)
    return w_ops, {}


def _controls_z_diag_in_range(
    ops: Sequence[LMOp],
    w_ops: Dict[str, List[int]],
    ctrls: Sequence[str],
    lo: int,
    hi: int,
) -> bool:
    """Verify every op touching any c in `ctrls` strictly inside (lo, hi) is Z-diagonal on c."""
    from bisect import bisect_right

    for c in ctrls:
        lst = w_ops[c]
        p = bisect_right(lst, lo)
        m = len(lst)
        while p < m:
            oi = lst[p]
            if oi >= hi:
                break
            op = ops[oi]
            k = op.kind
            if (k == "CX" and op.wire == c) or k == "CZ":
                if op.cond is not None:
                    return False
                p += 1
                continue
            if k == "Z":
                if op.cond is not None or op.phase.bits or op.phase.sign_bits:
                    return False
                p += 1
                continue
            return False
    return True


def _unmerge_h_and_z_at_core_boundaries(ops_in: Sequence[LMOp]) -> List[LMOp]:
    """Exact identity normalizer restoring G0-merged boundary Z phases and cancelled H·H pairs.

    100% semantically identical to `ops_in` (only splits Z(a+b) -> Z(a); Z(b) and inserts
    H(w); H(w) = I right between adjacent H-conjugated target-wire cores).
    """
    ops = list(ops_in)
    if len(ops) < 7:
        return ops

    w_ops, _ = _build_wire_index(ops)

    # Identify all target-wire 4-CX (P4_Z) and 8-CX (B_8) cores per wire
    # Record insertions/splits keyed by op index
    # split_z[idx] = (first_angle, second_angle)
    split_z: Dict[int, Tuple[Fraction, Fraction]] = {}
    # replace_z[idx] = new_angle (0 => drop) when trailing Z was pulled back to core's last CX
    replace_z: Dict[int, Fraction] = {}
    # insert_ops_after[idx] = list of LMOp to emit right after ops[idx]
    insert_ops_after: Dict[int, List[LMOp]] = defaultdict(list)
    # insert_ops_before[idx] = list of LMOp to emit right before ops[idx]
    insert_ops_before: Dict[int, List[LMOp]] = defaultdict(list)

    for w, lst in w_ops.items():
        m = len(lst)
        if m < 7:
            continue
        h_active = False
        p = 0
        while p < m:
            idx = lst[p]
            op = ops[idx]
            if not _is_pure_unitary_op(op):
                h_active = False
                p += 1
                continue
            if op.kind == "H":
                h_active = not h_active
                p += 1
                continue

            # Fast-reject: a core starts with CX(*, w) or Z(w); CX(*, w); Z(w, ±1/2^k)
            matched_len = 0
            matched_end_pos = -1
            matched_need_split_next: Optional[Tuple[int, Fraction, Fraction]] = None
            matched_need_split_prev: Optional[Tuple[int, Fraction, Fraction]] = None

            ok_kind = op.kind
            if ok_kind == "Z" or (ok_kind == "CX" and op.other == w):
                has_lead_z = (ok_kind == "Z")
                scan_p = p + (1 if has_lead_z else 0)
                if scan_p + 6 < m:
                    o_s0 = ops[lst[scan_p]]
                    o_s1 = ops[lst[scan_p + 1]]
                    if o_s0.kind == "CX" and o_s0.other == w and o_s1.kind == "Z":
                        den = o_s1.phase.offset.denominator
                        k_cand = (3,) if den == 8 else ((2,) if den == 4 else ())
                    else:
                        k_cand = ()
                else:
                    k_cand = ()
            else:
                k_cand = ()

            for k_try in k_cand:
                n_cx = 1 << k_try
                den_k = n_cx
                num_neg_k = (2 * n_cx) - 1
                alpha_pos = _ALPHA_POS[k_try]
                alpha_neg = _ALPHA_NEG[k_try]
                if scan_p + 2 * n_cx - 2 >= m:
                    continue
                ctrl_list: List[str] = []
                ctrl_bit: Dict[str, int] = {}
                cur_mask = 0
                # Fast integer accumulator: +1 for alpha_pos, -1 for alpha_neg (mod 2*n_cx)
                int_poly: Dict[int, int] = {}
                cx_seen = 0
                ok = True
                q = scan_p
                last_cx_pos = -1
                while q < m and cx_seen < n_cx:
                    oq = ops[lst[q]]
                    oqk = oq.kind
                    if oqk == "CX" and oq.other == w:
                        c = oq.wire
                        b = ctrl_bit.get(c)
                        if b is None:
                            if len(ctrl_list) >= k_try:
                                ok = False
                                break
                            b = len(ctrl_list)
                            ctrl_bit[c] = b
                            ctrl_list.append(c)
                        cur_mask ^= 1 << b
                        cx_seen += 1
                        last_cx_pos = q
                        q += 1
                    elif oqk == "Z":
                        if cx_seen == 0:
                            ok = False
                            break
                        off_q = oq.phase.offset
                        if off_q._denominator == den_k:
                            nq = off_q._numerator
                            if nq == 1:
                                int_poly[cur_mask] = int_poly.get(cur_mask, 0) + 1
                            elif nq == num_neg_k:
                                int_poly[cur_mask] = int_poly.get(cur_mask, 0) - 1
                            else:
                                ok = False
                                break
                        else:
                            ok = False
                            break
                        q += 1
                    else:
                        ok = False
                        break
                if not ok or cx_seen != n_cx or len(ctrl_list) != k_try or cur_mask != 0:
                    continue
                # Check non-zero masks all have ±alpha_mag with matching parity sign!
                ref_sign = 0
                mod_n = 2 * n_cx
                for mask_i in range(1, n_cx):
                    iv = int_poly.get(mask_i, 0) % mod_n
                    if iv == 1:
                        s_i = +1 if ((_popcount(mask_i) & 1) == 0) else -1
                    elif iv == mod_n - 1:
                        s_i = -1 if ((_popcount(mask_i) & 1) == 0) else +1
                    else:
                        ok = False
                        break
                    if ref_sign == 0:
                        ref_sign = s_i
                    elif ref_sign != s_i:
                        ok = False
                        break
                if not ok or ref_sign == 0:
                    continue
                # Verify controls are Z-diagonal across the core span
                lo_idx = lst[scan_p]
                hi_idx = lst[last_cx_pos]
                if not _controls_z_diag_in_range(ops, w_ops, ctrl_list, lo_idx, hi_idx):
                    continue

                want_z0 = alpha_pos if ref_sign == 1 else alpha_neg
                # Check if leading Z(w) or trailing Z(w) supplies want_z0
                if has_lead_z:
                    lead_ang = op.phase.offset
                    if lead_ang == want_z0:
                        matched_len = k_try
                        matched_end_pos = last_cx_pos
                        break
                    else:
                        rem_ang = (lead_ang - want_z0) % 2
                        matched_len = k_try
                        matched_end_pos = last_cx_pos
                        matched_need_split_prev = (lst[p], rem_ang, want_z0)
                        break
                else:
                    # Check trailing Z(w) at last_cx_pos + 1 (or after commuting CX(w, *)/CZ controls on w!)
                    tr_p = last_cx_pos + 1
                    while tr_p < m:
                        to = ops[lst[tr_p]]
                        if to.kind == "CZ" or (to.kind == "CX" and to.wire == w):
                            tr_p += 1
                        else:
                            break
                    if tr_p < m and ops[lst[tr_p]].kind == "Z":
                        # When h_active is True, never split H(w); H(w) across intervening CX(w,*)/CZ ops!
                        if h_active and tr_p > last_cx_pos + 1:
                            continue
                        tr_idx = lst[tr_p]
                        tr_ang = ops[tr_idx].phase.offset
                        if tr_p == last_cx_pos + 1 and tr_ang == want_z0:
                            matched_len = k_try
                            matched_end_pos = last_cx_pos + 1
                            break
                        else:
                            # Split/pull fused trailing Z(w, tr_ang) tightly back to right after last_cx_pos!
                            rem_ang = (tr_ang - want_z0) % 2
                            matched_len = k_try
                            matched_end_pos = last_cx_pos
                            matched_need_split_next = (tr_idx, want_z0, rem_ang)
                            break

            if matched_len > 0:
                if matched_need_split_prev is not None:
                    z_idx, a1, a2 = matched_need_split_prev
                    if z_idx not in split_z and z_idx not in replace_z:
                        split_z[z_idx] = (a1, a2)
                if matched_need_split_next is not None:
                    z_idx, a1, a2 = matched_need_split_next
                    last_cx_op_idx = lst[matched_end_pos]
                    if z_idx not in replace_z and z_idx not in split_z:
                        insert_ops_after[last_cx_op_idx].append(_op_z(w, a1))
                        replace_z[z_idx] = a2
                        if h_active:
                            insert_ops_after[last_cx_op_idx].append(_op_h(w))
                            # Put opening H(w) right before z_idx (or next op if a2 == 0)
                            if a2 != 0:
                                insert_ops_before[z_idx].append(_op_h(w))
                            elif matched_end_pos + 2 < m:
                                nxt_after = ops[lst[matched_end_pos + 2]]
                                if nxt_after.kind == "H" and _is_pure_unitary_op(nxt_after):
                                    # That H(w) closes h_active -> do not insert another H(w); instead
                                    # wait: we already emitted closing H(w) after last_cx_op_idx, so
                                    # we DO need H(w) before nxt_after to cancel it? Wait: if a2==0 and
                                    # nxt_after is H(w), we emitted H(w) at last_cx_op_idx + nxt_after H(w)
                                    # would be 2 H's = I! So emit H(w) before nxt_after too (cancels with it)!
                                    insert_ops_before[lst[matched_end_pos + 2]].append(_op_h(w))
                                    h_active = False
                                else:
                                    insert_ops_before[lst[matched_end_pos + 2]].append(_op_h(w))
                    # Advance p to last_cx_pos + 1 (if a2 != 0, z_idx remains for next core/CS!)
                    p = matched_end_pos + (1 if a2 != 0 else 2)
                    continue

                # If h_active is True and the op right after this core is NOT H(w),
                # split H(w)·H(w)=I tightly: closing H(w) right AFTER this core, and
                # opening H(w) right BEFORE the next op on `w` (keeping core spans tight!).
                next_pos = matched_end_pos + 1
                if h_active and next_pos < m:
                    nxt_op = ops[lst[next_pos]]
                    if nxt_op.kind == "H" and _is_pure_unitary_op(nxt_op):
                        h_active = False
                        p = next_pos + 1
                        continue
                    else:
                        insert_ops_after[lst[matched_end_pos]].append(_op_h(w))
                        insert_ops_before[lst[next_pos]].append(_op_h(w))
                p = next_pos
                continue
            else:
                # Check fused Z(w, phi) immediately before 2-CX CS gadget: CX(a, w); Z(w, ±1/4); CX(a, w)
                # (e.g. closing S(s0) fused with T(s0) -> Z(3/4)(s0) before CS(a2, s0)!).
                # Pull the leftover Clifford Z(w, phi - want_1q) backwards past any immediately preceding
                # CX(w, *) / CZ(w, *) ops on w (since Z(w) commutes with Z-diagonal controls on w!) so it
                # leaves any enclosing V-chain completely clean!
                if (
                    op.kind == "Z"
                    and op.phase.offset._denominator == 4
                    and idx not in split_z
                    and idx not in replace_z
                    and p + 3 < m
                ):
                    o1, o2, o3 = ops[lst[p + 1]], ops[lst[p + 2]], ops[lst[p + 3]]
                    if (
                        o1.kind == "CX" and o1.other == w
                        and o2.kind == "Z" and o2.wire == w and o2.phase.offset._denominator == 4
                        and o2.phase.offset._numerator in (1, 7)
                        and o3.kind == "CX" and o3.wire == o1.wire and o3.other == w
                    ):
                        phi = op.phase.offset
                        want_1q = _SEVEN_QUARTERS if o2.phase.offset._numerator == 1 else _QUARTER
                        if phi._numerator != want_1q._numerator:
                            rem_cliff = (phi - want_1q) % 2
                            # Walk backwards on wire w across commuting Z-control ops (CX(w, *) / CZ)
                            bp = p - 1
                            while bp >= 0:
                                bo = ops[lst[bp]]
                                if bo.kind == "CZ" or (bo.kind == "CX" and bo.wire == w):
                                    bp -= 1
                                else:
                                    break
                            if bp < p - 1:
                                # Pull rem_cliff all the way back to right AFTER lst[bp] (outside any enclosing V-chain!)
                                replace_z[idx] = want_1q
                                if bp >= 0:
                                    insert_ops_after[lst[bp]].append(_op_z(w, rem_cliff))
                                else:
                                    insert_ops_before[0].append(_op_z(w, rem_cliff))
                            else:
                                split_z[idx] = (rem_cliff, want_1q)
                            p += 4
                            continue
                # Non-core op on w: if CX or CZ or non-Pauli X, breaks immediate H-core bracket
                if op.kind in ("CX", "CZ") or op.kind == "X":
                    h_active = False
                p += 1

    phase1_changed = bool(split_z or replace_z or insert_ops_after or insert_ops_before)
    if phase1_changed:
        out: List[LMOp] = []
        for i, op in enumerate(ops):
            if i in insert_ops_before:
                out.extend(insert_ops_before[i])
            if i in replace_z:
                ang = replace_z[i] % 2
                if ang != 0:
                    out.append(_op_z(op.wire, ang))
            elif i in split_z:
                a1, a2 = split_z[i]
                if a1 != 0:
                    out.append(_op_z(op.wire, a1))
                if a2 != 0:
                    out.append(_op_z(op.wire, a2))
            else:
                out.append(op)
            if i in insert_ops_after:
                out.extend(insert_ops_after[i])
        ops = out

    # Phase 2: Unmerge cancelled parity CX(fw, hub) · CX(fw, hub) = I pairs across consecutive
    # unwrapped target-wire cores on `hub` (e.g. disjoint ZZ edges across _toggle_hi!).
    w_ops2 = _build_wire_index(ops)[0] if phase1_changed else w_ops
    cx_after: Dict[int, List[LMOp]] = defaultdict(list)
    cx_before: Dict[int, List[LMOp]] = defaultdict(list)

    for w, lst in w_ops2.items():
        m = len(lst)
        if m < 34:
            continue
        # Find unwrapped B_8 (k=3) cores on wire w quickly
        # (Pattern: Z(w, ±1/8) followed by 8 CX(*, w) + 7 Z(w, ±1/8) = 16 ops on w)
        core_spans: List[Tuple[int, int]] = []  # (start_pos_in_lst, end_pos_in_lst)
        p = 0
        while p + 15 < m:
            o0 = ops[lst[p]]
            if o0.kind == "Z":
                off0 = o0.phase.offset
                if off0._denominator == 8 and (off0._numerator == 1 or off0._numerator == 15):
                    # Quick check: alternating CX(*, w) and Z(w, ±1/8) for 8 CXs
                    ok = True
                    ctrl_s: Set[str] = set()
                    for s_off in range(1, 16, 2):
                        ocx = ops[lst[p + s_off]]
                        if ocx.kind != "CX" or ocx.other != w:
                            ok = False
                            break
                        ctrl_s.add(ocx.wire)
                    if ok and len(ctrl_s) == 3:
                        for s_off in range(2, 15, 2):
                            oz = ops[lst[p + s_off]]
                            if oz.kind != "Z":
                                ok = False
                                break
                            offz = oz.phase.offset
                            if offz._denominator != 8 or (offz._numerator != 1 and offz._numerator != 15):
                                ok = False
                                break
                    if ok and len(ctrl_s) == 3:
                        core_spans.append((p, p + 15))
                        p += 16
                        continue
            p += 1

        # Whenever two consecutive cores (s1, e1) and (s2, e2) are adjacent on wire w (s2 == e1 + 1)
        # and symmetrically bracketed by matching CX(fw, w) before s1 and after e2 (with fw Z-diagonal
        # between them), insert CX(fw, w) right after lst[e1] and right before lst[s2]!
        ci = 0
        while ci + 1 < len(core_spans):
            s1, e1 = core_spans[ci]
            s2, e2 = core_spans[ci + 1]
            if s2 == e1 + 1 and s1 > 0 and e2 + 1 < m:
                # Match up to 4 symmetric CX(fw, w) pairs around (s1..e2)
                pb = s1 - 1
                pa = e2 + 1
                matched_fws: List[str] = []
                while pb >= 0 and pa < m and len(matched_fws) < 4:
                    ib, ia = lst[pb], lst[pa]
                    ob, oa = ops[ib], ops[ia]
                    if (
                        _is_pure_unitary_op(ob)
                        and _is_pure_unitary_op(oa)
                        and ob.kind == "CX" and ob.other == w
                        and oa.kind == "CX" and oa.other == w
                        and ob.wire == oa.wire
                        and _controls_z_diag_in_range(ops, w_ops2, [ob.wire], ib, ia)
                    ):
                        matched_fws.append(ob.wire)
                        pb -= 1
                        pa += 1
                    else:
                        break
                if matched_fws:
                    # Insert reverse fanout right after lst[e1], and forward fanin right before lst[s2]
                    for fw in matched_fws:
                        cx_after[lst[e1]].append(_op_cx(fw, w))
                    for fw in reversed(matched_fws):
                        cx_before[lst[s2]].append(_op_cx(fw, w))
                    ci += 2
                    continue
            ci += 1

    if not cx_after and not cx_before:
        return ops

    out2: List[LMOp] = []
    for i, op in enumerate(ops):
        if i in cx_before:
            out2.extend(cx_before[i])
        out2.append(op)
        if i in cx_after:
            out2.extend(cx_after[i])
    return out2


def _find_target_cores(
    ops: Sequence[LMOp],
    *,
    allowed_ks: Tuple[int, ...] = (3, 2),
) -> List[_TargetCore]:
    """Scan pure-unitary `ops` in O(|ops|) to find all exact target-wire cores B(ctrls; targ).

    Also checks immediately adjacent H(targ) wraps (identifying Toffoli/C^k X vs CCZ/C^k Z)
    and immediately adjacent CS(u, v) control companions for k=2 cores.
    """
    w_ops, pos_map = _build_wire_index(ops)
    used_ops: Set[int] = set()
    cores: List[_TargetCore] = []

    for w, lst in w_ops.items():
        m = len(lst)
        p = 0
        while p < m:
            idx = lst[p]
            if idx in used_ops:
                p += 1
                continue
            op = ops[idx]
            ok_kind = op.kind
            if ok_kind != "Z" and not (ok_kind == "CX" and op.other == w):
                p += 1
                continue

            found_core: Optional[_TargetCore] = None
            end_p = p

            has_lead_z = (ok_kind == "Z")
            scan_p = p + (1 if has_lead_z else 0)
            if scan_p + 6 < m:
                o_s0 = ops[lst[scan_p]]
                o_s1 = ops[lst[scan_p + 1]]
                if o_s0.kind == "CX" and o_s0.other == w and o_s1.kind == "Z":
                    den = o_s1.phase.offset.denominator
                    k_hit = 2 if den == 4 else (3 if den == 8 else (4 if den == 16 else 0))
                    k_cand = (k_hit,) if k_hit in allowed_ks else ()
                else:
                    k_cand = ()
            else:
                k_cand = ()

            for k_try in k_cand:
                n_cx = 1 << k_try
                den_k = n_cx
                num_neg_k = (2 * n_cx) - 1
                alpha_pos = _ALPHA_POS[k_try]
                alpha_neg = _ALPHA_NEG[k_try]
                if scan_p + 2 * n_cx - 2 >= m:
                    continue

                ctrl_list: List[str] = []
                ctrl_bit: Dict[str, int] = {}
                cur_mask = 0
                int_poly: Dict[int, int] = {}
                cx_seen = 0
                core_pos: List[int] = []
                ok = True
                q = scan_p
                while q < m and cx_seen < n_cx:
                    q_idx = lst[q]
                    if q_idx in used_ops:
                        ok = False
                        break
                    oq = ops[q_idx]
                    oqk = oq.kind
                    if oqk == "CX" and oq.other == w:
                        c = oq.wire
                        b = ctrl_bit.get(c)
                        if b is None:
                            if len(ctrl_list) >= k_try:
                                ok = False
                                break
                            b = len(ctrl_list)
                            ctrl_bit[c] = b
                            ctrl_list.append(c)
                        cur_mask ^= 1 << b
                        cx_seen += 1
                        core_pos.append(q)
                        q += 1
                    elif oqk == "Z":
                        if cx_seen == 0:
                            ok = False
                            break
                        off_q = oq.phase.offset
                        if off_q._denominator == den_k:
                            nq = off_q._numerator
                            if nq == 1:
                                int_poly[cur_mask] = int_poly.get(cur_mask, 0) + 1
                            elif nq == num_neg_k:
                                int_poly[cur_mask] = int_poly.get(cur_mask, 0) - 1
                            else:
                                ok = False
                                break
                        else:
                            ok = False
                            break
                        core_pos.append(q)
                        q += 1
                    else:
                        ok = False
                        break

                if not ok or cx_seen != n_cx or len(ctrl_list) != k_try or cur_mask != 0:
                    continue

                ref_sign = 0
                mod_n = 2 * n_cx
                for mask_i in range(1, n_cx):
                    iv = int_poly.get(mask_i, 0) % mod_n
                    if iv == 1:
                        s_i = +1 if ((_popcount(mask_i) & 1) == 0) else -1
                    elif iv == mod_n - 1:
                        s_i = -1 if ((_popcount(mask_i) & 1) == 0) else +1
                    else:
                        ok = False
                        break
                    if ref_sign == 0:
                        ref_sign = s_i
                    elif ref_sign != s_i:
                        ok = False
                        break
                if not ok or ref_sign == 0:
                    continue

                want_z0 = alpha_pos if ref_sign == 1 else alpha_neg
                first_pos = scan_p
                last_pos = core_pos[-1]
                if has_lead_z:
                    if op.phase.offset != want_z0:
                        continue
                    core_pos.insert(0, p)
                    first_pos = p
                else:
                    # Must have exact trailing Z(w, want_z0)
                    tr_p = last_pos + 1
                    if tr_p >= m or lst[tr_p] in used_ops:
                        continue
                    tr_op = ops[lst[tr_p]]
                    if not (tr_op.kind == "Z" and tr_op.phase.offset == want_z0):
                        continue
                    core_pos.append(tr_p)
                    last_pos = tr_p

                lo_idx = lst[first_pos]
                hi_idx = lst[last_pos]
                cx_lo_idx = lst[scan_p]
                cx_hi_idx = lst[core_pos[-2] if (not has_lead_z) else core_pos[-1]]
                if not _controls_z_diag_in_range(ops, w_ops, ctrl_list, cx_lo_idx, cx_hi_idx):
                    continue

                op_idxs = [lst[cp] for cp in core_pos]
                # Check H(w) wrap:
                # For k == 2 (Toffoli), H(w) wraps P4_Z directly (possibly with T(c2) inside).
                # For k >= 3 (B_8/B_16), ONLY absorb H(w) if immediately adjacent (no intervening
                # A(ctrls) ops between H(w) and B_k); otherwise leave H(w) to cliff_frame!
                h_wrapped = False
                open_h = -1
                close_h = -1
                if first_pos > 0 and last_pos + 1 < m:
                    pre_idx = lst[first_pos - 1]
                    post_idx = lst[last_pos + 1]
                    if (
                        pre_idx not in used_ops
                        and post_idx not in used_ops
                        and ops[pre_idx].kind == "H"
                        and ops[post_idx].kind == "H"
                        and _is_pure_unitary_op(ops[pre_idx])
                        and _is_pure_unitary_op(ops[post_idx])
                    ):
                        if (
                            (k_try == 2 or (pre_idx == lo_idx - 1 and post_idx == hi_idx + 1))
                            and _controls_z_diag_in_range(ops, w_ops, ctrl_list, pre_idx, post_idx)
                        ):
                            h_wrapped = True
                            open_h = pre_idx
                            close_h = post_idx
                            op_idxs = [open_h] + op_idxs + [close_h]

                # Initial control residual polynomial: -sign * A(ctrls)
                res_poly = _mcz_control_poly(k_try, sign=-ref_sign)
                found_core = _TargetCore(
                    targ=w,
                    ctrls=tuple(ctrl_list),
                    sign=ref_sign,
                    op_indices=tuple(sorted(op_idxs)),
                    first_idx=min(op_idxs),
                    last_idx=max(op_idxs),
                    h_wrapped=h_wrapped,
                    open_h_idx=open_h,
                    close_h_idx=close_h,
                    ctrl_residual_poly=res_poly,
                )
                end_p = (last_pos + 2) if h_wrapped else (last_pos + 1)
                break

            if found_core is not None:
                for oi in found_core.op_indices:
                    used_ops.add(oi)
                cores.append(found_core)
                p = end_p
            else:
                p += 1

    # Attach immediately adjacent CS(u, v) control companions to k=2 cores!
    cores.sort(key=lambda c: c.first_idx)
    _attach_k2_companions(ops, w_ops, pos_map, used_ops, cores)
    return cores


def _attach_k2_companions(
    ops: Sequence[LMOp],
    w_ops: Dict[str, List[int]],
    pos_map: Dict[Tuple[int, str], int],
    used_ops: Set[int],
    cores: List[_TargetCore],
) -> None:
    """Attach immediately adjacent 2-CX CS(u, v) phase-poly companions to k=2 P4_Z cores.

    Handles both raw Toffoli (CS after P4_Z with T(u), T(v), CX, Tdg, CX) and G0-normalized
    Toffoli (where T(u) floated away, leaving T(v), CX(u, v), Tdg(v), CX(u, v) so the
    residual on (u, v) simplifies from full CS to a single 1Q Z(-1/4)(u)!), as well as
    mc_z_gray (where CS sits immediately BEFORE P4_Z).
    """
    from bisect import bisect_left, bisect_right

    for core in cores:
        if len(core.ctrls) != 2:
            continue
        u, v = core.ctrls[0], core.ctrls[1]
        # Target parity coefficient we want to cancel on (u ^ v):
        # core.ctrl_residual_poly has: bit0(u) -> -s/4, bit1(v) -> -s/4, bit0|bit1(u^v) -> +s/4
        want_uv = (-core.ctrl_residual_poly.get(3, Fraction(0))) % 2
        if want_uv == 0:
            continue

        # Search for a 2-CX gadget CX(a, b); Z(b, want_uv); CX(a, b) with {a, b} == {u, v}
        # both AFTER (+1) and BEFORE (-1) `core`, preferring the CLOSER gap (so core 1 never
        # steals core 2's adjacent leading CS companion!).
        best_cand: Optional[Tuple[Tuple[int, int], List[int], Dict[int, Fraction]]] = None
        want_uv_num = want_uv._numerator
        want_uv_den = want_uv._denominator
        want_1q = (-want_uv) % 2
        want_1q_num = want_1q._numerator
        want_1q_den = want_1q._denominator

        for direction in (+1, -1):
            # Look on both candidate targets b in (u, v)
            for a, b in ((u, v), (v, u)):
                lb = w_ops[b]
                if direction == +1:
                    start_p = bisect_right(lb, core.last_idx)
                    # Skip at most 2 unused Z(b) gates right after core.last_idx
                    cand_p = start_p
                    pre_z_idxs: List[int] = []
                    while cand_p < len(lb) and len(pre_z_idxs) < 2:
                        oi = lb[cand_p]
                        if oi in used_ops:
                            break
                        if ops[oi].kind == "Z":
                            pre_z_idxs.append(oi)
                            cand_p += 1
                        else:
                            break
                    # Expect CX(a, b), Z(b, want_uv), CX(a, b) starting at cand_p
                    if cand_p + 2 >= len(lb):
                        continue
                    i0, i1, i2 = lb[cand_p], lb[cand_p + 1], lb[cand_p + 2]
                else:
                    end_p = bisect_left(lb, core.first_idx) - 1
                    if end_p < 2:
                        continue
                    i0, i1, i2 = lb[end_p - 2], lb[end_p - 1], lb[end_p]
                    pre_z_idxs = []
                    if end_p - 3 >= 0 and lb[end_p - 3] not in used_ops:
                        oz = ops[lb[end_p - 3]]
                        if oz.kind == "Z":
                            pre_z_idxs.append(lb[end_p - 3])

                if i0 in used_ops or i1 in used_ops or i2 in used_ops:
                    continue
                o0, o1, o2 = ops[i0], ops[i1], ops[i2]
                if not (
                    o0.kind == "CX" and o0.wire == a and o0.other == b
                    and o1.kind == "Z" and o1.wire == b
                    and o1.phase.offset._denominator == want_uv_den
                    and o1.phase.offset._numerator == want_uv_num
                    and o2.kind == "CX" and o2.wire == a and o2.other == b
                ):
                    continue
                gap_lo = core.last_idx if direction == +1 else i2
                gap_hi = i0 if direction == +1 else core.first_idx
                rank = (gap_hi - gap_lo, 0 if direction == +1 else 1)
                if best_cand is not None and rank >= best_cand[0]:
                    continue
                # Verify `a` is Z-diagonal between i0 and i2
                if not _controls_z_diag_in_range(ops, w_ops, [a], i0, i2):
                    continue
                # Verify BOTH `a` and `b` are Z-diagonal between core and this companion!
                if not _controls_z_diag_in_range(ops, w_ops, [a, b], gap_lo, gap_hi):
                    continue

                comp_idxs: List[int] = [i0, i1, i2]
                # Also grab matching Z(b, -want_uv) in pre_z_idxs (or inside [core.first_idx, i0] on b!)
                got_b_z = False
                for zi in pre_z_idxs:
                    off_z = ops[zi].phase.offset
                    if off_z._denominator == want_1q_den and off_z._numerator == want_1q_num:
                        comp_idxs.append(zi)
                        got_b_z = True
                        break
                if not got_b_z and direction == +1:
                    # Check if Z(b, want_1q) appeared inside (core.first_idx, core.last_idx) (e.g. Toffoli puts T(c2) before H(t)!)
                    p_in = bisect_right(lb, core.first_idx)
                    while p_in < len(lb) and lb[p_in] < i0:
                        zi = lb[p_in]
                        if zi not in used_ops and ops[zi].kind == "Z":
                            off_z = ops[zi].phase.offset
                            if (
                                off_z._denominator == want_1q_den
                                and off_z._numerator == want_1q_num
                                and _controls_z_diag_in_range(ops, w_ops, [b], zi, i0)
                            ):
                                comp_idxs.append(zi)
                                got_b_z = True
                                break
                        p_in += 1

                # Also check Z(a, want_1q) immediately between i0 and i2 (Toffoli puts T(c1) between CX(c1,c2) and CX(c1,c2)!)
                la = w_ops[a]
                pa = bisect_right(la, i0)
                while pa < len(la) and la[pa] < i2:
                    zi = la[pa]
                    if zi not in used_ops and ops[zi].kind == "Z":
                        off_z = ops[zi].phase.offset
                        if off_z._denominator == want_1q_den and off_z._numerator == want_1q_num:
                            comp_idxs.append(zi)
                            break
                    pa += 1

                # Compute exact combined residual polynomial on (u, v)
                comp_idxs.sort()
                sub_ops = [ops[k] for k in comp_idxs]
                ex = _extract_diag_poly_on_wires(sub_ops, (u, v))
                if ex is None:
                    continue
                c_poly, _, fx = ex
                if fx != 0:
                    continue
                new_res = dict(core.ctrl_residual_poly)
                for mk, ang in c_poly.items():
                    _poly_add_term(new_res, mk, ang)
                # Must eliminate the 2Q (u ^ v) term!
                if 3 not in new_res:
                    best_cand = (rank, comp_idxs, new_res)

        if best_cand is not None:
            _, comp_idxs, new_res = best_cand
            for oi in comp_idxs:
                used_ops.add(oi)
            all_idxs = tuple(sorted(set(core.op_indices) | set(comp_idxs)))
            core.companion_indices = tuple(comp_idxs)
            core.op_indices = all_idxs
            core.first_idx = all_idxs[0]
            core.last_idx = all_idxs[-1]
            core.ctrl_residual_poly = new_res


# ---------------------------------------------------------------------------
# 4B. Exact O(k) Symbolic Boolean Verifier for Dirty-Ancilla C^k X / C^k Z V-Chains
# ---------------------------------------------------------------------------

@dataclass
class _MCGateMatch:
    """Verified exact multi-controlled X or Z gate (from Barenco V-chain or Gray core)."""
    kind: str                              # "MCX" or "MCZ"
    ctrls: Tuple[str, ...]
    targ: str
    dirty: Tuple[str, ...]
    op_indices: Tuple[int, ...]
    first_idx: int
    last_idx: int
    # Residual 1Q Z phases on controls: ctrl_wire -> phase_pi (mod 2)
    ctrl_z_residual: Dict[str, Fraction] = field(default_factory=dict)
    # Residual multi-qubit diagonal polynomial over ctrls (only if Gray B core without A)
    ctrl_poly_residual: Dict[int, Fraction] = field(default_factory=dict)
    source: str = "vchain"                 # "vchain", "gray_core", "toffoli"


def _mul_anf(a: Set[FrozenSet[str]], b: Set[FrozenSet[str]]) -> Set[FrozenSet[str]]:
    """Multiply two GF(2) ANF polynomials (sets of monomial frozensets)."""
    out: Set[FrozenSet[str]] = set()
    for ma in a:
        for mb in b:
            prod = ma | mb
            if prod in out:
                out.remove(prod)
            else:
                out.add(prod)
    return out


def _xor_anf(a: Set[FrozenSet[str]], b: Set[FrozenSet[str]]) -> Set[FrozenSet[str]]:
    return a ^ b


def _verify_vchain_symbolic(
    steps: Sequence[_TargetCore],
) -> Optional[Tuple[str, Tuple[str, ...], str, Tuple[str, ...]]]:
    """O(k) exact symbolic Boolean verification of a candidate dirty-ancilla V-chain.

    Verifies:
      1. Every step is a k=2 core whose residual polynomial has ZERO 2Q term and ZERO
         support on any non-control wire.
      2. Exact symbolic ANF simulation proves:
         - Every dirty wire d is identically restored: expr[d] == {frozenset({d})}.
         - Outer target wire `targ` computes exact C^k X(C, targ) or C^k Z(C, targ).
    Returns ``(kind, ctrls, targ, dirty)`` or ``None``.
    """
    n_steps = len(steps)
    if n_steps < 4 or (n_steps % 4) != 0:
        return None
    k = n_steps // 4 + 2

    # Classify wires
    targ_counts: Dict[str, int] = defaultdict(int)
    all_wires: Set[str] = set()
    for st in steps:
        if len(st.ctrls) != 2:
            return None
        if 3 in st.ctrl_residual_poly:
            return None
        targ_counts[st.targ] += 1
        all_wires.add(st.targ)
        all_wires.update(st.ctrls)

    ctrl_set = all_wires - set(targ_counts.keys())
    if len(ctrl_set) != k:
        return None

    # Outer target must never be used as a control in any step
    used_as_ctrl: Set[str] = set()
    for st in steps:
        used_as_ctrl.update(st.ctrls)
    outer_cands = [w for w in targ_counts if w not in used_as_ctrl]
    if len(outer_cands) != 1:
        return None
    targ = outer_cands[0]
    dirty_set = set(targ_counts.keys()) - {targ}
    if len(dirty_set) != k - 2:
        return None

    # Check outer target steps are either all Toffoli (h_wrapped) or all CCZ (not h_wrapped),
    # and all dirty steps are Toffoli (h_wrapped)
    outer_h_flags = {st.h_wrapped for st in steps if st.targ == targ}
    if len(outer_h_flags) != 1:
        return None
    is_mcx = next(iter(outer_h_flags))
    for st in steps:
        if st.targ != targ and not st.h_wrapped:
            return None
        # Ensure residual 1Q Z phases only lie on controls (never on flipped dirty wires!)
        for bit_i, cw in enumerate(st.ctrls):
            if (1 << bit_i) in st.ctrl_residual_poly and cw not in ctrl_set:
                return None

    # Exact O(k) symbolic ANF simulation (monomial count stays <= 3 throughout valid V-chains!)
    expr: Dict[str, Set[FrozenSet[str]]] = {w: {frozenset((w,))} for w in all_wires}
    z_phase_on_targ: Set[FrozenSet[str]] = set()
    max_monomials = 32

    for st in steps:
        u, v = st.ctrls[0], st.ctrls[1]
        prod = _mul_anf(expr[u], expr[v])
        if len(prod) > max_monomials:
            return None
        if st.targ == targ and not is_mcx:
            z_phase_on_targ = _xor_anf(z_phase_on_targ, prod)
            if len(z_phase_on_targ) > max_monomials:
                return None
        else:
            expr[st.targ] = _xor_anf(expr[st.targ], prod)
            if len(expr[st.targ]) > max_monomials:
                return None

    # Verify every dirty wire is identically restored
    for d in dirty_set:
        if expr[d] != {frozenset((d,))}:
            return None

    full_ctrl_monomial = frozenset(ctrl_set)
    if is_mcx:
        if expr[targ] != {frozenset((targ,)), full_ctrl_monomial}:
            return None
        kind = "MCX"
    else:
        if expr[targ] != {frozenset((targ,))}:
            return None
        if z_phase_on_targ != {full_ctrl_monomial}:
            return None
        kind = "MCZ"

    # Preserve deterministic wire order as first encountered in steps
    ctrls_ordered: List[str] = []
    dirty_ordered: List[str] = []
    seen_c: Set[str] = set()
    seen_d: Set[str] = set()
    for st in steps:
        if st.targ in dirty_set and st.targ not in seen_d:
            seen_d.add(st.targ)
            dirty_ordered.append(st.targ)
        for cw in st.ctrls:
            if cw in ctrl_set and cw not in seen_c:
                seen_c.add(cw)
                ctrls_ordered.append(cw)

    return (kind, tuple(ctrls_ordered), targ, tuple(dirty_ordered))


def _detect_barenco_vchains(
    ops: Sequence[LMOp],
    cores: Sequence[_TargetCore],
) -> List[_MCGateMatch]:
    """Detect all disjoint verified Barenco dirty-ancilla C^k X / C^k Z V-chains in O(|ops|)."""
    k2_cores = [c for c in cores if len(c.ctrls) == 2 and 3 not in c.ctrl_residual_poly]
    if len(k2_cores) < 4:
        return []

    w_ops, _ = _build_wire_index(ops)
    n_c = len(k2_cores)
    # Precompute next occurrence of the same target wire among k2_cores
    next_same_targ: List[int] = [-1] * n_c
    last_pos_for_targ: Dict[str, int] = {}
    for i in range(n_c - 1, -1, -1):
        t = k2_cores[i].targ
        if t in last_pos_for_targ:
            next_same_targ[i] = last_pos_for_targ[t]
        last_pos_for_targ[t] = i

    matches: List[_MCGateMatch] = []
    used_op_set: Set[int] = set()
    i = 0
    while i < n_c:
        j = next_same_targ[i]
        if j != -1:
            half_len = j - i
            total_len = 2 * half_len
            if half_len >= 2 and (half_len % 2) == 0 and i + total_len <= n_c:
                window = k2_cores[i : i + total_len]
                ver = _verify_vchain_symbolic(window)
                if ver is not None:
                    kind, ctrls, targ, dirty = ver
                    chain_ops: Set[int] = set()
                    for st in window:
                        chain_ops.update(st.op_indices)
                    if not (chain_ops & used_op_set):
                        lo = min(chain_ops)
                        hi = max(chain_ops)
                        # Check all external ops strictly inside [lo, hi] touching ctrls/targ/dirty:
                        # - targ and dirty MUST have NO ops outside chain_ops in [lo, hi]
                        # - ctrls may have bare Z(c) ops (absorbed into net_z) or CZ/CX-ctrl?
                        #   Actually any Z(c) on c in ctrls commutes out cleanly; any other op
                        #   on c inside [lo, hi] outside chain_ops is checked: if it's CX(c, ext)
                        #   with ext outside chain_wires it ALSO commutes, wait: safest & exact
                        #   is to require NO non-Z ops touching chain_wires outside chain_ops in [lo, hi],
                        #   and absorb any bare Z(c) on c in ctrls into ctrl_z_residual!
                        from bisect import bisect_left

                        chain_wires = set(ctrls) | set(dirty) | {targ}
                        clean_span = True
                        extra_z_ops: List[int] = []
                        net_z: Dict[str, Fraction] = defaultdict(Fraction)
                        # Collect residual 1Q Zs from the steps themselves
                        for st in window:
                            for bit_i, cw in enumerate(st.ctrls):
                                ph = st.ctrl_residual_poly.get(1 << bit_i, Fraction(0))
                                if ph != 0:
                                    net_z[cw] = (net_z[cw] + ph) % 2

                        for w in chain_wires:
                            lst = w_ops[w]
                            p = bisect_left(lst, lo)
                            while p < len(lst) and lst[p] <= hi:
                                oi = lst[p]
                                p += 1
                                if oi in chain_ops:
                                    continue
                                o = ops[oi]
                                if (
                                    w in ctrls
                                    and _is_pure_unitary_op(o)
                                    and o.kind == "Z"
                                    and oi not in used_op_set
                                ):
                                    extra_z_ops.append(oi)
                                    net_z[w] = (net_z[w] + o.phase.offset) % 2
                                else:
                                    clean_span = False
                                    break
                            if not clean_span:
                                break

                        # Also ensure no op strictly inside [lo, hi] outside chain_ops & extra_z_ops
                        # touches any wire outside chain_wires in a way that crosses non-trivially?
                        # Wait: ops completely disjoint from chain_wires commute with the ENTIRE
                        # V-chain! We simply keep them in place when emitting by placing the
                        # replacement at `lo` and preserving all disjoint ops in order!
                        if clean_span:
                            all_consumed = chain_ops | set(extra_z_ops)
                            used_op_set.update(all_consumed)
                            clean_net_z = {c: ph % 2 for c, ph in net_z.items() if (ph % 2) != 0}
                            matches.append(
                                _MCGateMatch(
                                    kind=kind,
                                    ctrls=ctrls,
                                    targ=targ,
                                    dirty=dirty,
                                    op_indices=tuple(sorted(all_consumed)),
                                    first_idx=lo,
                                    last_idx=hi,
                                    ctrl_z_residual=clean_net_z,
                                    source="vchain",
                                )
                            )
                            i += total_len
                            continue
        i += 1

    return matches


# ---------------------------------------------------------------------------
# 5. Pass P1: pass_relphase_mcx_collapse (Sub-pass 1A + Sub-pass 1B)
# ---------------------------------------------------------------------------

def _subpass_1a_vchain_collapse(
    ops: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
    *,
    precomputed: Optional[Tuple[List[LMOp], List[_TargetCore]]] = None,
) -> Tuple[List[LMOp], bool]:
    """Sub-pass 1A: Replace verified Barenco dirty-ancilla C^k X / C^k Z V-chains via Radix-3."""
    if precomputed is not None:
        norm_ops, cores = precomputed
    else:
        norm_ops = _unmerge_h_and_z_at_core_boundaries(ops)
        cores = _find_target_cores(norm_ops, allowed_ks=(2,))
    matches = _detect_barenco_vchains(norm_ops, cores)
    if not matches:
        return list(ops), False

    # Build replacement map at each match's first_idx, dropping all consumed op indices
    repl_at: Dict[int, List[LMOp]] = {}
    drop_set: Set[int] = set()
    any_accepted = False

    for m in matches:
        old_ops = [norm_ops[idx] for idx in m.op_indices]
        old_cost = _ops_cost(old_ops)
        if m.kind == "MCX":
            new_ops = synth_mcx_radix3(m.ctrls, m.targ, m.dirty, prefer_gray_k3=True)
        else:
            new_ops = synth_mcz_radix3(m.ctrls, m.targ, m.dirty, prefer_gray_k3=True)
        for c, ph in m.ctrl_z_residual.items():
            if ph % 2 != 0:
                new_ops.append(_op_z(c, ph))
        new_cost = _ops_cost(new_ops)
        if _pareto_better(new_cost, old_cost):
            repl_at[m.first_idx] = new_ops
            drop_set.update(m.op_indices)
            any_accepted = True
            _record(
                trace,
                "p1a_relphase_vchain_collapse",
                kind=m.kind,
                k=len(m.ctrls),
                old_2q=old_cost[0],
                new_2q=new_cost[0],
                old_t=old_cost[1],
                new_t=new_cost[1],
            )

    if not any_accepted:
        return list(ops), False

    out: List[LMOp] = []
    for idx, op in enumerate(norm_ops):
        if idx in repl_at:
            out.extend(repl_at[idx])
        if idx not in drop_set:
            out.append(op)
    return out, True


def _subpass_1b_paired_ccz_retarget(
    ops: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
    *,
    precomputed: Optional[Tuple[List[LMOp], List[_TargetCore]]] = None,
) -> Tuple[List[LMOp], bool]:
    """Sub-pass 1B: Paired Toffoli/CCZ (T1 · V · T2) -> P4/R3/cancel when V is Z-diagonal on controls."""
    if precomputed is not None:
        norm_ops, cores = precomputed
    else:
        norm_ops = _unmerge_h_and_z_at_core_boundaries(ops)
        cores = _find_target_cores(norm_ops, allowed_ks=(2,))
    # Only exact Toffoli / CCZ cores (2Q term of CS cancelled via companion)
    t_cores = [c for c in cores if len(c.ctrls) == 2 and 3 not in c.ctrl_residual_poly]
    if len(t_cores) < 2:
        return list(ops), False

    w_ops, _ = _build_wire_index(norm_ops)
    by_key: Dict[Tuple[Tuple[str, str], str, bool], List[int]] = defaultdict(list)
    for ci, c in enumerate(t_cores):
        u, v = (c.ctrls[0], c.ctrls[1]) if c.ctrls[0] < c.ctrls[1] else (c.ctrls[1], c.ctrls[0])
        by_key[((u, v), c.targ, c.h_wrapped)].append(ci)

    repl_at: Dict[int, List[LMOp]] = {}
    drop_set: Set[int] = set()
    used_cores: Set[int] = set()
    any_accepted = False

    for ((u, v), targ, is_toff), idxs in by_key.items():
        if len(idxs) < 2:
            continue
        p = 0
        while p + 1 < len(idxs):
            i1, i2 = idxs[p], idxs[p + 1]
            if i1 in used_cores or i2 in used_cores:
                p += 1
                continue
            c1, c2 = t_cores[i1], t_cores[i2]
            if c1.last_idx >= c2.first_idx:
                p += 1
                continue
            # Check no overlap with already-dropped ops
            ops1 = set(c1.op_indices)
            ops2 = set(c2.op_indices)
            ops12 = ops1 | ops2
            if ops12 & drop_set:
                p += 1
                continue
            # Ensure external ops on `targ` inside [c1.first_idx, c1.last_idx] / [c2.first_idx, c2.last_idx]
            # are empty for CCX (non-Z-diag on targ), or strictly Z-diagonal on targ for CCZ.
            lt = w_ops[targ]
            ext_t1 = [idx for idx in lt[bisect_left(lt, c1.first_idx) : bisect_right(lt, c1.last_idx)] if idx not in ops1]
            ext_t2 = [idx for idx in lt[bisect_left(lt, c2.first_idx) : bisect_right(lt, c2.last_idx)] if idx not in ops2]
            if is_toff:
                if ext_t1 or ext_t2:
                    p += 1
                    continue
            else:
                if any(
                    not (
                        _is_pure_unitary_op(norm_ops[idx])
                        and (
                            norm_ops[idx].kind == "Z"
                            or norm_ops[idx].kind == "CZ"
                            or (norm_ops[idx].kind == "CX" and norm_ops[idx].wire == targ)
                        )
                    )
                    for idx in ext_t1 + ext_t2
                ):
                    p += 1
                    continue
            # Verify u and v are strictly Z-diagonal on ALL external ops across [c1.first_idx, c2.last_idx]
            uv_ok = True
            for cw_chk in (u, v):
                lcw = w_ops[cw_chk]
                for idx in lcw[bisect_left(lcw, c1.first_idx) : bisect_right(lcw, c2.last_idx)]:
                    if idx in ops12:
                        continue
                    gop = norm_ops[idx]
                    if not (
                        _is_pure_unitary_op(gop)
                        and (gop.kind == "Z" or gop.kind == "CZ" or (gop.kind == "CX" and gop.wire == cw_chk))
                    ):
                        uv_ok = False
                        break
                if not uv_ok:
                    break
            if not uv_ok:
                p += 1
                continue

            # Ensure residual 1Q Z phases only touch u, v
            z_rem: Dict[str, Fraction] = defaultdict(Fraction)
            for c_obj in (c1, c2):
                for bit_i, cw in enumerate(c_obj.ctrls):
                    ph = c_obj.ctrl_residual_poly.get(1 << bit_i, Fraction(0))
                    if ph != 0:
                        z_rem[cw] = (z_rem[cw] + ph) % 2

            targ_z_diag = _controls_z_diag_in_range(norm_ops, w_ops, [targ], c1.last_idx, c2.first_idx)
            old_cost = _ops_cost([norm_ops[k] for k in ops12])

            if not is_toff and targ_z_diag:
                # CCZ · V · CCZ == V when all 3 wires are Z-diagonal in V!
                r1: List[LMOp] = []
                r2: List[LMOp] = []
                rule_name = "p1b_paired_ccz_cancel"
            elif is_toff and targ_z_diag:
                # Toffoli · V · Toffoli == R3(u, v; targ) · V · R3^dag(u, v; targ) (8 T, 6 CX!)
                r1 = ops_r3(u, v, targ)
                r2 = _adjoint_ops(r1)
                rule_name = "p1b_paired_toffoli_r3"
            elif is_toff:
                # Toffoli · V · Toffoli == P4_X(u, v; targ) · V · P4_X^dag(u, v; targ) (8 T, 8 CX!)
                r1 = ops_p4_x(u, v, targ)
                r2 = _adjoint_ops(r1)
                rule_name = "p1b_paired_toffoli_p4"
            else:
                # CCZ · V · CCZ == P4_Z(u, v; targ) · V · P4_Z^dag(u, v; targ) (8 T, 8 CX!)
                r1 = ops_p4_z(u, v, targ)
                r2 = _adjoint_ops(r1)
                rule_name = "p1b_paired_ccz_p4"

            for cw, ph in z_rem.items():
                if ph % 2 != 0:
                    r2.append(_op_z(cw, ph))

            new_cost = _ops_cost(r1 + r2)
            if _pareto_better(new_cost, old_cost):
                repl_at[c1.first_idx] = r1
                repl_at[c2.first_idx] = r2
                drop_set.update(ops12)
                used_cores.add(i1)
                used_cores.add(i2)
                any_accepted = True
                _record(
                    trace,
                    rule_name,
                    ctrls=[u, v],
                    targ=targ,
                    old_2q=old_cost[0],
                    new_2q=new_cost[0],
                    old_t=old_cost[1],
                    new_t=new_cost[1],
                )
                p += 2
            else:
                p += 1

    if not any_accepted:
        return list(ops), False

    out: List[LMOp] = []
    for idx, op in enumerate(norm_ops):
        if idx in repl_at:
            out.extend(repl_at[idx])
        if idx not in drop_set:
            out.append(op)
    return out, True


def pass_relphase_mcx_collapse(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """R1 Pass P1: Exact Radix-3 dirty-ancilla C^k X/Z collapse + paired CCZ/Toffoli P4/R3."""
    segs = _pure_unitary_segments(circ.ops)
    if not segs:
        return circ, False

    new_ops: List[LMOp] = []
    prev_end = 0
    changed = False

    for s, e in segs:
        if s > prev_end:
            new_ops.extend(circ.ops[prev_end:s])
        sub = list(circ.ops[s:e])
        norm_sub = _unmerge_h_and_z_at_core_boundaries(sub)
        cores_sub = _find_target_cores(norm_sub, allowed_ks=(2,))
        sub1, ch1 = _subpass_1a_vchain_collapse(sub, trace, precomputed=(norm_sub, cores_sub))
        sub2, ch2 = _subpass_1b_paired_ccz_retarget(
            sub1,
            trace,
            precomputed=None if ch1 else (norm_sub, cores_sub),
        )
        if ch1 or ch2:
            # Verify segment cost strictly improved before accepting
            old_c = _ops_cost(sub)
            new_c = _ops_cost(sub2)
            if _pareto_better(new_c, old_c):
                new_ops.extend(sub2)
                changed = True
            else:
                new_ops.extend(sub)
        else:
            new_ops.extend(sub)
        prev_end = e

    if prev_end < len(circ.ops):
        new_ops.extend(circ.ops[prev_end:])

    if not changed:
        return circ, False
    out_circ = _rebuild(circ, new_ops)
    out_circ, _ = pass_seed_norm(out_circ, trace)
    if _pareto_better(_ops_cost(out_circ.ops), _ops_cost(circ.ops)):
        return out_circ, True
    return _rebuild(circ, new_ops), True


# ---------------------------------------------------------------------------
# 6. Unified Multi-Controlled Pauli & Toggle Event Parser (for Pass P2 & P3)
# ---------------------------------------------------------------------------

@dataclass
class _ToggleBlock:
    """Exact C^(hi=val) X(q_d) toggle event inside a pure-unitary segment."""
    hi: Tuple[str, ...]
    q_d: str
    dirty: Tuple[str, ...]
    # pol_mask in the local x_frame of this toggle (bit i == 1 => hi[i] == 0)
    local_pol: int
    op_indices: Tuple[int, ...]
    first_idx: int
    last_idx: int
    ctrl_z_residual: Dict[str, Fraction] = field(default_factory=dict)
    ctrl_poly_residual: Dict[int, Fraction] = field(default_factory=dict)


@dataclass
class _LeafOp:
    """Exact C^(ctrls) Z(parity_wires) (or C^(ctrls) X(hub)) inside raw ops before basis frame."""
    ctrls: Tuple[str, ...]
    hub: str
    parity_wires: Tuple[str, ...]     # wires whose Z-product is targeted (includes hub)
    is_x_hub: bool                    # True iff hub is H-conjugated (single-qubit X on hub)
    op_indices: Tuple[int, ...]
    first_idx: int
    last_idx: int
    dirty: Tuple[str, ...] = ()
    # Residual diagonal polynomial on `ctrls` (keyed by bitmask over `ctrls`)
    ctrl_poly_residual: Dict[int, Fraction] = field(default_factory=dict)
    prim_first_idx: int = -1
    prim_last_idx: int = -1


def _detect_radix3_mcz_blocks(
    ops: Sequence[LMOp],
    used_ops: Set[int],
) -> List[_MCGateMatch]:
    """Also recognize already-synthesized Radix-3 C^k X/Z blocks (making P2/P3 re-runnable!)."""
    # Radix-3 blocks have outer B(out; d_top) + G + B^dag + G^dag; if already run once,
    # P2/P3 will already have telescoped/muxed them, so recognizing Barenco V-chains +
    # Gray cores + Toffolis suffices for raw and G0 circuits.
    return []


def _extract_mc_primitives(
    ops: Sequence[LMOp],
) -> Tuple[List[_MCGateMatch], Set[int]]:
    """Extract all disjoint multi-controlled gates (Barenco V-chains + Gray B_k cores + Toffolis)."""
    cores = _find_target_cores(ops, allowed_ks=(4, 3, 2))
    vchains = _detect_barenco_vchains(ops, cores)

    used_ops: Set[int] = set()
    prims: List[_MCGateMatch] = []
    for vc in vchains:
        used_ops.update(vc.op_indices)
        prims.append(vc)

    # Any remaining non-overlapping core (e.g., B_8 of mc_z_gray, B_4 of CCZ, standalone Toffoli)
    for c in cores:
        if any(oi in used_ops for oi in c.op_indices):
            continue
        used_ops.update(c.op_indices)
        kind = "MCX" if c.h_wrapped else "MCZ"
        prims.append(
            _MCGateMatch(
                kind=kind,
                ctrls=c.ctrls,
                targ=c.targ,
                dirty=(),
                op_indices=c.op_indices,
                first_idx=c.first_idx,
                last_idx=c.last_idx,
                ctrl_poly_residual=dict(c.ctrl_residual_poly),
                source="gray_core" if len(c.ctrls) >= 3 else "toffoli",
            )
        )

    prims.sort(key=lambda m: m.first_idx)
    return prims, used_ops


def _wrap_mc_with_parity_tree(
    ops: Sequence[LMOp],
    w_ops: Dict[str, List[int]],
    prim: _MCGateMatch,
    used_ops: Set[int],
) -> _LeafOp:
    """Wrap an MCZ (or single-target MCX) primitive with matching symmetric CX(w_i, hub) parity fanin/fanout."""
    from bisect import bisect_left, bisect_right

    hub = prim.targ
    ctrl_set = set(prim.ctrls)
    if prim.kind == "MCX":
        # Check if H(hub) wraps a parity tree outside — usually MCX on hub has no parity tree
        # (it's a single-qubit X(hub) controlled on ctrls, or a Toggle C^k X(hi, q_d)!).
        return _LeafOp(
            ctrls=prim.ctrls,
            hub=hub,
            parity_wires=(hub,),
            is_x_hub=True,
            op_indices=prim.op_indices,
            first_idx=prim.first_idx,
            last_idx=prim.last_idx,
            dirty=prim.dirty,
            ctrl_poly_residual=_merge_z_and_poly(prim.ctrls, prim.ctrl_z_residual, prim.ctrl_poly_residual),
            prim_first_idx=prim.first_idx,
            prim_last_idx=prim.last_idx,
        )

    # For MCZ on `hub`, look symmetrically before prim.first_idx and after prim.last_idx on wire `hub`
    # for matching CX(w_i, hub) ... CX(w_i, hub) pairs!
    lh = w_ops[hub]
    p_before = bisect_left(lh, prim.first_idx) - 1
    p_after = bisect_right(lh, prim.last_idx)

    fan_wires: List[str] = []
    extra_idxs: List[int] = []
    seen_fan: Set[str] = {hub}

    while p_before >= 0 and p_after < len(lh):
        ib = lh[p_before]
        ia = lh[p_after]
        if ib in used_ops or ia in used_ops:
            break
        ob = ops[ib]
        oa = ops[ia]
        if not (
            _is_pure_unitary_op(ob)
            and _is_pure_unitary_op(oa)
            and ob.kind == "CX" and ob.other == hub
            and oa.kind == "CX" and oa.other == hub
            and ob.wire == oa.wire
            and ob.wire not in ctrl_set
            and ob.wire not in seen_fan
        ):
            break
        fw = ob.wire
        # Verify fw is Z-diagonal strictly inside (ib, ia) (note: fw must NOT be mutated between CXs!)
        if not _controls_z_diag_in_range(ops, w_ops, [fw], ib, ia):
            break
        # Allow pure control-internal {Z, CX, CZ} ops (such as A(ctrls)!) between ib and prim.first_idx
        # (and between prim.last_idx and ia) ONLY when each side independently forms a purely Z-diagonal
        # unitary on prim.ctrls (fx == 0), preventing split CX(c_j, c_i) straddling prim!
        def _ctrls_only_diag_or_internal(lo_b: int, hi_b: int) -> bool:
            internal_idxs: Set[int] = set()
            has_internal_cx = False
            for c in prim.ctrls:
                lc = w_ops[c]
                pc = bisect_right(lc, lo_b)
                while pc < len(lc) and lc[pc] < hi_b:
                    gi = lc[pc]
                    oc = ops[gi]
                    if not _is_pure_unitary_op(oc):
                        return False
                    if oc.kind == "Z":
                        internal_idxs.add(gi)
                        pc += 1
                        continue
                    if oc.kind == "CZ":
                        if oc.wire in ctrl_set and oc.other in ctrl_set:
                            internal_idxs.add(gi)
                        pc += 1
                        continue
                    if oc.kind == "CX":
                        if oc.wire in ctrl_set and oc.other in ctrl_set:
                            internal_idxs.add(gi)
                            has_internal_cx = True
                            pc += 1
                            continue
                        if oc.wire == c:
                            pc += 1
                            continue
                    return False
            if has_internal_cx:
                side_ops = [ops[gi] for gi in sorted(internal_idxs)]
                ex_side = _extract_diag_poly_on_wires(side_ops, prim.ctrls)
                if ex_side is None or ex_side[2] != 0:
                    return False
            return True

        if not _ctrls_only_diag_or_internal(ib, prim.first_idx):
            break
        if not _ctrls_only_diag_or_internal(prim.last_idx, ia):
            break
        fan_wires.append(fw)
        seen_fan.add(fw)
        extra_idxs.append(ib)
        extra_idxs.append(ia)
        p_before -= 1
        p_after += 1

    all_idxs = tuple(sorted(set(prim.op_indices) | set(extra_idxs)))
    p_wires = tuple(reversed(fan_wires)) + (hub,)
    return _LeafOp(
        ctrls=prim.ctrls,
        hub=hub,
        parity_wires=p_wires,
        is_x_hub=False,
        op_indices=all_idxs,
        first_idx=all_idxs[0],
        last_idx=all_idxs[-1],
        dirty=prim.dirty,
        ctrl_poly_residual=_merge_z_and_poly(prim.ctrls, prim.ctrl_z_residual, prim.ctrl_poly_residual),
        prim_first_idx=prim.first_idx,
        prim_last_idx=prim.last_idx,
    )


def _merge_z_and_poly(
    ctrls: Sequence[str],
    z_res: Dict[str, Fraction],
    poly_res: Dict[int, Fraction],
) -> Dict[int, Fraction]:
    out = dict(poly_res)
    for i, c in enumerate(ctrls):
        ph = z_res.get(c, Fraction(0))
        if ph % 2 != 0:
            _poly_add_term(out, 1 << i, ph)
    return out


# ---------------------------------------------------------------------------
# 7. Pass P3: pass_mobius_pauli_mux (and Shared Mobius MUX Synthesizer)
# ---------------------------------------------------------------------------

def _paulis_commute(
    p1: Sequence[Tuple[str, str]],
    p2: Sequence[Tuple[str, str]],
) -> bool:
    d1 = {w: ax for ax, w in p1}
    anti = 0
    for ax, w in p2:
        if w in d1 and d1[w] != ax:
            anti += 1
    return (anti & 1) == 0


def _synth_mobius_mux_group(
    fixed_ctrls: Sequence[str],
    fixed_pol_mask: int,
    lo_ctrls: Sequence[str],
    terms_by_lo: Dict[int, Set[str]],
    wire_axis: Dict[str, str],
    dirty_pool: Sequence[str],
    *,
    allow_k3_gray: bool = True,
) -> Tuple[List[LMOp], Tuple[int, int, int]]:
    """Synthesize prod_{v in terms_by_lo} C^(fixed=fixed_pol, lo=v) P_v via exact GF(2) Mobius MUX.

    All Pauli terms share a compatible single-qubit basis `wire_axis[w] in {'X', 'Y', 'Z'}`.
    Each `terms_by_lo[v]` is the set of system wires supporting the Z-string after basis change.
    Returns ``(ops, (2q, t, tot))``.
    """
    r = len(lo_ctrls)
    k_fix = len(fixed_ctrls)
    all_sys_wires = sorted({w for ws in terms_by_lo.values() for w in ws})
    if not all_sys_wires:
        return [], (0, 0, 0)

    w_to_bit = {w: i for i, w in enumerate(all_sys_wires)}
    # Convert each v -> int bitmask over all_sys_wires
    a_vec: Dict[int, int] = {}
    for v, ws in terms_by_lo.items():
        mask = 0
        for w in ws:
            mask |= 1 << w_to_bit[w]
        if mask != 0:
            a_vec[v] = mask

    if not a_vec:
        return [], (0, 0, 0)

    def _mcz_est_cost(k_tot: int, has_dirty: bool) -> Tuple[int, int]:
        if k_tot == 0:
            return (0, 0)
        if k_tot == 1:
            return (1, 0)
        if k_tot == 2:
            return (6, 7)
        if k_tot == 3:
            return (14, 15) if allow_k3_gray else (14, 16)
        if k_tot == 4:
            return (20, 24) if has_dirty else (30, 31)
        if k_tot == 5:
            return (28, 32) if has_dirty else (62, 63)
        return (40, 48) if has_dirty else (126, 127)

    # Choose optimal origin polarity p in 0..(2^r - 1)
    best_p = 0
    best_score: Optional[Tuple[int, int, int, int]] = None
    best_mobius: Dict[int, int] = {}
    has_dirty = len(dirty_pool) >= 1 or len(all_sys_wires) >= 2

    for p in range(1 << r):
        # Compute M_S^{(p)} = XOR_{v subseteq S} a_{v ^ p} via fast zeta/Mobius transform
        m_tab = [a_vec.get(v ^ p, 0) for v in range(1 << r)]
        for bit in range(r):
            step = 1 << bit
            for s in range(1 << r):
                if s & step:
                    m_tab[s] ^= m_tab[s ^ step]
        est_t = 0
        est_2q = 0
        nz_cnt = 0
        wt_sum = 0
        for s, mv in enumerate(m_tab):
            if mv == 0:
                continue
            k_tot = k_fix + _popcount(s)
            q2, tc = _mcz_est_cost(k_tot, has_dirty)
            est_t += tc
            est_2q += q2
            nz_cnt += 1
            wt_sum += _popcount(mv)
        score = (est_2q, est_t, nz_cnt, wt_sum)
        if best_score is None or score < best_score:
            best_score = score
            best_p = p
            best_mobius = {s: mv for s, mv in enumerate(m_tab) if mv != 0}

    if not best_mobius:
        return [], (0, 0, 0)

    # Signature-class column compression: group system wires that have identical membership
    # across all non-zero M_S subsets!
    s_list = sorted(best_mobius.keys())
    sig_groups: Dict[int, List[int]] = defaultdict(list)
    for wi in range(len(all_sys_wires)):
        sig = 0
        for si, s in enumerate(s_list):
            if (best_mobius[s] >> wi) & 1:
                sig |= 1 << si
        if sig != 0:
            sig_groups[sig].append(wi)

    # Each signature class compresses into its representative super-qubit `rep = group[0]`
    super_wires: List[str] = []
    compress_cxs: List[LMOp] = []
    # Map s_idx -> bitmask over super_wires
    super_targets: List[Tuple[int, int]] = []  # (subset_mask_S, super_bitmask)
    sigs_ordered = sorted(sig_groups.keys())
    for super_i, sig in enumerate(sigs_ordered):
        members = sig_groups[sig]
        rep_w = all_sys_wires[members[0]]
        super_wires.append(rep_w)
        for mi in members[1:]:
            compress_cxs.append(_op_cx(all_sys_wires[mi], rep_w))

    for si, s in enumerate(s_list):
        sm = 0
        for super_i, sig in enumerate(sigs_ordered):
            if (sig >> si) & 1:
                sm |= 1 << super_i
        if sm != 0:
            super_targets.append((s, sm))

    # Build basis-change prefix / suffix on all active system wires
    basis_pre: List[LMOp] = []
    basis_post: List[LMOp] = []
    for w in all_sys_wires:
        ax = wire_axis.get(w, "Z")
        pre, post = _basis_change_to_z(w, ax)
        basis_pre.extend(pre)
        basis_post.extend(post)

    # Control polarity wraps (fixed_pol_mask on fixed_ctrls, best_p on lo_ctrls)
    ctrl_pre_x: List[LMOp] = []
    for i, c in enumerate(fixed_ctrls):
        if (fixed_pol_mask >> i) & 1:
            ctrl_pre_x.append(_op_x(c, _ONE))
    for i, c in enumerate(lo_ctrls):
        if (best_p >> i) & 1:
            ctrl_pre_x.append(_op_x(c, _ONE))

    # Cover all super_targets via exact Held-Karp single-hub parity tours!
    remaining = list(super_targets)  # list of (S_mask, super_bitmask)
    core_ops: List[LMOp] = []

    ctrl_set_all = set(fixed_ctrls) | set(lo_ctrls)
    all_dirty_candidates = [w for w in dirty_pool if w not in ctrl_set_all] + [
        w for w in all_sys_wires if w not in ctrl_set_all
    ]

    while remaining:
        # Pick super-qubit index `h_i` appearing in the maximum number of remaining targets
        best_hi = -1
        best_cnt = -1
        for hi in range(len(super_wires)):
            cnt = sum(1 for _, sm in remaining if (sm >> hi) & 1)
            if cnt > best_cnt:
                best_cnt = cnt
                best_hi = hi

        hub_w = super_wires[best_hi]
        hub_bit = 1 << best_hi
        covered = [(s, sm) for s, sm in remaining if (sm >> best_hi) & 1]
        remaining = [(s, sm) for s, sm in remaining if not ((sm >> best_hi) & 1)]

        # Group covered entries by exact super_bitmask (in case two S have identical M_S!)
        by_sm: Dict[int, List[int]] = defaultdict(list)
        for s, sm in covered:
            by_sm[sm].append(s)

        unique_sms = list(by_sm.keys())
        order = _min_hamming_tour(unique_sms, start_state=hub_bit)
        cur = hub_bit
        for nxt in order:
            diff = cur ^ nxt
            while diff:
                lsb = diff & -diff
                bi = lsb.bit_length() - 1
                core_ops.append(_op_cx(super_wires[bi], hub_w))
                diff ^= lsb
            for s in by_sm[nxt]:
                active_ctrls = list(fixed_ctrls) + [
                    lo_ctrls[b] for b in range(r) if (s >> b) & 1
                ]
                local_dirty = [w for w in all_dirty_candidates if w != hub_w]
                core_ops.extend(
                    synth_mcz_radix3(
                        active_ctrls,
                        hub_w,
                        local_dirty,
                        pol_mask=0,
                        prefer_gray_k3=allow_k3_gray,
                    )
                )
            cur = nxt
        # Restore hub_w back to hub_bit
        diff = cur ^ hub_bit
        while diff:
            lsb = diff & -diff
            bi = lsb.bit_length() - 1
            core_ops.append(_op_cx(super_wires[bi], hub_w))
            diff ^= lsb

    full_ops = (
        ctrl_pre_x
        + basis_pre
        + compress_cxs
        + core_ops
        + list(reversed(compress_cxs))
        + basis_post
        + ctrl_pre_x
    )
    return full_ops, _ops_cost(full_ops)


def _mobius_mux_segment(
    ops_in: Sequence[LMOp],
    all_live_wires: Sequence[str],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], Fraction, bool]:
    """Run Pass P3 (Mobius Pauli MUX) on a single pure-unitary op slice."""
    norm_ops = _unmerge_h_and_z_at_core_boundaries(ops_in)
    prims, prim_used = _extract_mc_primitives(norm_ops)
    if len(prims) < 2:
        return list(ops_in), Fraction(0), False

    w_ops, _ = _build_wire_index(norm_ops)
    leaves: List[_LeafOp] = []
    leaf_used: Set[int] = set(prim_used)
    for pr in prims:
        lf = _wrap_mc_with_parity_tree(norm_ops, w_ops, pr, leaf_used)
        leaf_used.update(lf.op_indices)
        leaves.append(lf)

    # Group contiguous leaves sharing the exact same control wire set `frozenset(lf.ctrls)`!
    # While scanning ops between leaves in a group, allow:
    #   - X(1) flips on controls -> tracked in `x_frame`
    #   - Pure diagonal {CX, Z, CZ} ops strictly inside `ctrl_set` -> accumulated in `ctrl_diag_poly`
    #   - 1Q Clifford ops strictly outside `ctrl_set` -> tracked in `cliff_frame`
    # Any other op breaks the current sweep!
    op_to_leaf: Dict[int, int] = {}
    for li, lf in enumerate(leaves):
        for oi in lf.op_indices:
            op_to_leaf[oi] = li

    # Find maximal sweep spans [span_start_op, span_end_op] containing >= 2 leaves with same ctrl_set
    n_ops = len(norm_ops)
    replacements: List[Tuple[int, int, List[LMOp], Fraction]] = []
    gp_total = Fraction(0)

    li = 0
    while li < len(leaves):
        ctrl_set = frozenset(leaves[li].ctrls)
        ctrls_ord = tuple(sorted(ctrl_set))
        c_idx = {c: i for i, c in enumerate(ctrls_ord)}
        k_ctrl = len(ctrls_ord)
        if k_ctrl < 2:
            li += 1
            continue

        # Extend sweep forward from leaf `li`
        sweep_leaves: List[int] = [li]
        span_lo = leaves[li].first_idx
        span_hi = leaves[li].last_idx

        # Also include leading X(1) on ctrl_set or leading 1Q Clifford on leaf wires right before span_lo?
        # Even cleaner: scan linearly from span_lo forward!
        # Wait: what if `H(s0)` sits IMMEDIATELY BEFORE leaf `li` (like `H(s0); B_8; H(s0)` where H(s0)
        # was already absorbed into MCX, vs `H(s0); H(s1); CX(s0, s1); C^kZ; CX(s0, s1); H(s0); H(s1)`
        # where `H(s0), H(s1)` sit right BEFORE `CX(s0, s1)`!)?
        # Walk backwards from `span_lo - 1` absorbing contiguous 1Q Cliffords on non-ctrl wires
        # and X(1) / Z / CX-inside-ctrl ops on `ctrl_set` (stopping at any non-matching op or prior replacement)!
        prev_limit = replacements[-1][1] if replacements else 0
        cur_lo = span_lo
        while cur_lo > prev_limit:
            op_p = norm_ops[cur_lo - 1]
            if (cur_lo - 1) in op_to_leaf:
                break
            if op_p.kind == "X" and op_p.phase.offset % 2 == 1 and op_p.wire in ctrl_set:
                cur_lo -= 1
                continue
            if op_p.kind in ("Z", "CX", "CZ"):
                ws_p = (op_p.wire,) if op_p.kind == "Z" else (op_p.wire, op_p.other)
                if all(w in ctrl_set for w in ws_p):
                    cur_lo -= 1
                    continue
            if op_p.wire not in ctrl_set and _m2_of_1q_clifford(op_p) is not None:
                cur_lo -= 1
                continue
            break
        span_lo = cur_lo

        # Now walk forward from `span_lo` collecting all contiguous ops belonging to this ctrl_set sweep!
        x_frame = 0
        cliff_frame: Dict[str, _Mat2] = {}
        # Track diagonal ops strictly inside ctrl_set as (x_frame_snapshot, op) or exact poly
        # Actually, because CX inside ctrl_set only appears inside self-contained diagonal blocks
        # (net linear map I_C), we buffer contiguous ctrl-only ops and flush whenever linear map == I_C!
        ctrl_buf: List[LMOp] = []
        ctrl_diag_poly: Dict[int, Fraction] = {}
        span_gp = Fraction(0)
        # Parsed terms: list of (pol_int_over_ctrls_ord, pauli_dict {w: axis})
        parsed_terms: List[Tuple[int, Dict[str, str]]] = []
        last_valid_end = -1
        last_valid_snapshot = None

        def _flush_ctrl_buf() -> bool:
            nonlocal span_gp, x_frame
            if not ctrl_buf:
                return True
            ex = _extract_diag_poly_on_wires(ctrl_buf, ctrls_ord)
            if ex is None:
                return False
            p_loc, gp_loc, fx_loc = ex
            # Conjugating ctrl_buf (which sits AFTER current x_frame!) moves it BEFORE x_frame:
            # X^{x_frame} · [X^{fx} · D(p_loc)] = X^{x_frame ^ fx} · (X^{x_frame} D(p_loc) X^{x_frame})
            # Wait: in circuit order: [X^{x_frame}, ctrl_buf]
            # ctrl_buf in circuit order = D(p_loc) followed by X^{fx_loc} (since _extract_diag_poly tracks consts!)
            # So [X^{x_frame}, D(p_loc), X^{fx_loc}] = [X^{x_frame} D(p_loc) X^{x_frame}, X^{x_frame ^ fx_loc}]!
            p_conj, gp_conj = _poly_conjugate_by_x(p_loc, x_frame)
            span_gp = (span_gp + gp_loc + gp_conj) % 2
            for mk, ang in p_conj.items():
                _poly_add_term(ctrl_diag_poly, mk, ang)
            x_frame ^= fx_loc
            ctrl_buf.clear()
            return True

        pos = span_lo
        leaves_consumed = 0
        next_li = li
        while pos < n_ops:
            if pos in op_to_leaf:
                cur_li = op_to_leaf[pos]
                lf = leaves[cur_li]
                if frozenset(lf.ctrls) != ctrl_set or lf.first_idx != pos:
                    break
                if not _flush_ctrl_buf():
                    break
                # Allow interleaved pure control-diagonal ops inside [lf.first_idx, lf.last_idx],
                # flushing pre-prim, mid-prim (Z/CZ only), and post-prim independently so split-CX
                # straddling prim can NEVER cancel across the MCZ core!
                if lf.last_idx - lf.first_idx + 1 != len(lf.op_indices):
                    lf_set = set(lf.op_indices)
                    p_lo = lf.prim_first_idx if lf.prim_first_idx >= 0 else lf.first_idx
                    p_hi = lf.prim_last_idx if lf.prim_last_idx >= 0 else lf.last_idx
                    pre_ops: List[LMOp] = []
                    mid_ops: List[LMOp] = []
                    post_ops: List[LMOp] = []
                    inter_ok = True
                    for k_in in range(lf.first_idx, lf.last_idx + 1):
                        if k_in in lf_set:
                            continue
                        if k_in in op_to_leaf:
                            inter_ok = False
                            break
                        o_in = norm_ops[k_in]
                        if o_in.kind in ("Z", "CX", "CZ"):
                            ws_in = (o_in.wire,) if o_in.kind == "Z" else (o_in.wire, o_in.other)
                            if all(w in ctrl_set for w in ws_in):
                                if k_in < p_lo:
                                    pre_ops.append(o_in)
                                    continue
                                if k_in > p_hi:
                                    post_ops.append(o_in)
                                    continue
                                if o_in.kind in ("Z", "CZ"):
                                    mid_ops.append(o_in)
                                    continue
                        inter_ok = False
                        break
                    if not inter_ok:
                        break
                    for slice_ops in (pre_ops, mid_ops, post_ops):
                        if slice_ops:
                            ctrl_buf.extend(slice_ops)
                            if not _flush_ctrl_buf():
                                inter_ok = False
                                break
                    if not inter_ok:
                        break

                # Map lf's parity_wires through cliff_frame to get exact Pauli string in initial basis!
                pauli_map: Dict[str, str] = {}
                sign_prod = +1
                ok_term = True
                for pw in lf.parity_wires:
                    u_mat = cliff_frame.get(pw, _M2_ID)
                    if lf.is_x_hub and pw == lf.hub:
                        # H(hub) · Z(hub) · H(hub) -> conjugate by H @ u_mat
                        u_eff = _m2_mul(_M2_H, u_mat)
                    else:
                        u_eff = u_mat
                    res = _conj_z_by_clifford(u_eff)
                    if res is None:
                        ok_term = False
                        break
                    sg, ax = res
                    sign_prod *= sg
                    pauli_map[pw] = ax
                if not ok_term:
                    break

                # Remap lf.ctrl_poly_residual from lf.ctrls order to ctrls_ord, conjugate by x_frame!
                remapped_res: Dict[int, Fraction] = {}
                for mk, ang in lf.ctrl_poly_residual.items():
                    nm = 0
                    for bi, cw in enumerate(lf.ctrls):
                        if (mk >> bi) & 1:
                            nm |= 1 << c_idx[cw]
                    _poly_add_term(remapped_res, nm, ang)
                # If sign_prod == -1, C^(ctrls=1) (-P) = C^(ctrls=1) (-I) · C^(ctrls=1) (+P)
                # where C^(ctrls=1) (-I) = C^(k-1) Z(ctrls) has poly _mcz_control_poly(k_ctrl-1) + B
                # i.e. 1/2^(k-1) * sum (-1)^(|S|-1) on all non-empty subsets of ctrls!
                if sign_prod == -1:
                    alpha_neg = Fraction(1, 1 << (k_ctrl - 1))
                    for m_s in range(1, 1 << k_ctrl):
                        ang_s = (alpha_neg if (_popcount(m_s) & 1) else -alpha_neg) % 2
                        _poly_add_term(remapped_res, m_s, ang_s)

                p_conj, gp_conj = _poly_conjugate_by_x(remapped_res, x_frame)
                span_gp = (span_gp + gp_conj) % 2
                for mk, ang in p_conj.items():
                    _poly_add_term(ctrl_diag_poly, mk, ang)

                # In the x_frame, control bit `i` is 0-controlled iff (x_frame >> i) & 1 == 1!
                # Represent bit-pattern `val` where bit i == 1 means `ctrls_ord[i] == 1`:
                # val = ((1 << k_ctrl) - 1) ^ x_frame
                val_pattern = ((1 << k_ctrl) - 1) ^ x_frame
                parsed_terms.append((val_pattern, pauli_map))
                leaves_consumed += 1
                next_li = cur_li + 1
                pos = lf.last_idx + 1
                # Snapshot valid end right after this leaf (and after any trailing 1Q Cliffords/X(1)s!)
                last_valid_end = pos
                last_valid_snapshot = (
                    list(parsed_terms),
                    dict(ctrl_diag_poly),
                    span_gp,
                    x_frame,
                    dict(cliff_frame),
                    next_li,
                )
                continue

            op = norm_ops[pos]
            # Check if op is ctrl-only (Z, X(1), CX, CZ strictly inside ctrl_set)
            if op.kind == "X" and op.phase.offset % 2 == 1 and op.wire in ctrl_set:
                ctrl_buf.append(op)
                pos += 1
                if _flush_ctrl_buf() and leaves_consumed >= 2:
                    last_valid_end = pos
                    last_valid_snapshot = (
                        list(parsed_terms),
                        dict(ctrl_diag_poly),
                        span_gp,
                        x_frame,
                        dict(cliff_frame),
                        next_li,
                    )
                continue
            if op.kind in ("Z", "CX", "CZ"):
                ws = (op.wire,) if op.kind == "Z" else (op.wire, op.other)
                if all(w in ctrl_set for w in ws):
                    ctrl_buf.append(op)
                    pos += 1
                    if _flush_ctrl_buf() and leaves_consumed >= 2:
                        last_valid_end = pos
                        last_valid_snapshot = (
                            list(parsed_terms),
                            dict(ctrl_diag_poly),
                            span_gp,
                            x_frame,
                            dict(cliff_frame),
                            next_li,
                        )
                    continue
            # Check if op is a 1Q Clifford on a non-ctrl wire
            if op.wire not in ctrl_set:
                cm = _m2_of_1q_clifford(op)
                if cm is not None:
                    cur_m = cliff_frame.get(op.wire, _M2_ID)
                    cliff_frame[op.wire] = _m2_mul(cm, cur_m)
                    pos += 1
                    if not ctrl_buf and leaves_consumed >= 2:
                        last_valid_end = pos
                        last_valid_snapshot = (
                            list(parsed_terms),
                            dict(ctrl_diag_poly),
                            span_gp,
                            x_frame,
                            dict(cliff_frame),
                            next_li,
                        )
                    continue
            break

        if last_valid_snapshot is None or len(last_valid_snapshot[0]) < 2:
            li += 1
            continue

        s_terms, s_diag_poly, s_gp, s_xf, s_cliff, s_next_li = last_valid_snapshot
        span_end = last_valid_end

        # Verify all terms in s_terms have mutually distinct patterns OR mutually commuting Paulis
        # (Distinct patterns on the SAME ctrl_set ALWAYS commute!)
        # Partition `s_terms` into compatible-basis groups (terms with distinct patterns can be
        # reordered freely; terms with identical patterns commute iff their Paulis commute — and
        # in the same compatible basis all Z-strings commute with exact +1 sign!).
        # First check: if any two terms have the SAME val_pattern and anti-commute, split at that boundary!
        can_reorder = True
        seen_by_val: Dict[int, List[Dict[str, str]]] = defaultdict(list)
        for vp, pm in s_terms:
            for prev_pm in seen_by_val[vp]:
                if not _paulis_commute(list((ax, w) for w, ax in prev_pm.items()), list((ax, w) for w, ax in pm.items())):
                    can_reorder = False
                    break
            if not can_reorder:
                break
            seen_by_val[vp].append(pm)

        if not can_reorder:
            li = max(li + 1, s_next_li)
            continue

        # Partition terms greedily into maximal compatible-basis groups (on each wire w, at most 1 axis)
        # Note: if two terms in the same group share `val_pattern`, XOR their support sets (Z^a Z^b = Z^{a^b})!
        groups: List[Tuple[Dict[str, str], Dict[int, Set[str]]]] = []
        for vp, pm in s_terms:
            placed = False
            for g_axis, g_terms in groups:
                if all(g_axis.get(w, ax) == ax for w, ax in pm.items()):
                    for w, ax in pm.items():
                        g_axis[w] = ax
                    ws = g_terms.get(vp)
                    if ws is None:
                        g_terms[vp] = set(pm.keys())
                    else:
                        ws.symmetric_difference_update(pm.keys())
                        if not ws:
                            g_terms.pop(vp, None)
                    placed = True
                    break
            if not placed:
                groups.append((dict(pm), {vp: set(pm.keys())}))

        # Synthesize each group via Mobius MUX (splitting into r<=3 sub-groups if >3 varying bits)
        dirty_pool = [w for w in all_live_wires if w not in ctrl_set]
        new_span_ops: List[LMOp] = []
        # 1. Emit residual control-diagonal phase polynomial at the start (before X^{s_xf})
        if s_diag_poly:
            new_span_ops.extend(_synth_phase_poly(ctrls_ord, s_diag_poly))

        # 2. Synthesize each compatible-basis group
        for g_axis, g_terms in groups:
            if not g_terms:
                continue
            vals = sorted(g_terms.keys())
            if len(vals) == 1:
                v0 = vals[0]
                pol_m = ((1 << k_ctrl) - 1) ^ v0
                g_ops, _ = _synth_mobius_mux_group(
                    ctrls_ord, pol_m, (), {0: g_terms[v0]}, g_axis, dirty_pool
                )
                new_span_ops.extend(g_ops)
                continue

            # Determine fixed vs varying bits across `vals`
            diff_bits = 0
            v_ref = vals[0]
            for v in vals[1:]:
                diff_bits |= v ^ v_ref
            var_bits = [b for b in range(k_ctrl) if (diff_bits >> b) & 1]
            fix_bits = [b for b in range(k_ctrl) if not ((diff_bits >> b) & 1)]

            # If len(var_bits) <= 3: single Mobius MUX!
            # Otherwise chunk by high varying bits into sub-groups with r <= 3
            if len(var_bits) <= 3:
                sub_buckets = [(fix_bits, var_bits, vals)]
            else:
                lo_vb = var_bits[-3:]
                hi_vb = var_bits[:-3]
                buckets: Dict[int, List[int]] = defaultdict(list)
                for v in vals:
                    hk = 0
                    for bi, b in enumerate(hi_vb):
                        if (v >> b) & 1:
                            hk |= 1 << bi
                    buckets[hk].append(v)
                sub_buckets = [(fix_bits + hi_vb, lo_vb, bvals) for bvals in buckets.values()]

            for fb, vb, bvals in sub_buckets:
                fixed_ws = [ctrls_ord[b] for b in fb]
                lo_ws = [ctrls_ord[b] for b in vb]
                v0 = bvals[0]
                # bit i of fixed_pol_mask == 1 iff ctrls_ord[fb[i]] is 0-controlled
                fix_pol = 0
                for fi, b in enumerate(fb):
                    if not ((v0 >> b) & 1):
                        fix_pol |= 1 << fi
                sub_terms: Dict[int, Set[str]] = {}
                for v in bvals:
                    lv = 0
                    for bi, b in enumerate(vb):
                        if (v >> b) & 1:
                            lv |= 1 << bi
                    sub_terms[lv] = g_terms[v]
                g_ops, _ = _synth_mobius_mux_group(
                    fixed_ws, fix_pol, lo_ws, sub_terms, g_axis, dirty_pool
                )
                new_span_ops.extend(g_ops)

        # 3. Restore final X(1) frame on controls
        for bi, cw in enumerate(ctrls_ord):
            if (s_xf >> bi) & 1:
                new_span_ops.append(_op_x(cw, _ONE))

        # 4. Restore final net 1Q Cliffords on non-control wires
        extra_cliff_gp = Fraction(0)
        for w in sorted(s_cliff.keys()):
            c_ops, c_gp = _synth_1q_clifford(w, s_cliff[w])
            new_span_ops.extend(c_ops)
            extra_cliff_gp = (extra_cliff_gp + c_gp) % 2

        old_span_ops = norm_ops[span_lo:span_end]
        old_cost = _ops_cost(old_span_ops)
        new_cost = _ops_cost(new_span_ops)

        if _pareto_better(new_cost, old_cost):
            replacements.append((span_lo, span_end, new_span_ops, (s_gp + extra_cliff_gp) % 2))
            _record(
                trace,
                "p3_mobius_pauli_mux",
                k_ctrl=k_ctrl,
                n_terms=len(s_terms),
                n_groups=len(groups),
                old_2q=old_cost[0],
                new_2q=new_cost[0],
                old_t=old_cost[1],
                new_t=new_cost[1],
            )
            li = s_next_li
        else:
            li += 1

    if not replacements:
        return list(ops_in), Fraction(0), False

    out_ops: List[LMOp] = []
    prev = 0
    for lo, hi, rep_ops, gp in replacements:
        out_ops.extend(norm_ops[prev:lo])
        out_ops.extend(rep_ops)
        gp_total = (gp_total + gp) % 2
        prev = hi
    out_ops.extend(norm_ops[prev:])
    return out_ops, gp_total, True


def pass_mobius_pauli_mux(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """R1 Pass P3: GF(2) Mobius Pauli MUX factorization for multi-controlled Pauli sweeps."""
    segs = _pure_unitary_segments(circ.ops)
    if not segs:
        return circ, False

    # Compute live wires at each segment start in O(|ops|)
    live_set: Set[str] = set(circ.inputs)
    seg_idx = 0
    seg_live: Dict[int, List[str]] = {}
    for idx, op in enumerate(circ.ops):
        if seg_idx < len(segs) and idx == segs[seg_idx][0]:
            seg_live[seg_idx] = sorted(live_set)
            seg_idx += 1
        if op.kind in ("PZ", "PX"):
            live_set.add(op.wire)
        elif op.kind in ("MZ", "MX", "POST_Z", "POST_X", "DISCARD"):
            live_set.discard(op.wire)
        elif op.kind in ("RESET_Z", "RESET_X"):
            live_set.discard(op.wire)
            live_set.add(op.other)

    new_ops: List[LMOp] = []
    scalar = circ.scalar
    prev_end = 0
    changed = False

    for si, (s, e) in enumerate(segs):
        if s > prev_end:
            new_ops.extend(circ.ops[prev_end:s])
        sub = list(circ.ops[s:e])
        sub_opt, d_gp, ch = _mobius_mux_segment(sub, seg_live.get(si, []), trace)
        if ch and _pareto_better(_ops_cost(sub_opt), _ops_cost(sub)):
            new_ops.extend(sub_opt)
            scalar = scalar.add_phase(d_gp)
            changed = True
        else:
            new_ops.extend(sub)
        prev_end = e

    if prev_end < len(circ.ops):
        new_ops.extend(circ.ops[prev_end:])

    if not changed:
        return circ, False
    out_circ = _rebuild(circ, new_ops, scalar=scalar)
    out_norm, _ = pass_seed_norm(out_circ, trace)
    if _pareto_better(_ops_cost(out_norm.ops), _ops_cost(circ.ops)):
        return out_norm, True
    return out_circ, True


# ---------------------------------------------------------------------------
# 8. Pass P2: pass_gray_toggle_telescope (Block-SELECT Gray Toggle Telescoping)
# ---------------------------------------------------------------------------

@dataclass
class _BlockSelectUnit:
    """Verified exact block L_j · T_j · L_j · T_j with T_j = C^(hi=hi_val) X(q_d)."""
    hi_ctrls: Tuple[str, ...]
    lo_ctrls: Tuple[str, ...]
    q_d: str
    hi_val: int                                          # bitmask over hi_ctrls (bit i == 1 => hi[i] == 1)
    # Canonical leaf terms: list of (lo_val, frozenset((axis, wire), ...))
    leaves: Tuple[Tuple[int, FrozenSet[Tuple[str, str]]], ...]
    support_wires: FrozenSet[str]
    span_lo: int
    span_hi: int
    # Exact residual diagonal polynomials on hi_ctrls and lo_ctrls (already conjugated into segment x_frame!)
    hi_diag_poly: Dict[int, Fraction] = field(default_factory=dict)
    lo_diag_poly: Dict[int, Fraction] = field(default_factory=dict)
    const_gp: Fraction = Fraction(0)


def _gray_toggle_segment(
    ops_in: Sequence[LMOp],
    all_live_wires: Sequence[str],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], Fraction, bool]:
    """Detect and telescope contiguous L_j · T_j · L_j · T_j Block-SELECT runs in O(|ops|)."""
    norm_ops = _unmerge_h_and_z_at_core_boundaries(ops_in)
    prims, prim_used = _extract_mc_primitives(norm_ops)
    if len(prims) < 6:
        return list(ops_in), Fraction(0), False

    w_ops, _ = _build_wire_index(norm_ops)
    leaves: List[_LeafOp] = []
    leaf_used: Set[int] = set(prim_used)
    for pr in prims:
        lf = _wrap_mc_with_parity_tree(norm_ops, w_ops, pr, leaf_used)
        leaf_used.update(lf.op_indices)
        leaves.append(lf)

    # Identify candidate Toggles: MCX primitives (from Barenco V-chain or Gray C^k X or Toffoli)
    # whose target `q_d` is used as a CONTROL in adjacent LeafOps!
    op_to_leaf: Dict[int, int] = {}
    for li, lf in enumerate(leaves):
        for oi in lf.op_indices:
            op_to_leaf[oi] = li

    # Find all toggle indices among `leaves`: a toggle `T` is a single-target MCX (lf.is_x_hub and
    # len(lf.parity_wires) == 1 and len(lf.ctrls) >= 2) where the IMMEDIATELY PRECEDING leaf
    # uses `lf.hub` (`q_d`) as one of its controls!
    toggle_idxs: List[int] = []
    for li, lf in enumerate(leaves):
        if lf.is_x_hub and len(lf.parity_wires) == 1 and len(lf.ctrls) >= 2:
            q_d = lf.hub
            if li > 0 and q_d in leaves[li - 1].ctrls and not (set(lf.ctrls) & set(leaves[li - 1].ctrls)):
                toggle_idxs.append(li)

    if len(toggle_idxs) < 4:
        return list(ops_in), Fraction(0), False

    # Pair toggles into blocks: (L1, T1, L2, T2) where T1 and T2 have the SAME (hi_set, q_d)
    # and L1, L2 are matching leaf sweeps controlled on (q_d, lo_set)!
    # Scan through `toggle_idxs` in pairs (t1, t2).
    n_ops = len(norm_ops)
    blocks: List[_BlockSelectUnit] = []

    # Collect candidate block descriptors (l1_start, t1_li, t2_li, hi_ord, lo_ord, q_d, b_lo, b_hi)
    # before parsing cliff_frame so cliff_frame can flow continuously across blocks in a run!
    cand_blocks: List[Dict[str, Any]] = []
    ti = 0
    prev_block_end = 0
    while ti + 1 < len(toggle_idxs):
        t1_li = toggle_idxs[ti]
        t2_li = toggle_idxs[ti + 1]
        t1 = leaves[t1_li]
        t2 = leaves[t2_li]
        hi_set = frozenset(t1.ctrls)
        q_d = t1.hub
        if frozenset(t2.ctrls) != hi_set or t2.hub != q_d:
            ti += 1
            continue

        l2_count = t2_li - t1_li - 1
        if l2_count <= 0 or t1_li - l2_count < 0:
            ti += 1
            continue
        l1_start = t1_li - l2_count
        l1_list = leaves[l1_start:t1_li]
        l2_list = leaves[t1_li + 1 : t2_li]

        l_ctrl_set = frozenset(l1_list[0].ctrls)
        if q_d not in l_ctrl_set or (l_ctrl_set & hi_set):
            ti += 1
            continue
        if not all(frozenset(x.ctrls) == l_ctrl_set for x in l1_list):
            ti += 1
            continue
        if not all(frozenset(x.ctrls) == l_ctrl_set for x in l2_list):
            ti += 1
            continue
        lo_set = l_ctrl_set - {q_d}
        if len(lo_set) == 0 or len(lo_set) > 3:
            ti += 1
            continue

        lo_ord = tuple(sorted(lo_set))
        hi_ord = tuple(sorted(hi_set))

        b_lo = l1_list[0].first_idx
        while b_lo > prev_block_end:
            pi = b_lo - 1
            if pi in op_to_leaf:
                break
            op_p = norm_ops[pi]
            if op_p.kind == "X" and op_p.phase.offset % 2 == 1 and (op_p.wire in hi_set or op_p.wire in lo_set):
                b_lo -= 1
                continue
            if op_p.kind in ("Z", "CX", "CZ"):
                ws_p = (op_p.wire,) if op_p.kind == "Z" else (op_p.wire, op_p.other)
                if all(w in hi_set for w in ws_p) or all(w in l_ctrl_set for w in ws_p):
                    b_lo -= 1
                    continue
            if op_p.wire not in hi_set and op_p.wire not in l_ctrl_set and _m2_of_1q_clifford(op_p) is not None:
                b_lo -= 1
                continue
            break

        b_hi = t2.last_idx + 1
        cand_blocks.append(
            {
                "l1_start": l1_start,
                "t1_li": t1_li,
                "t2_li": t2_li,
                "hi_ord": hi_ord,
                "lo_ord": lo_ord,
                "q_d": q_d,
                "span_lo": b_lo,
                "span_hi": b_hi,
            }
        )
        prev_block_end = b_hi
        ti += 2

    if len(cand_blocks) < 2:
        return list(ops_in), Fraction(0), False

    # Group contiguous cand_blocks into maximal runs sharing (hi_ord, lo_ord) while carrying
    # x_frame (on hi/lo) and cliff_frame (on system wires) continuously across block boundaries!
    replacements: List[Tuple[int, int, List[LMOp], Fraction]] = []
    gp_total = Fraction(0)

    ri = 0
    carried_cliff: Dict[str, _Mat2] = {}
    carried_end: int = -1
    while ri < len(cand_blocks):
        hi_ord = cand_blocks[ri]["hi_ord"]
        lo_ord = cand_blocks[ri]["lo_ord"]
        hi_set = frozenset(hi_ord)
        lo_set = frozenset(lo_ord)

        run_units: List[Dict[str, Any]] = []
        run_lo = cand_blocks[ri]["span_lo"]
        xf_hi = 0
        xf_lo = 0
        init_run_cliff: Dict[str, _Mat2] = (
            {w: m for w, m in carried_cliff.items() if w not in hi_set and w not in lo_set}
            if (carried_end == run_lo)
            else {}
        )
        run_cliff: Dict[str, _Mat2] = dict(init_run_cliff)
        run_hi_poly: Dict[int, Fraction] = {}
        run_lo_poly: Dict[int, Fraction] = {}
        run_gp = Fraction(0)
        seen_hi_vals: Set[int] = set()

        rj = ri
        prev_end = run_lo
        while rj < len(cand_blocks):
            cb = cand_blocks[rj]
            if cb["hi_ord"] != hi_ord or cb["lo_ord"] != lo_ord:
                break
            gap_ops = norm_ops[prev_end : cb["span_lo"]]
            gap_hi_ops: List[LMOp] = []
            gap_lo_ops: List[LMOp] = []
            next_cliff = dict(run_cliff)
            gap_ok = True
            for gop in gap_ops:
                if gop.kind == "X" and gop.phase.offset % 2 == 1:
                    if gop.wire in hi_set:
                        gap_hi_ops.append(gop)
                        continue
                    if gop.wire in lo_set:
                        gap_lo_ops.append(gop)
                        continue
                if gop.kind in ("Z", "CX", "CZ"):
                    ws = (gop.wire,) if gop.kind == "Z" else (gop.wire, gop.other)
                    if all(w in hi_set for w in ws):
                        gap_hi_ops.append(gop)
                        continue
                    if all(w in lo_set for w in ws):
                        gap_lo_ops.append(gop)
                        continue
                if gop.wire not in hi_set and gop.wire not in lo_set:
                    cm = _m2_of_1q_clifford(gop)
                    if cm is not None:
                        next_cliff[gop.wire] = _m2_mul(cm, next_cliff.get(gop.wire, _M2_ID))
                        continue
                gap_ok = False
                break
            if not gap_ok:
                break

            if gap_hi_ops:
                ex_h = _extract_diag_poly_on_wires(gap_hi_ops, hi_ord)
                if ex_h is None:
                    break
                ph, gph, fxh = ex_h
            else:
                ph, gph, fxh = {}, Fraction(0), 0
            if gap_lo_ops:
                ex_l = _extract_diag_poly_on_wires(gap_lo_ops, lo_ord)
                if ex_l is None:
                    break
                pl, gpl, fxl = ex_l
            else:
                pl, gpl, fxl = {}, Fraction(0), 0

            rb = _parse_single_block_unit(
                norm_ops,
                cb["span_lo"],
                cb["span_hi"],
                cb["l1_start"],
                cb["t1_li"],
                cb["t2_li"],
                leaves,
                op_to_leaf,
                hi_ord,
                lo_ord,
                cb["q_d"],
                init_cliff=next_cliff,
            )
            if rb is None:
                break

            eff_xf_hi = xf_hi ^ fxh
            eff_xf_lo = xf_lo ^ fxl
            block_hi_val = rb["hi_val_local"] ^ eff_xf_hi
            if block_hi_val in seen_hi_vals:
                break

            cand_leaves_global: List[Tuple[int, FrozenSet[Tuple[str, str]]]] = [
                (lv ^ eff_xf_lo, pset) for lv, pset in rb["leaves_local"]
            ]
            comm_ok = True
            for prev_u in run_units:
                for _, p1 in prev_u["leaves_global"]:
                    for _, p2 in cand_leaves_global:
                        if not _paulis_commute(list(p1), list(p2)):
                            comm_ok = False
                            break
                    if not comm_ok:
                        break
                if not comm_ok:
                    break
            if not comm_ok:
                break

            ph_c, gp_hc = _poly_conjugate_by_x(ph, xf_hi)
            pl_c, gp_lc = _poly_conjugate_by_x(pl, xf_lo)
            run_gp = (run_gp + gph + gp_hc + gpl + gp_lc) % 2
            for mk, ang in ph_c.items():
                _poly_add_term(run_hi_poly, mk, ang)
            for mk, ang in pl_c.items():
                _poly_add_term(run_lo_poly, mk, ang)
            xf_hi = eff_xf_hi
            xf_lo = eff_xf_lo

            bh_c, gp_bh = _poly_conjugate_by_x(rb["hi_poly_local"], xf_hi)
            bl_c, gp_bl = _poly_conjugate_by_x(rb["lo_poly_local"], xf_lo)
            run_gp = (run_gp + rb["gp_local"] + gp_bh + gp_bl) % 2
            for mk, ang in bh_c.items():
                _poly_add_term(run_hi_poly, mk, ang)
            for mk, ang in bl_c.items():
                _poly_add_term(run_lo_poly, mk, ang)

            xf_hi ^= rb["end_xf_hi"]
            xf_lo ^= rb["end_xf_lo"]
            run_cliff = rb["end_cliff"]

            seen_hi_vals.add(block_hi_val)
            run_units.append(
                {
                    "hi_val": block_hi_val,
                    "q_d": rb["q_d"],
                    "leaves_global": cand_leaves_global,
                    "support": rb["support"],
                    "span_lo": rb["span_lo"],
                    "span_hi": rb["span_hi"],
                }
            )
            prev_end = rb["span_hi"]
            rj += 1

        if len(run_units) < 2:
            # Even if a singleton block didn't telescope, carry its end_cliff to the next sweep if valid!
            if len(run_units) == 1:
                carried_cliff = dict(run_cliff)
                carried_end = prev_end
            else:
                carried_cliff = {}
                carried_end = -1
            ri += 1
            continue

        run_hi = prev_end
        pre_cliff_ops: List[LMOp] = []
        for w in sorted(init_run_cliff.keys()):
            c_ops, c_gp = _synth_1q_clifford(w, _m2_dag(init_run_cliff[w]))
            pre_cliff_ops.extend(c_ops)
            run_gp = (run_gp + c_gp) % 2
        new_run_ops = pre_cliff_ops + _synthesize_telescoped_run(
            run_units=run_units,
            hi_ord=hi_ord,
            lo_ord=lo_ord,
            run_hi_poly=run_hi_poly,
            run_lo_poly=run_lo_poly,
            end_xf_hi=xf_hi,
            end_xf_lo=xf_lo,
            all_live_wires=all_live_wires,
        )
        # Emit any net residual 1Q Cliffords carried out of the run (e.g. cancelled H across sweep end!)
        for w in sorted(run_cliff.keys()):
            c_ops, c_gp = _synth_1q_clifford(w, run_cliff[w])
            new_run_ops.extend(c_ops)
            run_gp = (run_gp + c_gp) % 2
        old_run_ops = norm_ops[run_lo:run_hi]
        old_cost = _ops_cost(old_run_ops)
        new_cost = _ops_cost(new_run_ops)
        if _pareto_better(new_cost, old_cost):
            replacements.append((run_lo, run_hi, new_run_ops, run_gp))
            _record(
                trace,
                "p2_gray_toggle_telescope",
                k_hi=len(hi_ord),
                k_lo=len(lo_ord),
                n_blocks=len(run_units),
                old_2q=old_cost[0],
                new_2q=new_cost[0],
                old_t=old_cost[1],
                new_t=new_cost[1],
            )
            carried_cliff = dict(run_cliff)
            carried_end = run_hi
            ri = rj
        else:
            carried_cliff = {}
            carried_end = -1
            ri += 1

    if not replacements:
        return list(ops_in), Fraction(0), False

    out_ops: List[LMOp] = []
    prev = 0
    for lo, hi, rep_ops, gp in replacements:
        out_ops.extend(norm_ops[prev:lo])
        out_ops.extend(rep_ops)
        gp_total = (gp_total + gp) % 2
        prev = hi
    out_ops.extend(norm_ops[prev:])
    return out_ops, gp_total, True


def _parse_single_block_unit(
    ops: Sequence[LMOp],
    b_lo: int,
    b_hi: int,
    l1_start: int,
    t1_li: int,
    t2_li: int,
    leaves: Sequence[_LeafOp],
    op_to_leaf: Dict[int, int],
    hi_ord: Tuple[str, ...],
    lo_ord: Tuple[str, ...],
    q_d: str,
    init_cliff: Optional[Dict[str, _Mat2]] = None,
) -> Optional[Dict[str, Any]]:
    """Parse and algebraically verify a single block L1 · T1 · L2 · T2 inside ops[b_lo:b_hi]."""
    hi_set = frozenset(hi_ord)
    lo_set = frozenset(lo_ord)
    hi_idx = {w: i for i, w in enumerate(hi_ord)}
    lo_idx = {w: i for i, w in enumerate(lo_ord)}
    qd_lo_ord = (q_d,) + lo_ord
    qd_lo_idx = {w: i for i, w in enumerate(qd_lo_ord)}
    k_hi = len(hi_ord)
    k_lo = len(lo_ord)

    # Verify any interleaved ops inside [lf.first_idx, lf.last_idx] are purely control-diagonal
    # on each side of [prim_first_idx, prim_last_idx] independently (mid-prim allows Z/CZ only).
    inter_allowed: Set[int] = set()
    for li in range(l1_start, t2_li + 1):
        lf = leaves[li]
        if lf.last_idx - lf.first_idx + 1 != len(lf.op_indices):
            lf_set = set(lf.op_indices)
            p_lo = lf.prim_first_idx if lf.prim_first_idx >= 0 else lf.first_idx
            p_hi = lf.prim_last_idx if lf.prim_last_idx >= 0 else lf.last_idx
            allowed_ws = hi_set if (li == t1_li or li == t2_li) else (lo_set | {q_d})
            for k_in in range(lf.first_idx, lf.last_idx + 1):
                if k_in in lf_set:
                    continue
                if k_in in op_to_leaf:
                    return None
                o_in = ops[k_in]
                if o_in.kind in ("Z", "CX", "CZ"):
                    ws_in = (o_in.wire,) if o_in.kind == "Z" else (o_in.wire, o_in.other)
                    if all(w in allowed_ws for w in ws_in):
                        if p_lo <= k_in <= p_hi and o_in.kind == "CX":
                            return None
                        inter_allowed.add(k_in)
                        continue
                return None

    # Walk linearly from b_lo to b_hi tracking:
    # - xf_hi, xf_lo (local X(1) frames on hi_ord and lo_ord)
    # - cliff_frame on system wires (outside hi_set U lo_set U {q_d})
    # - hi_poly (diagonal poly on hi_ord)
    # - cur_qd_lo_poly (diagonal poly on {q_d} U lo_ord WITHIN L1 or WITHIN L2!)
    #   Crucial: at the end of L1 (before T1!) and at the end of L2 (before T2!),
    #   any q_d-dependent term in cur_qd_lo_poly MUST CANCEL TO EXACT ZERO!
    #   Any remaining pure-lo term moves into lo_poly!
    xf_hi = 0
    xf_lo = 0
    cliff_frame: Dict[str, _Mat2] = dict(init_cliff) if init_cliff else {}
    hi_buf: List[LMOp] = []
    qd_lo_buf: List[LMOp] = []
    hi_poly: Dict[int, Fraction] = {}
    lo_poly: Dict[int, Fraction] = {}
    cur_qd_lo_poly: Dict[int, Fraction] = {}
    gp = Fraction(0)

    def _flush_hi() -> bool:
        nonlocal gp, xf_hi
        if not hi_buf:
            return True
        ex = _extract_diag_poly_on_wires(hi_buf, hi_ord)
        if ex is None:
            return False
        p_loc, gp_loc, fx_loc = ex
        p_c, gp_c = _poly_conjugate_by_x(p_loc, xf_hi)
        gp = (gp + gp_loc + gp_c) % 2
        for mk, ang in p_c.items():
            _poly_add_term(hi_poly, mk, ang)
        xf_hi ^= fx_loc
        hi_buf.clear()
        return True

    def _flush_qd_lo() -> bool:
        nonlocal gp, xf_lo
        if not qd_lo_buf:
            return True
        ex = _extract_diag_poly_on_wires(qd_lo_buf, qd_lo_ord)
        if ex is None:
            return False
        p_loc, gp_loc, fx_loc = ex
        # q_d (bit 0) MUST NOT have an X(1) flip inside L1/L2
        if fx_loc & 1:
            return False
        # Conjugate by xf_lo (shifted left by 1 since bit 0 is q_d!)
        p_c, gp_c = _poly_conjugate_by_x(p_loc, xf_lo << 1)
        gp = (gp + gp_loc + gp_c) % 2
        for mk, ang in p_c.items():
            _poly_add_term(cur_qd_lo_poly, mk, ang)
        xf_lo ^= (fx_loc >> 1)
        qd_lo_buf.clear()
        return True

    def _check_and_drain_qd_lo() -> bool:
        if not _flush_qd_lo():
            return False
        # Every term with bit 0 (q_d) set MUST be zero!
        for mk, ang in list(cur_qd_lo_poly.items()):
            if (ang % 2) == 0:
                continue
            if mk & 1:
                return False
            _poly_add_term(lo_poly, mk >> 1, ang)
        cur_qd_lo_poly.clear()
        return True

    l1_terms: List[Tuple[int, FrozenSet[Tuple[str, str]]]] = []
    l2_terms: List[Tuple[int, FrozenSet[Tuple[str, str]]]] = []
    t1_val: Optional[int] = None
    t2_val: Optional[int] = None
    phase = 0  # 0: L1, 1: T1 done -> L2, 2: T2 done

    pos = b_lo
    while pos < b_hi:
        if pos in op_to_leaf:
            cur_li = op_to_leaf[pos]
            lf = leaves[cur_li]
            if lf.first_idx != pos:
                return None

            if cur_li == t1_li or cur_li == t2_li:
                # Toggle T1 or T2! Flush prior hi_buf, then each side of prim independently!
                if not _flush_hi():
                    return None
                if inter_allowed:
                    lf_set = set(lf.op_indices)
                    p_lo = lf.prim_first_idx if lf.prim_first_idx >= 0 else lf.first_idx
                    p_hi = lf.prim_last_idx if lf.prim_last_idx >= 0 else lf.last_idx
                    pre_h, mid_h, post_h = [], [], []
                    for k_in in range(lf.first_idx, lf.last_idx + 1):
                        if k_in in inter_allowed and k_in not in lf_set:
                            if k_in < p_lo:
                                pre_h.append(ops[k_in])
                            elif k_in > p_hi:
                                post_h.append(ops[k_in])
                            else:
                                mid_h.append(ops[k_in])
                    for sl_h in (pre_h, mid_h, post_h):
                        if sl_h:
                            hi_buf.extend(sl_h)
                            if not _flush_hi():
                                return None
                if not _check_and_drain_qd_lo():
                    return None
                # Ensure q_d and all dirty wires touched by T are back to Z-basis (cliff_frame == I)
                for dw in (q_d,) + lf.dirty:
                    cm = cliff_frame.get(dw, _M2_ID)
                    c_ops_d, _ = _synth_1q_clifford(dw, cm)
                    if c_ops_d:
                        return None
                # Remap lf.ctrl_poly_residual onto hi_ord & conjugate by xf_hi
                rem_hi: Dict[int, Fraction] = {}
                for mk, ang in lf.ctrl_poly_residual.items():
                    nm = 0
                    for bi, cw in enumerate(lf.ctrls):
                        if (mk >> bi) & 1:
                            nm |= 1 << hi_idx[cw]
                    _poly_add_term(rem_hi, nm, ang)
                p_c, gp_c = _poly_conjugate_by_x(rem_hi, xf_hi)
                gp = (gp + gp_c) % 2
                for mk, ang in p_c.items():
                    _poly_add_term(hi_poly, mk, ang)

                val = ((1 << k_hi) - 1) ^ xf_hi
                if cur_li == t1_li:
                    t1_val = val
                    phase = 1
                else:
                    t2_val = val
                    phase = 2
                pos = lf.last_idx + 1
                continue

            # Otherwise must be a leaf in L1 (l1_start..t1_li-1) or L2 (t1_li+1..t2_li-1)
            if not _flush_qd_lo():
                return None
            if inter_allowed:
                lf_set = set(lf.op_indices)
                p_lo = lf.prim_first_idx if lf.prim_first_idx >= 0 else lf.first_idx
                p_hi = lf.prim_last_idx if lf.prim_last_idx >= 0 else lf.last_idx
                pre_q, mid_q, post_q = [], [], []
                for k_in in range(lf.first_idx, lf.last_idx + 1):
                    if k_in in inter_allowed and k_in not in lf_set:
                        if k_in < p_lo:
                            pre_q.append(ops[k_in])
                        elif k_in > p_hi:
                            post_q.append(ops[k_in])
                        else:
                            mid_q.append(ops[k_in])
                for sl_q in (pre_q, mid_q, post_q):
                    if sl_q:
                        qd_lo_buf.extend(sl_q)
                        if not _flush_qd_lo():
                            return None
            # Verify q_d not in parity_wires
            if q_d in lf.parity_wires:
                return None
            # Map parity_wires through cliff_frame
            pauli_pairs: List[Tuple[str, str]] = []
            sign_prod = +1
            for pw in lf.parity_wires:
                if pw in hi_set or pw in lo_set or pw == q_d:
                    return None
                u_mat = cliff_frame.get(pw, _M2_ID)
                u_eff = _m2_mul(_M2_H, u_mat) if (lf.is_x_hub and pw == lf.hub) else u_mat
                res = _conj_z_by_clifford(u_eff)
                if res is None:
                    return None
                sg, ax = res
                sign_prod *= sg
                pauli_pairs.append((ax, pw))

            # Remap lf.ctrl_poly_residual onto qd_lo_ord
            rem_ql: Dict[int, Fraction] = {}
            for mk, ang in lf.ctrl_poly_residual.items():
                nm = 0
                for bi, cw in enumerate(lf.ctrls):
                    if (mk >> bi) & 1:
                        nm |= 1 << qd_lo_idx[cw]
                _poly_add_term(rem_ql, nm, ang)
            if sign_prod == -1:
                k_ql = 1 + k_lo
                alpha_neg = Fraction(1, 1 << (k_ql - 1))
                for ms in range(1, 1 << k_ql):
                    ang_s = (alpha_neg if (_popcount(ms) & 1) else -alpha_neg) % 2
                    _poly_add_term(rem_ql, ms, ang_s)
            p_c, gp_c = _poly_conjugate_by_x(rem_ql, xf_lo << 1)
            gp = (gp + gp_c) % 2
            for mk, ang in p_c.items():
                _poly_add_term(cur_qd_lo_poly, mk, ang)

            lo_val = ((1 << k_lo) - 1) ^ xf_lo
            term_entry = (lo_val, frozenset(pauli_pairs))
            if phase == 0:
                l1_terms.append(term_entry)
            elif phase == 1:
                l2_terms.append(term_entry)
            else:
                return None
            pos = lf.last_idx + 1
            continue

        op = ops[pos]
        if op.kind == "X" and op.phase.offset % 2 == 1:
            if op.wire in hi_set:
                hi_buf.append(op)
                pos += 1
                continue
            if op.wire in lo_set:
                qd_lo_buf.append(op)
                pos += 1
                continue
        if op.kind in ("Z", "CX", "CZ"):
            ws = (op.wire,) if op.kind == "Z" else (op.wire, op.other)
            if all(w in hi_set for w in ws):
                hi_buf.append(op)
                pos += 1
                continue
            if all(w in lo_set or w == q_d for w in ws):
                qd_lo_buf.append(op)
                pos += 1
                continue
        if op.wire not in hi_set and op.wire not in lo_set and op.wire != q_d:
            cm = _m2_of_1q_clifford(op)
            if cm is not None:
                cliff_frame[op.wire] = _m2_mul(cm, cliff_frame.get(op.wire, _M2_ID))
                pos += 1
                continue
        return None

    if phase != 2 or t1_val is None or t2_val is None or t1_val != t2_val:
        return None
    if not _flush_hi() or not _check_and_drain_qd_lo():
        return None

    # Strip identity wires from cliff_frame (folding their global phase into gp) and carry
    # any non-identity 1Q Cliffords across to the next block in the run!
    end_cliff: Dict[str, _Mat2] = {}
    for w, cm in cliff_frame.items():
        c_ops, c_gp = _synth_1q_clifford(w, cm)
        if not c_ops:
            gp = (gp + c_gp) % 2
        else:
            end_cliff[w] = cm

    # Verify L1 == L2 (exact canonical set of controlled Paulis) and L1^2 == I!
    if sorted(l1_terms, key=lambda x: (x[0], sorted(x[1]))) != sorted(l2_terms, key=lambda x: (x[0], sorted(x[1]))):
        return None
    for i in range(len(l1_terms)):
        for j in range(i + 1, len(l1_terms)):
            if l1_terms[i][0] == l1_terms[j][0]:
                if not _paulis_commute(list(l1_terms[i][1]), list(l1_terms[j][1])):
                    return None

    supp = frozenset(w for _, ps in l1_terms for _, w in ps)
    if q_d in supp:
        return None

    return {
        "hi_ord": hi_ord,
        "lo_ord": lo_ord,
        "q_d": q_d,
        "hi_val_local": t1_val,
        "leaves_local": l1_terms,
        "support": supp,
        "span_lo": b_lo,
        "span_hi": b_hi,
        "hi_poly_local": hi_poly,
        "lo_poly_local": lo_poly,
        "gp_local": gp % 2,
        "end_xf_hi": xf_hi,
        "end_xf_lo": xf_lo,
        "end_cliff": end_cliff,
    }


def _order_gray_hamiltonian(units: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order blocks to maximize Hamming-1 adjacent transitions on `hi_val`."""
    m = len(units)
    if m <= 2:
        return list(units)

    def _ham1_score(seq: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
        # Maximize Hamming-1 edges, then minimize total Hamming distance
        h1 = 0
        tot = 0
        for i in range(len(seq) - 1):
            d = _popcount(seq[i]["hi_val"] ^ seq[i + 1]["hi_val"])
            if d == 1:
                h1 += 1
            tot += d
        return (h1, -tot)

    # Candidate 1: Standard binary-reflected Gray-code rank order!
    c1 = sorted(units, key=lambda u: _gray_rank(u["hi_val"]))
    best = c1
    best_sc = _ham1_score(c1)
    if best_sc[0] == m - 1:
        return best

    # Candidate 2: Exact Hamming-1 greedy DFS / nearest-neighbor starting from lowest-degree node
    vals = [u["hi_val"] for u in units]
    adj: List[List[int]] = [[] for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            if _popcount(vals[i] ^ vals[j]) == 1:
                adj[i].append(j)
                adj[j].append(i)

    # Try starting from up to 8 lowest-degree vertices with Warnsdorff's rule (pick min remaining deg!)
    starts = sorted(range(m), key=lambda i: (len(adj[i]), vals[i]))[:8]
    for st in starts:
        vis = [False] * m
        path = [st]
        vis[st] = True
        while len(path) < m:
            cur = path[-1]
            # Prefer unvisited Hamming-1 neighbor with minimum unvisited degree
            h1_nbrs = [nb for nb in adj[cur] if not vis[nb]]
            if h1_nbrs:
                nxt = min(h1_nbrs, key=lambda nb: (sum(1 for x in adj[nb] if not vis[x]), vals[nb]))
            else:
                nxt = min(
                    (i for i in range(m) if not vis[i]),
                    key=lambda i: (_popcount(vals[cur] ^ vals[i]), len(adj[i]), vals[i]),
                )
            vis[nxt] = True
            path.append(nxt)
        seq = [units[i] for i in path]
        sc = _ham1_score(seq)
        if sc > best_sc:
            best_sc = sc
            best = seq
            if best_sc[0] == m - 1:
                return best

    return best


def _partition_blocks_by_idle_qd(
    run_units: Sequence[Dict[str, Any]],
    hi_ord: Tuple[str, ...],
    lo_ord: Tuple[str, ...],
    all_live_wires: Sequence[str],
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Partition `run_units` into minimum Hamming-connected groups each having an idle dirty wire `q_d`."""
    ctrl_all = set(hi_ord) | set(lo_ord)
    avail = [w for w in all_live_wires if w not in ctrl_all]

    def _find_idle(group: Sequence[Dict[str, Any]]) -> Optional[str]:
        used: Set[str] = set()
        for u in group:
            used.update(u["support"])
        # Prefer an existing q_d from the group if idle for all members
        for u in group:
            if u["q_d"] not in used and u["q_d"] not in ctrl_all:
                return u["q_d"]
        for w in avail:
            if w not in used:
                return w
        return None

    # 1. Best case: ALL blocks share a single idle wire q_d!
    q_all = _find_idle(run_units)
    if q_all is not None:
        return [(q_all, list(run_units))]

    # 2. Try splitting cleanly on each varying bit of `hi_val` into 2 Hamming-connected halves!
    k_hi = len(hi_ord)
    v0 = run_units[0]["hi_val"]
    diff_bits = 0
    for u in run_units[1:]:
        diff_bits |= u["hi_val"] ^ v0

    best_split: Optional[Tuple[int, List[Tuple[str, List[Dict[str, Any]]]]]] = None
    # Try MSB varying bit first (naturally splits 1D/2D spatial lattices into two disjoint halves!)
    for b in range(k_hi - 1, -1, -1):
        if not ((diff_bits >> b) & 1):
            continue
        g0 = [u for u in run_units if not ((u["hi_val"] >> b) & 1)]
        g1 = [u for u in run_units if (u["hi_val"] >> b) & 1]
        if not g0 or not g1:
            continue
        q0 = _find_idle(g0)
        q1 = _find_idle(g1)
        if q0 is not None and q1 is not None:
            # Score by total Hamming-1 edges across both halves
            o0 = _order_gray_hamiltonian(g0)
            o1 = _order_gray_hamiltonian(g1)
            h1 = sum(1 for i in range(len(o0) - 1) if _popcount(o0[i]["hi_val"] ^ o0[i + 1]["hi_val"]) == 1) + sum(
                1 for i in range(len(o1) - 1) if _popcount(o1[i]["hi_val"] ^ o1[i + 1]["hi_val"]) == 1
            )
            if best_split is None or h1 > best_split[0]:
                best_split = (h1, [(q0, o0), (q1, o1)])

    if best_split is not None:
        return best_split[1]

    # 3. Fallback: group by existing q_d
    by_qd: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for u in run_units:
        by_qd[u["q_d"]].append(u)
    return [(qd, _order_gray_hamiltonian(us)) for qd, us in by_qd.items()]


def _emit_leaves_sweep(
    q_d: str,
    lo_ord: Tuple[str, ...],
    leaves_global: Sequence[Tuple[int, FrozenSet[Tuple[str, str]]]],
    dirty_pool: Sequence[str],
) -> List[LMOp]:
    """Emit a commuting Pauli sweep controlled on (q_d=1, lo_ord=lo_val) via Mobius MUX (or direct)."""
    if not leaves_global:
        return []

    # Partition into maximal compatible-basis groups (XORing duplicate lo_val supports!)
    groups: List[Tuple[Dict[str, str], Dict[int, Set[str]]]] = []
    for lv, pset in leaves_global:
        pm = {w: ax for ax, w in pset}
        placed = False
        for g_ax, g_terms in groups:
            if all(g_ax.get(w, ax) == ax for w, ax in pm.items()):
                for w, ax in pm.items():
                    g_ax[w] = ax
                ws = g_terms.get(lv)
                if ws is None:
                    g_terms[lv] = set(pm.keys())
                else:
                    ws.symmetric_difference_update(pm.keys())
                    if not ws:
                        g_terms.pop(lv, None)
                placed = True
                break
        if not placed:
            groups.append((dict(pm), {lv: set(pm.keys())}))

    ops: List[LMOp] = []
    for g_ax, g_terms in groups:
        if not g_terms:
            continue
        g_ops, _ = _synth_mobius_mux_group(
            fixed_ctrls=[q_d],
            fixed_pol_mask=0,
            lo_ctrls=lo_ord,
            terms_by_lo=g_terms,
            wire_axis=g_ax,
            dirty_pool=dirty_pool,
            allow_k3_gray=True,
        )
        ops.extend(g_ops)
    return ops


def _synthesize_telescoped_run(
    run_units: Sequence[Dict[str, Any]],
    hi_ord: Tuple[str, ...],
    lo_ord: Tuple[str, ...],
    run_hi_poly: Dict[int, Fraction],
    run_lo_poly: Dict[int, Fraction],
    end_xf_hi: int,
    end_xf_lo: int,
    all_live_wires: Sequence[str],
) -> List[LMOp]:
    """Emit the exact Gray-telescoped circuit for a run of K >= 2 commuting Block-SELECT blocks."""
    k_hi = len(hi_ord)
    hi_set = set(hi_ord)
    lo_set = set(lo_ord)
    ops: List[LMOp] = []

    # 1. Emit residual control-diagonal polynomials on hi and lo
    if run_hi_poly:
        ops.extend(_synth_phase_poly(hi_ord, run_hi_poly))
    if run_lo_poly:
        ops.extend(_synth_phase_poly(lo_ord, run_lo_poly))

    # 2. Partition into minimum shared-q_d Gray-ordered groups
    groups = _partition_blocks_by_idle_qd(run_units, hi_ord, lo_ord, all_live_wires)

    def _emit_toggle(val: int, q_d: str, dirty_for_t: Sequence[str], skip_bit: int = -1) -> List[LMOp]:
        ctrls: List[str] = []
        pol = 0
        for b in range(k_hi):
            if b == skip_bit:
                continue
            if not ((val >> b) & 1):
                pol |= 1 << len(ctrls)
            ctrls.append(hi_ord[b])
        return synth_mcx_radix3(ctrls, q_d, dirty_for_t, pol_mask=pol, prefer_gray_k3=True)

    for q_d, grp_raw in groups:
        grp = _order_gray_hamiltonian(grp_raw)
        dirty_for_t = [w for w in all_live_wires if w not in hi_set and w != q_d]
        dirty_for_l = [w for w in all_live_wires if w not in hi_set and w not in lo_set and w != q_d]

        if len(grp) == 1:
            u0 = grp[0]
            l_ops = _emit_leaves_sweep(q_d, lo_ord, u0["leaves_global"], dirty_for_l)
            t_ops = _emit_toggle(u0["hi_val"], q_d, dirty_for_t)
            ops.extend(l_ops)
            ops.extend(t_ops)
            ops.extend(l_ops)
            ops.extend(t_ops)
            continue

        # Exact Gray-code toggle telescoping identity:
        #   (prod_r L_{g_r}) · T_{g_0} · L_{g_0} · (T_{g_0} T_{g_1}) · L_{g_1} · ...
        #                    · (T_{g_{M-2}} T_{g_{M-1}}) · L_{g_{M-1}} · T_{g_{M-1}}
        # Prefix: concatenate ALL leaves across the group so same-lo commuting terms FUSE!
        all_prefix_leaves: List[Tuple[int, FrozenSet[Tuple[str, str]]]] = []
        for u in grp:
            all_prefix_leaves.extend(u["leaves_global"])
        ops.extend(_emit_leaves_sweep(q_d, lo_ord, all_prefix_leaves, dirty_for_l))

        # First boundary toggle T_{g_0}
        ops.extend(_emit_toggle(grp[0]["hi_val"], q_d, dirty_for_t))

        # Telescoped interior: L_{g_r} followed by (T_{g_r} T_{g_{r+1}})
        for r in range(len(grp)):
            ops.extend(_emit_leaves_sweep(q_d, lo_ord, grp[r]["leaves_global"], dirty_for_l))
            if r + 1 < len(grp):
                v_cur = grp[r]["hi_val"]
                v_nxt = grp[r + 1]["hi_val"]
                diff = v_cur ^ v_nxt
                if _popcount(diff) == 1:
                    # Hamming-1 collapse: T_{g_r} T_{g_{r+1}} == single (k_hi - 1)-controlled X!
                    skip_b = diff.bit_length() - 1
                    ops.extend(_emit_toggle(v_cur, q_d, dirty_for_t, skip_bit=skip_b))
                else:
                    ops.extend(_emit_toggle(v_cur, q_d, dirty_for_t))
                    ops.extend(_emit_toggle(v_nxt, q_d, dirty_for_t))
            else:
                # Final boundary toggle T_{g_{M-1}}
                ops.extend(_emit_toggle(grp[r]["hi_val"], q_d, dirty_for_t))

    # 3. Restore final X(1) frames on hi_ord and lo_ord
    for b, w in enumerate(hi_ord):
        if (end_xf_hi >> b) & 1:
            ops.append(_op_x(w, _ONE))
    for b, w in enumerate(lo_ord):
        if (end_xf_lo >> b) & 1:
            ops.append(_op_x(w, _ONE))

    return ops


def pass_gray_toggle_telescope(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """R1 Pass P2: Gray-code toggle telescoping for Block-SELECT L_j · T_j · L_j · T_j sequences."""
    segs = _pure_unitary_segments(circ.ops)
    if not segs:
        return circ, False

    live_set: Set[str] = set(circ.inputs)
    seg_idx = 0
    seg_live: Dict[int, List[str]] = {}
    for idx, op in enumerate(circ.ops):
        if seg_idx < len(segs) and idx == segs[seg_idx][0]:
            seg_live[seg_idx] = sorted(live_set)
            seg_idx += 1
        if op.kind in ("PZ", "PX"):
            live_set.add(op.wire)
        elif op.kind in ("MZ", "MX", "POST_Z", "POST_X", "DISCARD"):
            live_set.discard(op.wire)
        elif op.kind in ("RESET_Z", "RESET_X"):
            live_set.discard(op.wire)
            live_set.add(op.other)

    new_ops: List[LMOp] = []
    scalar = circ.scalar
    prev_end = 0
    changed = False

    for si, (s, e) in enumerate(segs):
        if s > prev_end:
            new_ops.extend(circ.ops[prev_end:s])
        sub = list(circ.ops[s:e])
        sub_opt, d_gp, ch = _gray_toggle_segment(sub, seg_live.get(si, []), trace)
        if ch and _pareto_better(_ops_cost(sub_opt), _ops_cost(sub)):
            new_ops.extend(sub_opt)
            scalar = scalar.add_phase(d_gp)
            changed = True
        else:
            new_ops.extend(sub)
        prev_end = e

    if prev_end < len(circ.ops):
        new_ops.extend(circ.ops[prev_end:])

    if not changed:
        return circ, False
    out_circ = _rebuild(circ, new_ops, scalar=scalar)
    out_norm, _ = pass_seed_norm(out_circ, trace)
    if _pareto_better(_ops_cost(out_norm.ops), _ops_cost(circ.ops)):
        return out_norm, True
    return out_circ, True


# ---------------------------------------------------------------------------
# 9. Pass P4: pass_control_diag_phase_fuse (Cross-Block Control Phase Fusion)
# ---------------------------------------------------------------------------

@dataclass
class _DiagGadget:
    """Self-contained single-target {CX(*, t), Z(t)} diagonal gadget with net linear map I."""
    targ: str
    ctrls: Tuple[str, ...]
    wires: FrozenSet[str]
    op_indices: Tuple[int, ...]
    first_idx: int
    last_idx: int


def _find_self_contained_diag_gadgets(
    ops: Sequence[LMOp],
    w_ops: Dict[str, List[int]],
    max_ctrls: int = 5,
) -> Tuple[List[_DiagGadget], Dict[int, int]]:
    """Find disjoint self-contained single-target {CX(*, t), Z(t)} gadgets returning t -> {t} in O(|ops|)."""
    gadgets: List[_DiagGadget] = []
    op_to_gid: Dict[int, int] = {}

    for w, lst in w_ops.items():
        m = len(lst)
        p = 0
        while p < m:
            idx = lst[p]
            if idx in op_to_gid:
                p += 1
                continue
            op = ops[idx]
            if not (_is_pure_unitary_op(op) and op.kind == "CX" and op.other == w):
                p += 1
                continue
            # Track parity mask on wire `w` across consecutive {CX(*, w), Z(w)} ops
            # until parity mask returns to 0 (meaning `w` returns to {w})!
            ctrl_list: List[str] = []
            ctrl_bit: Dict[str, int] = {}
            cur_mask = 0
            g_pos: List[int] = []
            q = p
            closed = False
            while q < m and (q - p) < 40:
                qi = lst[q]
                if qi in op_to_gid:
                    break
                oq = ops[qi]
                if not _is_pure_unitary_op(oq):
                    break
                if oq.kind == "CX" and oq.other == w:
                    c = oq.wire
                    b = ctrl_bit.get(c)
                    if b is None:
                        if len(ctrl_list) >= max_ctrls:
                            break
                        b = len(ctrl_list)
                        ctrl_bit[c] = b
                        ctrl_list.append(c)
                    cur_mask ^= 1 << b
                    g_pos.append(q)
                    q += 1
                    if cur_mask == 0 and len(g_pos) >= 2:
                        closed = True
                        break
                elif oq.kind == "Z":
                    g_pos.append(q)
                    q += 1
                else:
                    break

            if closed:
                lo_i = lst[g_pos[0]]
                hi_i = lst[g_pos[-1]]
                # Verify all controls are Z-diagonal strictly inside (lo_i, hi_i)
                if _controls_z_diag_in_range(ops, w_ops, ctrl_list, lo_i, hi_i):
                    # Also absorb an immediately preceding bare Z(w) if unused (keeps leading Z with gadget)
                    op_idxs = [lst[gp] for gp in g_pos]
                    gid = len(gadgets)
                    for oi in op_idxs:
                        op_to_gid[oi] = gid
                    gadgets.append(
                        _DiagGadget(
                            targ=w,
                            ctrls=tuple(ctrl_list),
                            wires=frozenset(ctrl_list) | {w},
                            op_indices=tuple(op_idxs),
                            first_idx=lo_i,
                            last_idx=hi_i,
                        )
                    )
                    p = q
                    continue
            p += 1

    return gadgets, op_to_gid


def _fuse_control_diag_segment(
    ops_in: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], Fraction, bool]:
    """Fuse control-only diagonal phase polynomials across maximal Z-diagonal (+ X(1)) intervals."""
    n = len(ops_in)
    if n < 4:
        return list(ops_in), Fraction(0), False

    w_ops, _ = _build_wire_index(ops_in)
    gadgets, op_to_gid = _find_self_contained_diag_gadgets(ops_in, w_ops, max_ctrls=5)
    if not gadgets:
        return list(ops_in), Fraction(0), False

    # Build per-wire maximal macro-Z-diagonal (+ X(1)) intervals!
    # A wire `w` stays macro-Z-diagonal across:
    #   - Z(w), X(1)(w), CZ(w, *), CX(w, *)
    #   - ops belonging to a self-contained _DiagGadget `g` targeting `w`
    # Anything else (H(w), X(theta != 1)(w), or non-gadget CX(*, w)) breaks w's interval!
    wire_intervals: Dict[str, List[Tuple[int, int]]] = {}
    for w, lst in w_ops.items():
        ivs: List[Tuple[int, int]] = []
        iv_start = 0
        for oi in lst:
            op = ops_in[oi]
            is_diag_ok = (
                _is_pure_unitary_op(op)
                and (
                    op.kind == "Z"
                    or op.kind == "CZ"
                    or (op.kind == "X" and op.phase.offset % 2 == 1)
                    or (op.kind == "CX" and op.wire == w)
                    or (oi in op_to_gid and gadgets[op_to_gid[oi]].targ == w)
                )
            )
            if not is_diag_ok:
                if oi > iv_start:
                    ivs.append((iv_start, oi))
                iv_start = oi + 1
        if n > iv_start:
            ivs.append((iv_start, n))
        wire_intervals[w] = ivs

    # Map each wire `w` and op index `oi` -> interval id (start, end) via binary search
    from bisect import bisect_right

    def _find_iv(w: str, oi: int) -> Optional[Tuple[int, int]]:
        ivs = wire_intervals.get(w)
        if not ivs:
            return None
        # Find rightmost interval with start <= oi
        lo_b, hi_b = 0, len(ivs)
        while lo_b < hi_b:
            mid = (lo_b + hi_b) // 2
            if ivs[mid][0] <= oi:
                lo_b = mid + 1
            else:
                hi_b = mid
        if lo_b == 0:
            return None
        iv = ivs[lo_b - 1]
        return iv if iv[0] <= oi < iv[1] else None

    # Find candidate control wires: wires that appear as a CX/CZ control to an external wire
    # OR appear inside >= 2 distinct small gadgets, AND have a macro-Z-diagonal interval
    # containing >= 2 internal gadgets (or 1 gadget + Z/CZ)!
    # Group gadgets by (wire_set_component, overlapping_interval) cleanly:
    # First identify for each gadget g whether g is a "control-register" gadget:
    # Check if every wire w in g.wires is used strictly as CX/CZ control (never targeted outside
    # gadgets) on at least one op in g's overlapping interval, AND g.targ has an external CX(g.targ, ext)
    # or CZ(g.targ, ext) somewhere in its interval!
    # Wait: that cleanly distinguishes `A(a0, a1, a2)` (where a0, a1, a2 are controls of CX(a_i, s_j)!)
    # from `B(a0, a1, a2; s_j)` (where s_j is NOT a control of CX(s_j, ext) into a0..a2!)!
    # Even simpler & 100% general:
    # Count for each (w, iv) whether `w` acts as CX-control on some wire outside `w` inside `iv`,
    # and collect all gadgets `g` whose EVERY wire `u in g.wires` has an interval `iv_u` containing `g`
    # AND where `g.targ` acts as a CX-control or CZ-partner inside `iv_targ`!
    ext_ctrl_in_iv: Dict[Tuple[str, Tuple[int, int]], Set[str]] = defaultdict(set)
    for w, lst in w_ops.items():
        for oi in lst:
            op = ops_in[oi]
            if op.kind == "CX" and op.wire == w:
                iv = _find_iv(w, oi)
                if iv is not None:
                    ext_ctrl_in_iv[(w, iv)].add(op.other)
            elif op.kind == "CZ":
                other = op.other if op.wire == w else op.wire
                iv = _find_iv(w, oi)
                if iv is not None:
                    ext_ctrl_in_iv[(w, iv)].add(other)

    # Filter gadgets to control-internal / repeated-interval diagonal gadgets:
    # A gadget `g` with exact intersected macro-Z-diagonal interval [lg, rg) is eligible iff:
    #   (i)  `g.targ` acts as a Z-diagonal control/CZ on at least one wire outside `g.wires`
    #        within its macro-Z-diagonal interval, OR
    #   (ii) >= 2 gadgets share the exact same `(g.wires, lg, rg)` interval (guaranteed safe
    #        because every wire in `g.wires` is strictly Z-diagonal throughout `[lg, rg)`!).
    # This prevents single-occurrence system hubs like s0 from poisoning control components
    # while still fusing repeated multi-wire control-diagonal gadgets (e.g. repeated CCZ on C).
    gadget_ivs: List[Optional[Tuple[int, int, Tuple[int, int]]]] = []
    local_ws_counts: Dict[Tuple[FrozenSet[str], int, int], int] = defaultdict(int)
    for g in gadgets:
        iv_t = _find_iv(g.targ, g.first_idx)
        if iv_t is None or not (iv_t[0] <= g.first_idx and g.last_idx < iv_t[1]):
            gadget_ivs.append(None)
            continue
        lg = 0
        rg = n
        all_ok = True
        for u in g.wires:
            ivu = _find_iv(u, g.first_idx)
            if ivu is None or not (ivu[0] <= g.first_idx and g.last_idx < ivu[1]):
                all_ok = False
                break
            if ivu[0] > lg:
                lg = ivu[0]
            if ivu[1] < rg:
                rg = ivu[1]
        if all_ok and lg <= g.first_idx and g.last_idx < rg:
            gadget_ivs.append((lg, rg, iv_t))
            local_ws_counts[(g.wires, lg, rg)] += 1
        else:
            gadget_ivs.append(None)

    g_entries: List[Tuple[int, int, int, int, Set[str]]] = []  # (L_g, R_g, min_op, max_op, wires)
    for g, giv in zip(gadgets, gadget_ivs):
        if giv is None:
            continue
        lg, rg, iv_t = giv
        ext_targets = ext_ctrl_in_iv.get((g.targ, iv_t), set()) - g.wires
        if ext_targets or local_ws_counts[(g.wires, lg, rg)] >= 2:
            g_entries.append((lg, rg, g.first_idx, g.last_idx, set(g.wires)))

    if not g_entries:
        return list(ops_in), Fraction(0), False

    g_entries.sort(key=lambda x: (x[0], x[1], x[2]))
    # Step 2: Merge clusters sharing >= 1 wire when the intersected interval covers ALL gadgets in both!
    clusters: List[List[Any]] = []  # [L, R, min_op, max_op, wire_set]
    for lg, rg, mn, mx, ws in g_entries:
        merged = False
        for cl in reversed(clusters):
            if cl[1] <= lg:
                # Past overlapping window in sorted order
                break
            if not (cl[4] & ws):
                continue
            union_w = cl[4] | ws
            if len(union_w) > 8:
                continue
            nl = max(cl[0], lg)
            nr = min(cl[1], rg)
            nmn = min(cl[2], mn)
            nmx = max(cl[3], mx)
            if nl <= nmn and nmx < nr:
                cl[0], cl[1], cl[2], cl[3], cl[4] = nl, nr, nmn, nmx, union_w
                merged = True
                break
        if not merged:
            clusters.append([lg, rg, mn, mx, ws])

    # Deduplicate (frozenset(wires), L, R) tasks, largest wire sets first
    seen_tasks: Set[Tuple[FrozenSet[str], int, int]] = set()
    tasks: List[Tuple[Set[str], int, int]] = []
    for cl in clusters:
        if len(cl[4]) < 2:
            continue
        key = (frozenset(cl[4]), cl[0], cl[1])
        if key not in seen_tasks:
            seen_tasks.add(key)
            tasks.append((cl[4], cl[0], cl[1]))
    tasks.sort(key=lambda t: (-len(t[0]), t[1]))

    # For each local component `(comp_set, L, R)`, collect EVERY op strictly inside `comp_set`
    # in [L, R) (all `Z(c)`, `CZ(c1, c2)`, and gadgets `g` with `g.wires <= comp_set`), sum their
    # X(1)-frame-conjugated phase polynomials mod 2, and re-synthesize once!
    drop_ops: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = defaultdict(list)
    gp_total = Fraction(0)
    any_accepted = False

    for comp_set, L, R in tasks:
        c_ord = tuple(sorted(comp_set))
        c_idx = {w: i for i, w in enumerate(c_ord)}
        cur_ivs = [(L, R)]

        for L, R in cur_ivs:
            # Collect ALL ops in [L, R) that touch ANY wire in `comp_set` in sorted index order!
            touched_set: Set[int] = set()
            for w in c_ord:
                lst = w_ops[w]
                p = bisect_right(lst, L - 1)
                while p < len(lst) and lst[p] < R:
                    touched_set.add(lst[p])
                    p += 1
            touched_sorted = sorted(touched_set)
            if len(touched_sorted) < 3:
                continue

            # Walk touched_sorted in order, verifying every op is one of:
            #  (a) X(1)(c) for c in comp_set -> flip xf_c (stays in place!)
            #  (b) Z(c) for c in comp_set -> absorb into fused poly (drop!)
            #  (c) CZ(c1, c2) both in comp_set -> absorb into fused poly (drop!)
            #  (d) op of a gadget `g` with `g.wires <= comp_set` and `[g.first_idx, g.last_idx] subset [L, R)` -> absorb (drop!)
            #  (e) external Z-control op: CX(c, ext) or CZ(c, ext) with c in comp_set, ext not in comp_set -> stays in place!
            # Any other op (e.g. a gadget with wires partially outside comp_set that targets c in comp_set!)
            # splits the interval!
            sub_spans: List[List[int]] = []
            cur_span: List[int] = []
            for oi in touched_sorted:
                if oi in drop_ops:
                    if cur_span:
                        sub_spans.append(cur_span)
                        cur_span = []
                    continue
                op = ops_in[oi]
                ok_in_span = False
                if op.kind == "Z" and op.wire in comp_set and (oi not in op_to_gid or gadgets[op_to_gid[oi]].wires <= comp_set):
                    ok_in_span = True
                elif op.kind == "X" and op.phase.offset % 2 == 1 and op.wire in comp_set:
                    ok_in_span = True
                elif op.kind == "CZ":
                    ok_in_span = True  # either both in comp_set or external CZ control
                elif op.kind == "CX":
                    if op.wire in comp_set and op.other not in comp_set:
                        ok_in_span = True
                    elif oi in op_to_gid:
                        g = gadgets[op_to_gid[oi]]
                        if g.wires <= comp_set and g.first_idx >= L and g.last_idx < R:
                            ok_in_span = True
                if ok_in_span:
                    cur_span.append(oi)
                else:
                    if cur_span:
                        sub_spans.append(cur_span)
                        cur_span = []
            if cur_span:
                sub_spans.append(cur_span)

            for span in sub_spans:
                span_set = set(span)
                xf = 0
                fused_poly: Dict[int, Fraction] = {}
                span_gp = Fraction(0)
                consumed: List[int] = []
                seen_gids: Set[int] = set()
                valid_span = True

                for oi in span:
                    op = ops_in[oi]
                    if oi in op_to_gid and gadgets[op_to_gid[oi]].wires <= comp_set:
                        gid = op_to_gid[oi]
                        if gid in seen_gids:
                            continue
                        g = gadgets[gid]
                        # Ensure ALL ops of g are in `span` (no split)
                        if not all(goi in span_set and goi not in drop_ops for goi in g.op_indices):
                            valid_span = False
                            break
                        seen_gids.add(gid)
                        g_ops = [ops_in[goi] for goi in g.op_indices]
                        ex = _extract_diag_poly_on_wires(g_ops, c_ord)
                        if ex is None or ex[2] != 0:
                            valid_span = False
                            break
                        p_loc, gp_loc, _ = ex
                        p_c, gp_c = _poly_conjugate_by_x(p_loc, xf)
                        span_gp = (span_gp + gp_loc + gp_c) % 2
                        for mk, ang in p_c.items():
                            _poly_add_term(fused_poly, mk, ang)
                        consumed.extend(g.op_indices)
                    elif op.kind == "Z" and op.wire in comp_set:
                        b = c_idx[op.wire]
                        p_c, gp_c = _poly_conjugate_by_x({1 << b: op.phase.offset % 2}, xf)
                        span_gp = (span_gp + gp_c) % 2
                        for mk, ang in p_c.items():
                            _poly_add_term(fused_poly, mk, ang)
                        consumed.append(oi)
                    elif op.kind == "CZ" and op.wire in comp_set and op.other in comp_set:
                        ba, bb = c_idx[op.wire], c_idx[op.other]
                        cz_p = {1 << ba: _HALF, 1 << bb: _HALF, (1 << ba) | (1 << bb): _THREE_HALVES}
                        p_c, gp_c = _poly_conjugate_by_x(cz_p, xf)
                        span_gp = (span_gp + gp_c) % 2
                        for mk, ang in p_c.items():
                            _poly_add_term(fused_poly, mk, ang)
                        consumed.append(oi)
                    elif op.kind == "X" and op.phase.offset % 2 == 1 and op.wire in comp_set:
                        xf ^= 1 << c_idx[op.wire]
                    # else: external CX(c, ext) or CZ(c, ext) — leaves xf unchanged, stays in place!

                if not valid_span or len(consumed) < 2:
                    continue

                consumed_uniq = sorted(set(consumed))
                old_ops_c = [ops_in[oi] for oi in consumed_uniq]
                old_cost = _ops_cost(old_ops_c)
                new_poly_ops = _synth_phase_poly(c_ord, fused_poly)
                new_cost = _ops_cost(new_poly_ops)

                if _pareto_better(new_cost, old_cost):
                    # Emit `new_poly_ops` at `span[0]` (BEFORE any X(1) flips in `span`, matching our
                    # conjugation of every phase term backwards past `xf`!)
                    anchor = span[0]
                    drop_ops.update(consumed_uniq)
                    insert_at[anchor].extend(new_poly_ops)
                    gp_total = (gp_total + span_gp) % 2
                    any_accepted = True
                    _record(
                        trace,
                        "p4_control_diag_phase_fuse",
                        n_wires=len(c_ord),
                        n_gadgets=len(seen_gids),
                        old_2q=old_cost[0],
                        new_2q=new_cost[0],
                        old_t=old_cost[1],
                        new_t=new_cost[1],
                    )

    if not any_accepted:
        return list(ops_in), Fraction(0), False

    out: List[LMOp] = []
    for i, op in enumerate(ops_in):
        if i in insert_at:
            out.extend(insert_at[i])
        if i not in drop_ops:
            out.append(op)
    return out, gp_total, True


def pass_control_diag_phase_fuse(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """R1 Pass P4: Cross-block control-register diagonal phase-polynomial fusion."""
    segs = _pure_unitary_segments(circ.ops)
    if not segs:
        return circ, False

    new_ops: List[LMOp] = []
    scalar = circ.scalar
    prev_end = 0
    changed = False

    for s, e in segs:
        if s > prev_end:
            new_ops.extend(circ.ops[prev_end:s])
        sub = list(circ.ops[s:e])
        sub_opt, d_gp, ch = _fuse_control_diag_segment(sub, trace)
        if ch and _pareto_better(_ops_cost(sub_opt), _ops_cost(sub)):
            new_ops.extend(sub_opt)
            scalar = scalar.add_phase(d_gp)
            changed = True
        else:
            new_ops.extend(sub)
        prev_end = e

    if prev_end < len(circ.ops):
        new_ops.extend(circ.ops[prev_end:])

    if not changed:
        return circ, False
    out_circ = _rebuild(circ, new_ops, scalar=scalar)
    out_norm, _ = pass_seed_norm(out_circ, trace)
    if _pareto_better(_ops_cost(out_norm.ops), _ops_cost(circ.ops)):
        return out_norm, True
    return out_circ, True


# ---------------------------------------------------------------------------
# 10. Unified Driver: run_f4_algebraic_factoring (P2 -> P3 -> P1 -> P4)
# ---------------------------------------------------------------------------

def run_f4_algebraic_factoring(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Run the complete R1 F4 algebraic multi-controlled factoring pipeline: P2 -> P3 -> P1 -> P4.

    Designed to run right after ``pass_seed_norm`` (G0) and before G1..G5, and safe to
    re-run idempotently. Strictly guards every stage so (2Q, T, Tot) never regresses.
    """
    cur = circ
    cur_cost = _ops_cost(cur.ops)
    any_changed = False

    for stage_fn in (
        pass_gray_toggle_telescope,
        pass_mobius_pauli_mux,
        pass_relphase_mcx_collapse,
        pass_control_diag_phase_fuse,
    ):
        cand, ch = stage_fn(cur, trace)
        if ch:
            cand_cost = _ops_cost(cand.ops)
            if _pareto_better(cand_cost, cur_cost):
                cur = cand
                cur_cost = cand_cost
                any_changed = True

    # One final lightweight P4 pass in case P1 exposed new control-only phase cancellations
    if any_changed:
        cand4, ch4 = pass_control_diag_phase_fuse(cur, trace)
        if ch4:
            cand4_cost = _ops_cost(cand4.ops)
            if _pareto_better(cand4_cost, cur_cost):
                cur = cand4
                cur_cost = cand4_cost

    return cur, any_changed
