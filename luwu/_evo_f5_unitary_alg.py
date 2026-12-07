"""F5 Purely-Unitary Algebraic Synthesis & Scheduling Passes (LuWu).

Implements three 100% general, algebraically exact, zero-hardcoding purely-unitary
passes operating strictly on maximal pure-unitary islands (`cond is None`,
`phase.is_const()`, pure `{Z, X, H, CX, CZ}`) and outputting 100% purely unitary
circuits (`meas_count == 0`, `prep_count == 0`, `discard_count == 0`,
`feedforward_ops == 0`, zero ancillas added):

  1. :func:`pass_commuting_pauli_venn_tree`:
     Exact inverse Clifford Heisenberg-frame extraction -> mutual-commutation &
     diagonal/1Q residual check -> Venn-Atom Symplectic Quotient (1-axis balanced
     binary CNOT trees + 2-/3-axis even `3k-2` / odd `3k` parallel split trees) ->
     pure-Z/pure-X block-preserving symplectic tiny core synthesis -> mirrored
     exact uncomputation + residual Clifford + 1Q Euler folding.

  2. :func:`pass_z_epoch_critical_schedule_and_euler1q`:
     Atomic `RZZ(u, v, p) = CX(u, v) Z(v, p) CX(u, v)` & `CZ` extraction ->
     per-wire Z-diagonal epoch partitioning across barriers (`H`, `X`, non-gadget
     `CX`) -> intra-epoch `Z` & duplicate `CZ`/`RZZ` fusion -> exact backward
     Lawler critical-path epoch-barrier DAG scheduling into disjoint-wire
     matching layers -> smart epoch-boundary `Z` placement & exact contiguous 1Q
     Euler folding via `_best_euler_1q_ops` with exact global-phase tracking.

  3. :func:`pass_greedy_symplectic_clifford_island`:
     Pure-Python (zero Qiskit dependency) Bravyi-Latone-Maslov greedy
     2Q-minimizing symplectic Clifford synthesis for maximal pure-unitary
     Clifford islands (`t_count == 0`, `two_qubit >= 4`, `3 <= n_wires <= max_qubits`),
     evaluating canonical + deterministic 16-permutation pool + adjoint-inverse,
     both right-Pauli and left-Pauli placement, local `CX <-> H-CZ-H` 1Q-reducing
     flips + exact `_best_euler_1q_ops` folding, guarded by an exact O(n^3)
     symplectic tableau + Pauli-phase verification check.
"""

from __future__ import annotations

import cmath
from collections import deque
from fractions import Fraction
import math
import random
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from .linear_map_ir import (
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    snap_angle_to_fraction,
)
from .linear_map_passes_core import (
    _MAT2_H,
    _MAT2_ID,
    _best_euler_1q_ops,
    _euler_xzx_ops,
    _euler_zxz_ops,
    _exp_ipi,
    _mm2,
    _op_mat2,
    _popcount,
    _snap_pi,
)

__all__ = [
    "pass_commuting_pauli_venn_tree",
    "pass_z_epoch_critical_schedule_and_euler1q",
    "pass_greedy_symplectic_clifford_island",
]

_ZERO_PHASE = AffinePhase(Fraction(0))
_HALF = Fraction(1, 2)
_ONE = Fraction(1, 1)
_THREE_HALVES = Fraction(3, 2)
_UNITARY_1Q_KINDS: FrozenSet[str] = frozenset({"Z", "X", "H"})
_UNITARY_2Q_KINDS: FrozenSet[str] = frozenset({"CX", "CZ"})
_UNITARY_KINDS: FrozenSet[str] = _UNITARY_1Q_KINDS | _UNITARY_2Q_KINDS


# ---------------------------------------------------------------------------
# Shared Helpers: Pure-Unitary Island Extraction, 1Q Folding & Global Phase
# ---------------------------------------------------------------------------

def _record(trace: Optional[List[Dict[str, Any]]], rule: str, detail: Any = None) -> None:
    if trace is not None:
        entry: Dict[str, Any] = {"rule": rule}
        if detail is not None:
            entry["detail"] = detail
        trace.append(entry)


def _is_pure_unitary_op(op: LMOp) -> bool:
    return (
        op.kind in _UNITARY_KINDS
        and op.cond is None
        and op.phase.is_const()
    )


def _is_clifford_pure_op(op: LMOp) -> bool:
    if not _is_pure_unitary_op(op):
        return False
    if op.kind in ("H", "CX", "CZ"):
        return True
    return (op.phase.offset * 2).denominator == 1


def _rebuild_circuit(
    circ: LinearMapCircuit,
    ops: Sequence[LMOp],
    scalar: LinearMapScalar,
) -> LinearMapCircuit:
    return LinearMapCircuit(
        inputs=circ.inputs,
        ops=tuple(ops),
        outputs=circ.outputs,
        classical_outputs=circ.classical_outputs,
        classical_map=dict(circ.classical_map),
        scalar=scalar,
        regime=circ.regime,
        metadata=dict(circ.metadata),
    )


def _inv_pure_op(op: LMOp) -> LMOp:
    if op.kind in ("Z", "X"):
        return LMOp(op.kind, op.wire, "", AffinePhase((-op.phase.offset) % 2), None)
    return op


def _split_unitary_run_components(
    run: Sequence[LMOp],
) -> List[Tuple[Tuple[str, ...], List[LMOp]]]:
    """Split a contiguous pure-unitary op slice into wire-connected components."""
    parent: Dict[str, str] = {}
    wire_first_seen: List[str] = []

    def _find(x: str) -> str:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    for op in run:
        w0 = op.wire
        if w0 not in parent:
            parent[w0] = w0
            wire_first_seen.append(w0)
        if op.kind in _UNITARY_2Q_KINDS:
            w1 = op.other
            if w1 not in parent:
                parent[w1] = w1
                wire_first_seen.append(w1)
            r0, r1 = _find(w0), _find(w1)
            if r0 != r1:
                parent[r1] = r0

    comp_wires: Dict[str, List[str]] = {}
    for w in wire_first_seen:
        comp_wires.setdefault(_find(w), []).append(w)

    comp_ops: Dict[str, List[LMOp]] = {}
    comp_order: List[str] = []
    seen_roots: Set[str] = set()
    for op in run:
        r = _find(op.wire)
        if r not in seen_roots:
            seen_roots.add(r)
            comp_order.append(r)
        comp_ops.setdefault(r, []).append(op)

    return [(tuple(comp_wires[r]), comp_ops[r]) for r in comp_order]


def _best_1q_ops_exact(
    wire: str,
    u: Tuple[complex, complex, complex, complex],
) -> Optional[Tuple[List[LMOp], Fraction]]:
    """Minimal-(non_clifford, gate_count) exact 1Q synthesis including dual Euler branches & H-forms.

    Evaluates `_best_euler_1q_ops`, the dual reflected Euler branches
    (`Z(c+1); X(2-b); Z(a+1)` and `X(c+1); Z(2-b); X(a+1)` which eliminate `Z(1)`/`X(1)`
    factors, e.g. `Z(a) H S -> e^{i*pi/4} Z(a-1/2) X(3/2)`), and 2-gate `H` forms,
    verifying every candidate against `u` to `< 1e-11`.
    """
    cands: List[Tuple[List[LMOp], Fraction]] = []

    def _try_add(ops_c: List[LMOp], g: Fraction) -> None:
        g_mod = g % 2
        rec = _MAT2_ID
        for sop in ops_c:
            rec = _mm2(_op_mat2(sop), rec)
        gp = _exp_ipi(g_mod)
        if max(abs(gp * rec[k] - u[k]) for k in range(4)) < 1e-11:
            cands.append((ops_c, g_mod))

    def _add_with_dual(res: Optional[Tuple[List[LMOp], Fraction]]) -> None:
        if res is None:
            return
        b_ops, b_g = res
        cands.append((b_ops, b_g % 2))
        if len(b_ops) == 3 and b_ops[0].kind == b_ops[2].kind and b_ops[0].kind in ("Z", "X"):
            outer_k = b_ops[0].kind
            mid_k = b_ops[1].kind
            if mid_k in ("Z", "X") and mid_k != outer_k:
                c_ang = (b_ops[0].phase.offset + _ONE) % 2
                b_ang = b_ops[1].phase.offset % 2
                a_ang = (b_ops[2].phase.offset + _ONE) % 2
                dual_ops: List[LMOp] = []
                if c_ang != 0:
                    dual_ops.append(LMOp(outer_k, wire, "", AffinePhase(c_ang)))
                if (-b_ang) % 2 != 0:
                    dual_ops.append(LMOp(mid_k, wire, "", AffinePhase((-b_ang) % 2)))
                if a_ang != 0:
                    dual_ops.append(LMOp(outer_k, wire, "", AffinePhase(a_ang)))
                _try_add(dual_ops, (b_g + b_ang) % 2)

    base = _best_euler_1q_ops(wire, u)
    if base is not None:
        cands.append(base)
    _add_with_dual(_euler_zxz_ops(wire, u))
    _add_with_dual(_euler_xzx_ops(wire, u))

    # Also check ZXZ / XZX dual directly on raw _euler_zxz_ops / _euler_xzx_ops via H-conjugation
    # 1) circuit [Z(a), H] -> matrix H @ Z(a) => H @ u = Z(a)
    hu = _mm2(_MAT2_H, u)
    if abs(hu[1]) < 1e-11 and abs(hu[2]) < 1e-11:
        g = _snap_pi(cmath.phase(hu[0]))
        a = _snap_pi(cmath.phase(hu[3]) - cmath.phase(hu[0]))
        ops_c = ([] if a == 0 else [LMOp("Z", wire, "", AffinePhase(a))]) + [LMOp("H", wire)]
        _try_add(ops_c, g)
    # 2) circuit [H, Z(a)] -> matrix Z(a) @ H => u @ H = Z(a)
    uh = _mm2(u, _MAT2_H)
    if abs(uh[1]) < 1e-11 and abs(uh[2]) < 1e-11:
        g = _snap_pi(cmath.phase(uh[0]))
        a = _snap_pi(cmath.phase(uh[3]) - cmath.phase(uh[0]))
        ops_c = [LMOp("H", wire)] + ([] if a == 0 else [LMOp("Z", wire, "", AffinePhase(a))])
        _try_add(ops_c, g)

    if not cands:
        return None
    return min(
        cands,
        key=lambda item: (
            sum(1 for op in item[0] if not op.phase.is_clifford()),
            len(item[0]),
        ),
    )


def _fold_1q_runs_in_island(
    ops: Sequence[LMOp],
) -> Tuple[List[LMOp], Fraction, bool]:
    """Fold every contiguous const-1Q run per wire between 2Q gates via `_best_1q_ops_exact`.

    Preserves exact 2Q topology and tracks exact global phase.
    Only replaces a 1Q run when `(non_clifford, gate_count)` strictly decreases
    (or drops zero-phase identity ops).
    """
    out: List[LMOp] = []
    pending: Dict[str, List[LMOp]] = {}
    gp_acc = Fraction(0)
    changed = False

    def _flush(w: str) -> None:
        nonlocal gp_acc, changed
        run = pending.pop(w, None)
        if not run:
            return
        # Drop trivial zero-phase Z/X ops
        cleaned = [op for op in run if not (op.kind in ("Z", "X") and op.phase.is_zero())]
        if len(cleaned) != len(run):
            changed = True
        if not cleaned:
            return
        if len(cleaned) == 1:
            out.append(cleaned[0])
            return
        u = _MAT2_ID
        for sop in cleaned:
            u = _mm2(_op_mat2(sop), u)
        old_nc = sum(1 for sop in cleaned if not sop.phase.is_clifford())
        old_key = (old_nc, len(cleaned))
        res = _best_1q_ops_exact(w, u)
        if res is not None:
            new_ops, g = res
            new_nc = sum(1 for sop in new_ops if not sop.phase.is_clifford())
            if (new_nc, len(new_ops)) < old_key:
                out.extend(new_ops)
                gp_acc = (gp_acc + g) % 2
                changed = True
                return
        out.extend(cleaned)

    for op in ops:
        if op.kind in _UNITARY_1Q_KINDS:
            pending.setdefault(op.wire, []).append(op)
        else:
            _flush(op.wire)
            _flush(op.other)
            out.append(op)

    for w in list(pending.keys()):
        _flush(w)

    return out, gp_acc, changed


def _island_stats(wires: Tuple[str, ...], ops: Sequence[LMOp]) -> Dict[str, Any]:
    return compute_stats(
        LinearMapCircuit(inputs=wires, ops=tuple(ops), outputs=wires)
    )


def _apply_pure_op_ket(
    op: LMOp,
    w2i: Dict[str, int],
    ket: np.ndarray,
) -> np.ndarray:
    """Apply a single pure unitary LMOp to a ket tensor of shape `(2,) * n`."""
    kind = op.kind
    if kind == "Z":
        c = _exp_ipi(op.phase.offset)
        if c == 1.0 + 0.0j:
            return ket
        idx = w2i[op.wire]
        sl = [slice(None)] * ket.ndim
        sl[idx] = 1
        ket[tuple(sl)] *= c
        return ket
    if kind == "X":
        p = op.phase.offset
        c = _exp_ipi(p)
        if c == 1.0 + 0.0j:
            return ket
        idx = w2i[op.wire]
        if c == -1.0 + 0.0j:
            sl0 = [slice(None)] * ket.ndim
            sl1 = [slice(None)] * ket.ndim
            sl0[idx] = 0
            sl1[idx] = 1
            t0, t1 = tuple(sl0), tuple(sl1)
            tmp = ket[t0].copy()
            ket[t0] = ket[t1]
            ket[t1] = tmp
            return ket
        a = 0.5 * (1.0 + c)
        b = 0.5 * (1.0 - c)
        u = np.array([[a, b], [b, a]], dtype=np.complex128)
        ket = np.tensordot(u, ket, axes=([1], [idx]))
        return np.moveaxis(ket, 0, idx)
    if kind == "H":
        idx = w2i[op.wire]
        inv_s2 = 1.0 / math.sqrt(2.0)
        h = np.array([[inv_s2, inv_s2], [inv_s2, -inv_s2]], dtype=np.complex128)
        ket = np.tensordot(h, ket, axes=([1], [idx]))
        return np.moveaxis(ket, 0, idx)
    if kind == "CZ":
        ia = w2i[op.wire]
        ib = w2i[op.other]
        sl = [slice(None)] * ket.ndim
        sl[ia] = 1
        sl[ib] = 1
        ket[tuple(sl)] *= -1.0
        return ket
    if kind == "CX":
        ic = w2i[op.wire]
        it = w2i[op.other]
        sl0 = [slice(None)] * ket.ndim
        sl1 = [slice(None)] * ket.ndim
        sl0[ic] = 1
        sl0[it] = 0
        sl1[ic] = 1
        sl1[it] = 1
        t0, t1 = tuple(sl0), tuple(sl1)
        tmp = ket[t0].copy()
        ket[t0] = ket[t1]
        ket[t1] = tmp
        return ket
    raise ValueError(f"Unsupported op kind: {kind!r}")


def _align_global_phase_ket(
    wires: Tuple[str, ...],
    orig_ops: Sequence[LMOp],
    synth_ops: Sequence[LMOp],
    *,
    tol: float = 1e-10,
) -> Optional[Fraction]:
    """Compute exact global phase `alpha` such that `orig_ops == exp(i*pi*alpha) * synth_ops`
    by propagating `|0...0>` through `synth_ops^dagger @ orig_ops`.

    Returns `None` if `|amp[0]|` deviates from 1 beyond `tol` or cannot be snapped cleanly.
    """
    n = len(wires)
    w2i = {w: i for i, w in enumerate(wires)}
    ket = np.zeros(1 << n, dtype=np.complex128)
    ket[0] = 1.0 + 0.0j
    ket = ket.reshape((2,) * n)
    for op in orig_ops:
        ket = _apply_pure_op_ket(op, w2i, ket)
    for op in reversed(synth_ops):
        ket = _apply_pure_op_ket(_inv_pure_op(op), w2i, ket)
    amp = complex(ket.reshape(-1)[0])
    if abs(abs(amp) - 1.0) > tol:
        return None
    ang_rad = cmath.phase(amp)
    if abs(ang_rad) < 1e-13:
        return Fraction(0)
    snapped = snap_angle_to_fraction(ang_rad, max_denom=10**12, tol=1e-12) % 2
    if abs(_exp_ipi(snapped) - amp) > tol:
        return None
    return snapped


# ---------------------------------------------------------------------------
# Exact Hermitian Pauli & Clifford Conjugation Engine (Big-Int Bitmasks)
# ---------------------------------------------------------------------------

def _pauli_mul_phase_mod4(x1: int, z1: int, x2: int, z2: int) -> int:
    """Return k in {0, 1, 2, 3} such that P(x1, z1) * P(x2, z2) = i^k * P(x1^x2, z1^z2),
    where P(x, z) = i^pop(x&z) X^x Z^z is the canonical Hermitian Pauli tensor product.
    """
    return (
        _popcount(x1 & z1)
        + _popcount(x2 & z2)
        + 2 * _popcount(z1 & x2)
        - _popcount((x1 ^ x2) & (z1 ^ z2))
    ) & 3


def _mul_commuting_paulis(
    x1: int, z1: int, s1: int,
    x2: int, z2: int, s2: int,
) -> Tuple[int, int, int]:
    """Multiply two commuting signed Hermitian Paulis (-1)^s1 P(x1,z1) * (-1)^s2 P(x2,z2)."""
    k = _pauli_mul_phase_mod4(x1, z1, x2, z2)
    return x1 ^ x2, z1 ^ z2, s1 ^ s2 ^ (k >> 1)


def _mul_anticommuting_paulis(
    x1: int, z1: int, s1: int,
    x2: int, z2: int, s2: int,
    i_sign: int,
) -> Tuple[int, int, int]:
    """Compute (i_sign * i) * (-1)^s1 P(x1,z1) * (-1)^s2 P(x2,z2) for anticommuting Paulis.

    `i_sign = +1` multiplies by `+i`; `i_sign = -1` multiplies by `-i`.
    """
    k = _pauli_mul_phase_mod4(x1, z1, x2, z2)
    add = 1 if i_sign > 0 else 3
    tot = (k + add) & 3
    return x1 ^ x2, z1 ^ z2, s1 ^ s2 ^ (tot >> 1)


def _conj_pauli_by_clifford_gate(
    kind: str,
    a: int,
    b: int,
    phase: Fraction,
    x: int,
    z: int,
    s: int,
) -> Tuple[int, int, int]:
    """Exact forward conjugation `g * ((-1)^s P(x, z)) * g^dagger` for any Clifford gate `g`."""
    ba = 1 << a
    xa = (x >> a) & 1
    za = (z >> a) & 1

    if kind == "H":
        if xa and za:
            s ^= 1
        if xa != za:
            x ^= ba
            z ^= ba
        return x, z, s

    if kind == "Z":
        p = phase % 2
        if p == _ONE:
            if xa:
                s ^= 1
            return x, z, s
        if p == _HALF:  # S: S X S^dag = +Y, S Y S^dag = -X
            if xa:
                if za:
                    s ^= 1
                z ^= ba
            return x, z, s
        if p == _THREE_HALVES:  # Sdg: S^dag X S = -Y, S^dag Y S = +X
            if xa:
                if not za:
                    s ^= 1
                z ^= ba
            return x, z, s
        return x, z, s

    if kind == "X":
        p = phase % 2
        if p == _ONE:
            if za:
                s ^= 1
            return x, z, s
        if p == _HALF:  # SX: SX Z SX^dag = -Y, SX Y SX^dag = +Z
            if za:
                if not xa:
                    s ^= 1
                x ^= ba
            return x, z, s
        if p == _THREE_HALVES:  # SXdg: SX^dag Z SX = +Y, SX^dag Y SX = -Z
            if za:
                if xa:
                    s ^= 1
                x ^= ba
            return x, z, s
        return x, z, s

    if kind == "CX":
        bb = 1 << b
        xb = (x >> b) & 1
        zb = (z >> b) & 1
        if xa and zb and ((xb ^ za ^ 1) & 1):
            s ^= 1
        if xa:
            x ^= bb
        if zb:
            z ^= ba
        return x, z, s

    if kind == "CZ":
        bb = 1 << b
        xb = (x >> b) & 1
        zb = (z >> b) & 1
        if xa and xb and (za ^ zb):
            s ^= 1
        if xa:
            z ^= bb
        if xb:
            z ^= ba
        return x, z, s

    raise ValueError(f"Unsupported Clifford gate kind: {kind!r}")


def _paulis_commute(x1: int, z1: int, x2: int, z2: int) -> bool:
    return ((_popcount(x1 & z2) ^ _popcount(z1 & x2)) & 1) == 0


# ---------------------------------------------------------------------------
# Precomputed Exact 24-Entry 1Q Clifford Lookup Table
# ---------------------------------------------------------------------------

def _build_1q_clifford_inv_table() -> Dict[Tuple[int, int, int, int, int, int], Tuple[Tuple[str, Fraction], ...]]:
    """Map `(x_X, z_X, s_X, x_Z, z_Z, s_Z)` for `C^dag X C`, `C^dag Z C` -> shortest gate list for `C`."""
    # Generate all 24 1Q Cliffords via BFS over generators {H, S, Sdg, Z, SX, SXdg, X}
    # State key = (x_X, z_X, s_X, x_Z, z_Z, s_Z) representing C^dag X C and C^dag Z C.
    # When we append gate g on the left of C (C_new = g C), C_new^dag O C_new = C^dag (g^dag O g) C.
    # Easier: simulate C directly on (X, Z) forward: C X C^dag, C Z C^dag; then C^dag's forward IS C's inverse!
    # So track BOTH forward and inverse, or simply build C in circuit order [g_1, ..., g_k] (matrix g_k ... g_1):
    # C^dag O C = g_1^dag ... g_k^dag O g_k ... g_1!
    # If we prepend g on the RIGHT (C_new = C g), C_new^dag O C_new = g^dag (C^dag O C) g!
    gens: List[Tuple[str, Fraction]] = [
        ("H", Fraction(0)),
        ("Z", _HALF),
        ("Z", _THREE_HALVES),
        ("Z", _ONE),
        ("X", _HALF),
        ("X", _THREE_HALVES),
        ("X", _ONE),
    ]

    def _inv_g(g: Tuple[str, Fraction]) -> Tuple[str, Fraction]:
        k, p = g
        if k in ("Z", "X"):
            return (k, (-p) % 2)
        return g

    init = (1, 0, 0, 0, 1, 0)
    table: Dict[Tuple[int, int, int, int, int, int], Tuple[Tuple[str, Fraction], ...]] = {init: ()}
    q: deque[Tuple[Tuple[int, int, int, int, int, int], Tuple[Tuple[str, Fraction], ...]]] = deque([(init, ())])
    while q:
        st, ops = q.popleft()
        xx, zx, sx, xz, zz, sz = st
        for g in gens:
            # Prepend g in circuit order: C_new = C @ g => C_new^dag O C_new = g^dag (C^dag O C) g
            ig_k, ig_p = _inv_g(g)
            nxx, nzx, nsx = _conj_pauli_by_clifford_gate(ig_k, 0, -1, ig_p, xx, zx, sx)
            nxz, nzz, nsz = _conj_pauli_by_clifford_gate(ig_k, 0, -1, ig_p, xz, zz, sz)
            nst = (nxx, nzx, nsx, nxz, nzz, nsz)
            if nst not in table:
                nops = (g,) + ops
                table[nst] = nops
                q.append((nst, nops))
    assert len(table) == 24, f"Expected 24 1Q Cliffords, got {len(table)}"
    return table


_CLIFFORD_1Q_INV_TABLE = _build_1q_clifford_inv_table()


# ---------------------------------------------------------------------------
# PASS 1: Purely-Unitary Venn-Atom Commuting Pauli Tree Synthesis
# ---------------------------------------------------------------------------

def _update_inv_heisenberg_frame(
    op: LMOp,
    w2i: Dict[str, int],
    x_x: List[int], z_x: List[int], s_x: List[int],
    x_z: List[int], z_z: List[int], s_z: List[int],
) -> None:
    """Update `X_frame[q] = F^dag X_q F`, `Z_frame[q] = F^dag Z_q F` for `F <- op * F`."""
    kind = op.kind
    a = w2i[op.wire]
    if kind == "H":
        x_x[a], x_z[a] = x_z[a], x_x[a]
        z_x[a], z_z[a] = z_z[a], z_x[a]
        s_x[a], s_z[a] = s_z[a], s_x[a]
        return
    if kind == "Z":
        p = op.phase.offset % 2
        if p == _ONE:
            s_x[a] ^= 1
        elif p == _HALF:  # S^dag X S = -Y = -i X Z
            x_x[a], z_x[a], s_x[a] = _mul_anticommuting_paulis(
                x_x[a], z_x[a], s_x[a], x_z[a], z_z[a], s_z[a], -1
            )
        elif p == _THREE_HALVES:  # S X S^dag = +Y = +i X Z
            x_x[a], z_x[a], s_x[a] = _mul_anticommuting_paulis(
                x_x[a], z_x[a], s_x[a], x_z[a], z_z[a], s_z[a], +1
            )
        return
    if kind == "X":
        p = op.phase.offset % 2
        if p == _ONE:
            s_z[a] ^= 1
        elif p == _HALF:  # SX^dag Z SX = +Y = +i X Z
            x_z[a], z_z[a], s_z[a] = _mul_anticommuting_paulis(
                x_x[a], z_x[a], s_x[a], x_z[a], z_z[a], s_z[a], +1
            )
        elif p == _THREE_HALVES:  # SX Z SX^dag = -Y = -i X Z
            x_z[a], z_z[a], s_z[a] = _mul_anticommuting_paulis(
                x_x[a], z_x[a], s_x[a], x_z[a], z_z[a], s_z[a], -1
            )
        return
    if kind == "CX":
        b = w2i[op.other]
        x_x[a], z_x[a], s_x[a] = _mul_commuting_paulis(
            x_x[a], z_x[a], s_x[a], x_x[b], z_x[b], s_x[b]
        )
        x_z[b], z_z[b], s_z[b] = _mul_commuting_paulis(
            x_z[a], z_z[a], s_z[a], x_z[b], z_z[b], s_z[b]
        )
        return
    if kind == "CZ":
        b = w2i[op.other]
        nx_a, nz_a, ns_a = _mul_commuting_paulis(
            x_x[a], z_x[a], s_x[a], x_z[b], z_z[b], s_z[b]
        )
        nx_b, nz_b, ns_b = _mul_commuting_paulis(
            x_z[a], z_z[a], s_z[a], x_x[b], z_x[b], s_x[b]
        )
        x_x[a], z_x[a], s_x[a] = nx_a, nz_a, ns_a
        x_x[b], z_x[b], s_x[b] = nx_b, nz_b, ns_b
        return
    raise ValueError(f"Non-Clifford op in Heisenberg frame update: {op!r}")


def _extract_residual_diag_or_1q_clifford(
    wires: Tuple[str, ...],
    x_x: List[int], z_x: List[int], s_x: List[int],
    x_z: List[int], z_z: List[int], s_z: List[int],
) -> Optional[List[LMOp]]:
    """Check if the net Clifford frame is 1Q-only or diagonal (CZ + 1Q) and synthesize it.

    Returns exact gate list in circuit order, or None if the net Clifford is non-diagonal multi-qubit.
    """
    n = len(wires)
    # Fast check: 1Q-only?
    is_1q = True
    for q in range(n):
        bq = 1 << q
        if (x_x[q] | z_x[q]) != bq or (x_z[q] | z_z[q]) != bq:
            is_1q = False
            break

    if is_1q:
        out: List[LMOp] = []
        for q in range(n):
            st = (
                (x_x[q] >> q) & 1, (z_x[q] >> q) & 1, s_x[q],
                (x_z[q] >> q) & 1, (z_z[q] >> q) & 1, s_z[q],
            )
            seq = _CLIFFORD_1Q_INV_TABLE.get(st)
            if seq is None:
                return None
            w = wires[q]
            for gk, gp in seq:
                if gk == "H":
                    out.append(LMOp("H", w))
                else:
                    out.append(LMOp(gk, w, "", AffinePhase(gp)))
        return out

    # Check if diagonal (CZ + 1Q Cliffords): Z_frame[q] == ±Z_q and x_x[q] == (1 << q)
    for q in range(n):
        bq = 1 << q
        if x_z[q] != 0 or z_z[q] != bq:
            return None
        if x_x[q] != bq:
            return None

    # Extract CZ edges from off-diagonal bits of z_x[q], verify symmetry
    cz_edges: List[Tuple[int, int]] = []
    for q in range(n):
        off = z_x[q] & ~(1 << q)
        tmp = off
        while tmp:
            lsb = tmp & -tmp
            r = lsb.bit_length() - 1
            tmp ^= lsb
            if not ((z_x[r] >> q) & 1):
                return None
            if q < r:
                cz_edges.append((q, r))

    # Build C_net = C_1q @ C_cz (circuit order: CZs first, then 1Q Cliffords)
    # Remove C_cz from right: C_1q = C_net @ C_cz^dag => C_1q^dag O C_1q = C_cz (C_net^dag O C_net) C_cz^dag
    rem_xx = list(x_x)
    rem_zx = list(z_x)
    rem_sx = list(s_x)
    rem_xz = list(x_z)
    rem_zz = list(z_z)
    rem_sz = list(s_z)
    for u, v in cz_edges:
        for q in range(n):
            rem_xx[q], rem_zx[q], rem_sx[q] = _conj_pauli_by_clifford_gate(
                "CZ", u, v, Fraction(0), rem_xx[q], rem_zx[q], rem_sx[q]
            )
            rem_xz[q], rem_zz[q], rem_sz[q] = _conj_pauli_by_clifford_gate(
                "CZ", u, v, Fraction(0), rem_xz[q], rem_zz[q], rem_sz[q]
            )

    out_cz: List[LMOp] = [LMOp("CZ", wires[u], wires[v]) for u, v in cz_edges]
    for q in range(n):
        bq = 1 << q
        if (rem_xx[q] | rem_zx[q]) != bq or (rem_xz[q] | rem_zz[q]) != bq:
            return None
        st = (
            (rem_xx[q] >> q) & 1, (rem_zx[q] >> q) & 1, rem_sx[q],
            (rem_xz[q] >> q) & 1, (rem_zz[q] >> q) & 1, rem_sz[q],
        )
        seq = _CLIFFORD_1Q_INV_TABLE.get(st)
        if seq is None:
            return None
        w = wires[q]
        for gk, gp in seq:
            if gk == "H":
                out_cz.append(LMOp("H", w))
            else:
                out_cz.append(LMOp(gk, w, "", AffinePhase(gp)))
    return out_cz


def _emit_1q_pauli_rotation(
    w: str,
    axis: int,
    sign: int,
    theta: Fraction,
) -> Tuple[List[LMOp], Fraction]:
    """Emit exact 1Q rotation for R_{(-1)^sign * P_axis}^{proj}(theta), returning (ops, gp)."""
    th = theta % 2
    gp = Fraction(0)
    if sign:
        gp = th
        th = (-th) % 2
    if th == 0:
        return [], gp
    if axis == 2:  # Z
        return [LMOp("Z", w, "", AffinePhase(th))], gp
    if axis == 1:  # X
        return [LMOp("X", w, "", AffinePhase(th))], gp
    if axis == 3:  # Y = S X S^dag => circuit Sdg; X(th); S
        return [
            LMOp("Z", w, "", AffinePhase(_THREE_HALVES)),
            LMOp("X", w, "", AffinePhase(th)),
            LMOp("Z", w, "", AffinePhase(_HALF)),
        ], gp
    return [], gp


def _optimize_commuting_pauli_island(
    wires: Tuple[str, ...],
    ops: Sequence[LMOp],
) -> Optional[Tuple[List[LMOp], Fraction, Dict[str, Any]]]:
    """Synthesize a maximal pure-unitary commuting-Pauli island via Venn-Atom Symplectic Quotient."""
    n = len(wires)
    if n < 2 or len(ops) < 3:
        return None

    # Quick filter: 1 <= t_count <= 64, OR pure {CX, Z} phase-polynomial island
    is_pure_cx_z = all(op.kind in ("CX", "Z") for op in ops)
    t_cnt = sum(
        1 for op in ops
        if op.kind in ("Z", "X") and (op.phase.offset * 2).denominator != 1
    )
    if not is_pure_cx_z and not (1 <= t_cnt <= 64):
        return None
    if is_pure_cx_z and t_cnt == 0 and not any(op.kind == "Z" for op in ops):
        return None

    w2i = {w: i for i, w in enumerate(wires)}

    # Step 1: Walk island tracking exact inverse Clifford Heisenberg frame
    x_x = [1 << q for q in range(n)]
    z_x = [0] * n
    s_x = [0] * n
    x_z = [0] * n
    z_z = [1 << q for q in range(n)]
    s_z = [0] * n

    recorded: List[Tuple[int, int, int, Fraction]] = []  # (x_mask, z_mask, sign, theta)
    cliff_ops_orig: List[LMOp] = []

    if is_pure_cx_z:
        # Pure {CX, Z}: only CX updates frame, ALL Z gates record commuting Z-Paulis
        for op in ops:
            if op.kind == "CX":
                _update_inv_heisenberg_frame(op, w2i, x_x, z_x, s_x, x_z, z_z, s_z)
                cliff_ops_orig.append(op)
            else:
                q = w2i[op.wire]
                recorded.append((x_z[q], z_z[q], s_z[q], op.phase.offset % 2))
    else:
        for op in ops:
            if _is_clifford_pure_op(op):
                _update_inv_heisenberg_frame(op, w2i, x_x, z_x, s_x, x_z, z_z, s_z)
                cliff_ops_orig.append(op)
            else:
                q = w2i[op.wire]
                if op.kind == "Z":
                    recorded.append((x_z[q], z_z[q], s_z[q], op.phase.offset % 2))
                else:  # X
                    recorded.append((x_x[q], z_x[q], s_x[q], op.phase.offset % 2))

    if not recorded:
        return None

    # Step 2: Check net residual Clifford is 1Q-only or diagonal (CZ + 1Q)
    res_cliff_ops = _extract_residual_diag_or_1q_clifford(wires, x_x, z_x, s_x, x_z, z_z, s_z)
    if res_cliff_ops is None:
        return None

    # Step 3: FIRST verify pairwise commutation across ALL raw non-identity entries of `recorded`
    # (BEFORE merging/dropping th==0 or separating th==1!) so non-commuting pairs like
    # R_P(+theta) R_Q(phi) R_P(-theta) can NEVER falsely cancel or reorder!
    raw_paulis: List[Tuple[int, int]] = []
    seen_raw: Set[Tuple[int, int]] = set()
    for xm, zm, _sg, th in recorded:
        if (xm == 0 and zm == 0) or (th % 2 == 0):
            continue
        rk = (xm, zm)
        if rk not in seen_raw:
            seen_raw.add(rk)
            raw_paulis.append(rk)
    if len(raw_paulis) > 128:
        return None
    m_raw = len(raw_paulis)
    for i in range(m_raw):
        xi, zi = raw_paulis[i]
        for j in range(i + 1, m_raw):
            if not _paulis_commute(xi, zi, raw_paulis[j][0], raw_paulis[j][1]):
                return None

    # Now safely normalize signs -> +P(x, z) and merge identical (x, z)
    gp_total = Fraction(0)
    merged: Dict[Tuple[int, int], Fraction] = {}
    for xm, zm, sg, th in recorded:
        if xm == 0 and zm == 0:
            continue
        if sg:
            gp_total = (gp_total + th) % 2
            th = (-th) % 2
        if th == 0:
            continue
        key = (xm, zm)
        merged[key] = (merged.get(key, Fraction(0)) + th) % 2

    # Separate theta == 0 (drop), theta == 1 (expand into 1Q Paulis), weight == 1, weight >= 2
    pauli_1q_ops: List[LMOp] = []
    weight1_terms: List[Tuple[int, int, Fraction]] = []  # (q, axis, theta)
    active_paulis: List[List[Any]] = []  # mutable [x_mask, z_mask, sign, theta]

    for (xm, zm), th in merged.items():
        if th == 0:
            continue
        if th == _ONE:
            # R_{+P(xm, zm)}^{proj}(1) = +P(xm, zm) -> exact 1Q Paulis!
            supp = xm | zm
            while supp:
                lsb = supp & -supp
                q = lsb.bit_length() - 1
                supp ^= lsb
                xq = (xm >> q) & 1
                zq = (zm >> q) & 1
                w = wires[q]
                if xq and not zq:
                    pauli_1q_ops.append(LMOp("X", w, "", AffinePhase(_ONE)))
                elif zq and not xq:
                    pauli_1q_ops.append(LMOp("Z", w, "", AffinePhase(_ONE)))
                else:
                    # Y = e^{i*pi/2} * (circuit Z(1); X(1))
                    pauli_1q_ops.append(LMOp("Z", w, "", AffinePhase(_ONE)))
                    pauli_1q_ops.append(LMOp("X", w, "", AffinePhase(_ONE)))
                    gp_total = (gp_total + _HALF) % 2
            continue
        supp = xm | zm
        if _popcount(supp) == 1:
            q = supp.bit_length() - 1
            axis = ((xm >> q) & 1) + 2 * ((zm >> q) & 1)
            weight1_terms.append((q, axis, th))
        else:
            active_paulis.append([xm, zm, 0, th])

    # Guard against huge unique Pauli count
    if len(active_paulis) > 64:
        return None

    # Verify all remaining Paulis (including weight-1 terms!) mutually commute
    all_check: List[Tuple[int, int]] = [(p[0], p[1]) for p in active_paulis]
    for q, axis, _ in weight1_terms:
        all_check.append((1 << q if (axis & 1) else 0, 1 << q if (axis & 2) else 0))
    m_chk = len(all_check)
    for i in range(m_chk):
        xi, zi = all_check[i]
        for j in range(i + 1, m_chk):
            if not _paulis_commute(xi, zi, all_check[j][0], all_check[j][1]):
                return None

    # Step 4: Venn-Atom Symplectic Quotient + Core Synthesis!
    # Maintain `pre_ops` and `mid_ops` cleanly; every gate appended to `pre_ops`
    # immediately conjugates ALL remaining `active_paulis` live!
    pre_ops: List[LMOp] = []

    def _apply_pre_gate(op: LMOp) -> None:
        pre_ops.append(op)
        a = w2i[op.wire]
        b = w2i[op.other] if op.kind in _UNITARY_2Q_KINDS else -1
        ph = op.phase.offset
        for rec in active_paulis:
            rec[0], rec[1], rec[2] = _conj_pauli_by_clifford_gate(
                op.kind, a, b, ph, rec[0], rec[1], rec[2]
            )

    def _emit_balanced_tree(nodes: List[int], axis: str) -> int:
        """Balanced binary CNOT tree concentrating parity onto `nodes[0]`.

        `axis == 'Z'`: `CX(v, u)` maps `Z_v Z_u -> I_v Z_u`.
        `axis == 'X'`: `CX(u, v)` maps `X_u X_v -> X_u I_v`.
        """
        cur = list(nodes)
        while len(cur) > 1:
            nxt: List[int] = []
            for k in range(0, len(cur) - 1, 2):
                u, v = cur[k], cur[k + 1]
                if axis == "Z":
                    _apply_pre_gate(LMOp("CX", wires[v], wires[u]))
                else:
                    _apply_pre_gate(LMOp("CX", wires[u], wires[v]))
                nxt.append(u)
            if len(cur) & 1:
                nxt.append(cur[-1])
            cur = nxt
        return cur[0]

    def _reduce_even_2axis(nodes: List[int]) -> Tuple[int, int]:
        """Even `2k` atom on `{X, Z}` (or `{X, Y, Z}`): Layer 1 parallel CX + parallel X/Z trees."""
        k = len(nodes) // 2
        evens: List[int] = []
        odds: List[int] = []
        for j in range(k):
            u, v = nodes[2 * j], nodes[2 * j + 1]
            _apply_pre_gate(LMOp("CX", wires[u], wires[v]))
            evens.append(u)
            odds.append(v)
        r_x = _emit_balanced_tree(evens, "X")
        r_z = _emit_balanced_tree(odds, "Z")
        return r_x, r_z

    if active_paulis:
        # Group qubits by Pauli signature sigma(q) = (P_1[q], ..., P_m[q])
        m = len(active_paulis)
        union_supp = 0
        for rec in active_paulis:
            union_supp |= rec[0] | rec[1]

        sig_to_qubits: Dict[Tuple[int, ...], List[int]] = {}
        tmp = union_supp
        while tmp:
            lsb = tmp & -tmp
            q = lsb.bit_length() - 1
            tmp ^= lsb
            sig = tuple(
                ((active_paulis[k][0] >> q) & 1) + 2 * ((active_paulis[k][1] >> q) & 1)
                for k in range(m)
            )
            sig_to_qubits.setdefault(sig, []).append(q)

        # Reduce each Venn atom of size >= 2
        for sig, atom in sig_to_qubits.items():
            L = len(atom)
            if L < 2:
                continue
            axes = {a for a in sig if a != 0}
            if len(axes) == 1:
                ax = next(iter(axes))
                if ax == 2:  # Pure Z
                    _emit_balanced_tree(atom, "Z")
                elif ax == 1:  # Pure X
                    _emit_balanced_tree(atom, "X")
                else:  # Pure Y -> conjugate Y -> X via Sdg (Z(3/2))
                    for q in atom:
                        _apply_pre_gate(LMOp("Z", wires[q], "", AffinePhase(_THREE_HALVES)))
                    _emit_balanced_tree(atom, "X")
            else:
                # 2-axis or 3-axis atom: map primary axes to {X, Z}
                if axes == {2, 3}:  # {Z, Y} -> Sdg maps Y->X, Z->Z
                    for q in atom:
                        _apply_pre_gate(LMOp("Z", wires[q], "", AffinePhase(_THREE_HALVES)))
                elif axes == {1, 3}:  # {X, Y} -> SX maps Y->Z, X->X
                    for q in atom:
                        _apply_pre_gate(LMOp("X", wires[q], "", AffinePhase(_HALF)))
                # Now axes are subset of {X, Z, Y} containing both X and Z
                if L % 2 == 0:
                    _reduce_even_2axis(atom)
                else:
                    r_x, r_z = _reduce_even_2axis(atom[:-1])
                    last_q = atom[-1]
                    _apply_pre_gate(LMOp("CX", wires[r_z], wires[last_q]))
                    _apply_pre_gate(LMOp("CX", wires[last_q], wires[r_x]))

    # Step 5: Tiny Core Synthesis (<= 2r active qubits)
    # Every gate in core is appended to `core_events`: either ("G", LMOp) for a Clifford
    # conjugated step, or ("R", List[LMOp]) for a peeled weight-1 Pauli rotation!
    # Uncompute reverses all ("G", op) in reverse order (after all peeled rotations),
    # which is 100% algebraically exact because all remaining Paulis commute!
    core_seq: List[LMOp] = []
    core_cliffords: List[LMOp] = []

    def _apply_core_cliff(op: LMOp) -> None:
        core_seq.append(op)
        core_cliffords.append(op)
        a = w2i[op.wire]
        b = w2i[op.other] if op.kind in _UNITARY_2Q_KINDS else -1
        ph = op.phase.offset
        for rec in active_paulis:
            rec[0], rec[1], rec[2] = _conj_pauli_by_clifford_gate(
                op.kind, a, b, ph, rec[0], rec[1], rec[2]
            )

    def _peel_weight1() -> None:
        nonlocal gp_total, active_paulis
        rem: List[List[Any]] = []
        for rec in active_paulis:
            xm, zm, sg, th = rec
            supp = xm | zm
            if _popcount(supp) == 1:
                q = supp.bit_length() - 1
                axis = ((xm >> q) & 1) + 2 * ((zm >> q) & 1)
                rops, rgp = _emit_1q_pauli_rotation(wires[q], axis, sg, th)
                core_seq.extend(rops)
                gp_total = (gp_total + rgp) % 2
            else:
                rem.append(rec)
        active_paulis = rem

    def _pauli_axis_at(rec: List[Any], q: int) -> int:
        return ((rec[0] >> q) & 1) + 2 * ((rec[1] >> q) & 1)

    def _total_weight_after(kind: str, a: int, b: int) -> int:
        tot = 0
        for rec in active_paulis:
            nx, nz, _ = _conj_pauli_by_clifford_gate(
                kind, a, b, Fraction(0), rec[0], rec[1], rec[2]
            )
            tot += _popcount(nx | nz)
        return tot

    _peel_weight1()
    max_core_iters = 4 * n * max(1, len(active_paulis)) + 32
    iters = 0
    while active_paulis:
        iters += 1
        if iters > max_core_iters:
            return None

        # Choose minimum-weight active Pauli (tie-break: fewest Ys so pure Z/X/XZ go first!)
        def _p_key(idx: int) -> Tuple[int, int, int]:
            xm, zm = active_paulis[idx][0], active_paulis[idx][1]
            return (_popcount(xm | zm), _popcount(xm & zm), idx)

        best_idx = min(range(len(active_paulis)), key=_p_key)
        p_rec = active_paulis[best_idx]
        px, pz = p_rec[0], p_rec[1]

        # Collect qubits of P_min by axis: Z-only, X-only, Y
        z_qs: List[int] = []
        x_qs: List[int] = []
        y_qs: List[int] = []
        tmp = px | pz
        while tmp:
            lsb = tmp & -tmp
            q = lsb.bit_length() - 1
            tmp ^= lsb
            ax = ((px >> q) & 1) + 2 * ((pz >> q) & 1)
            if ax == 2:
                z_qs.append(q)
            elif ax == 1:
                x_qs.append(q)
            else:
                y_qs.append(q)

        # If we have at least 2 non-Y qubits, emit a parallel layer of disjoint-wire
        # weight-reducing 2Q gates on P_min (and any disjoint other Paulis in parallel!)
        if len(z_qs) + len(x_qs) >= 2:
            used_w: Set[int] = set()
            layer_ops: List[LMOp] = []

            # Pair Z qubits -> CX (choose direction minimizing total weight!)
            for k in range(0, len(z_qs) - 1, 2):
                u, v = z_qs[k], z_qs[k + 1]
                w_uv = _total_weight_after("CX", u, v)
                w_vu = _total_weight_after("CX", v, u)
                if w_uv <= w_vu:
                    layer_ops.append(LMOp("CX", wires[u], wires[v]))
                else:
                    layer_ops.append(LMOp("CX", wires[v], wires[u]))
                used_w.add(u)
                used_w.add(v)

            # Pair X qubits -> CX (choose direction minimizing total weight!)
            for k in range(0, len(x_qs) - 1, 2):
                u, v = x_qs[k], x_qs[k + 1]
                w_uv = _total_weight_after("CX", u, v)
                w_vu = _total_weight_after("CX", v, u)
                if w_uv <= w_vu:
                    layer_ops.append(LMOp("CX", wires[u], wires[v]))
                else:
                    layer_ops.append(LMOp("CX", wires[v], wires[u]))
                used_w.add(u)
                used_w.add(v)

            # Leftover single Z + single X -> CZ(x_q, z_q) maps X_x Z_z -> X_x (0 Hadamards!)
            if (len(z_qs) & 1) and (len(x_qs) & 1):
                zu = z_qs[-1]
                xu = x_qs[-1]
                layer_ops.append(LMOp("CZ", wires[xu], wires[zu]))
                used_w.add(zu)
                used_w.add(xu)

            # Also check any other active Pauli on completely disjoint wires to parallelize!
            for o_idx, o_rec in enumerate(active_paulis):
                if o_idx == best_idx:
                    continue
                ox, oz = o_rec[0], o_rec[1]
                o_supp = ox | oz
                if _popcount(o_supp) < 2:
                    continue
                oz_qs: List[int] = []
                ox_qs: List[int] = []
                t2 = o_supp
                while t2:
                    lsb = t2 & -t2
                    q = lsb.bit_length() - 1
                    t2 ^= lsb
                    if q in used_w:
                        continue
                    ax = ((ox >> q) & 1) + 2 * ((oz >> q) & 1)
                    if ax == 2:
                        oz_qs.append(q)
                    elif ax == 1:
                        ox_qs.append(q)
                for k in range(0, len(oz_qs) - 1, 2):
                    u, v = oz_qs[k], oz_qs[k + 1]
                    w_uv = _total_weight_after("CX", u, v)
                    w_vu = _total_weight_after("CX", v, u)
                    layer_ops.append(LMOp("CX", wires[u], wires[v]) if w_uv <= w_vu else LMOp("CX", wires[v], wires[u]))
                    used_w.add(u)
                    used_w.add(v)
                for k in range(0, len(ox_qs) - 1, 2):
                    u, v = ox_qs[k], ox_qs[k + 1]
                    w_uv = _total_weight_after("CX", u, v)
                    w_vu = _total_weight_after("CX", v, u)
                    layer_ops.append(LMOp("CX", wires[u], wires[v]) if w_uv <= w_vu else LMOp("CX", wires[v], wires[u]))
                    used_w.add(u)
                    used_w.add(v)

            for lop in layer_ops:
                _apply_core_cliff(lop)
        else:
            # P_min has Ys (e.g. Y_u Y_v or Y_u Z_v or Y_u X_v): rotate Y -> X or Z via 1Q Clifford
            if z_qs:
                # Rotate Y -> Z via SX (X(1/2)) so CX works with z_qs
                for q in y_qs:
                    _apply_core_cliff(LMOp("X", wires[q], "", AffinePhase(_HALF)))
            else:
                # Rotate Y -> X via Sdg (Z(3/2))
                for q in y_qs:
                    _apply_core_cliff(LMOp("Z", wires[q], "", AffinePhase(_THREE_HALVES)))

        _peel_weight1()

    # Step 6: Assemble complete circuit:
    #   pre_ops + core_seq + inv(core_cliffords) + inv(pre_ops) + weight1_terms + pauli_1q_ops + res_cliff_ops
    synth_ops: List[LMOp] = []
    synth_ops.extend(pre_ops)
    synth_ops.extend(core_seq)
    for op in reversed(core_cliffords):
        synth_ops.append(_inv_pure_op(op))
    for op in reversed(pre_ops):
        synth_ops.append(_inv_pure_op(op))
    for q, axis, th in weight1_terms:
        rops, rgp = _emit_1q_pauli_rotation(wires[q], axis, 0, th)
        synth_ops.extend(rops)
        gp_total = (gp_total + rgp) % 2
    synth_ops.extend(pauli_1q_ops)
    synth_ops.extend(res_cliff_ops)

    # Fold contiguous 1Q runs (cancels adjacent S/Sdg, merges weight-1 with res_cliff, etc.)
    synth_ops, gp_fold, _ = _fold_1q_runs_in_island(synth_ops)
    gp_total = (gp_total + gp_fold) % 2

    # Step 7: Strict cost check: (t_count, two_qubit, depth_2q, total_quantum_gates)
    st_old = _island_stats(wires, ops)
    st_new = _island_stats(wires, synth_ops)
    old_key = (
        int(st_old["t_count"]),
        int(st_old["two_qubit"]),
        int(st_old["depth_2q"]),
        int(st_old["total_quantum_gates"]),
    )
    new_key = (
        int(st_new["t_count"]),
        int(st_new["two_qubit"]),
        int(st_new["depth_2q"]),
        int(st_new["total_quantum_gates"]),
    )
    if not (new_key < old_key):
        return None

    # Step 8: Exact global-phase alignment of C_orig vs res_cliff_ops on islands up to 14q
    if n <= 14 and (cliff_ops_orig or res_cliff_ops):
        gp_cliff = _align_global_phase_ket(wires, cliff_ops_orig, res_cliff_ops)
        if gp_cliff is None:
            return None
        gp_total = (gp_total + gp_cliff) % 2

    detail = {
        "qubits": n,
        "2q_before": st_old["two_qubit"],
        "2q_after": st_new["two_qubit"],
        "d2q_before": st_old["depth_2q"],
        "d2q_after": st_new["depth_2q"],
        "t_before": st_old["t_count"],
        "t_after": st_new["t_count"],
    }
    return synth_ops, gp_total, detail


def pass_commuting_pauli_venn_tree(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass 1: Purely-unitary Venn-Atom Symplectic Quotient & Core Pauli Tree synthesis."""
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < 3:
        return circ, False

    new_ops: List[LMOp] = []
    scalar = circ.scalar
    changed = False

    i = 0
    while i < n_ops:
        if not _is_pure_unitary_op(ops[i]):
            new_ops.append(ops[i])
            i += 1
            continue
        start = i
        while i < n_ops and _is_pure_unitary_op(ops[i]):
            i += 1
        run = ops[start:i]
        for c_wires, c_ops in _split_unitary_run_components(run):
            res = _optimize_commuting_pauli_island(c_wires, c_ops)
            if res is not None:
                opt_ops, gp_corr, detail = res
                new_ops.extend(opt_ops)
                if gp_corr != 0:
                    scalar = scalar.add_phase(gp_corr)
                changed = True
                _record(trace, "f5_commuting_pauli_venn_tree", detail)
            else:
                new_ops.extend(c_ops)

    if not changed:
        return circ, False
    return _rebuild_circuit(circ, new_ops, scalar), True


# ---------------------------------------------------------------------------
# PASS 2: Z-Epoch Critical-Path Scheduler & Exact Euler-1Q Folding
# ---------------------------------------------------------------------------

def _extract_rzz_items(
    wires: Tuple[str, ...],
    ops: Sequence[LMOp],
) -> List[Tuple[Any, ...]]:
    """Detect atomic `RZZ(u, v, p) = CX(u, v) Z(v, p) CX(u, v)` gadgets iteratively.

    Returns a list of items, each either `("OP", LMOp)` or `("RZZ", u, v, phase)`.
    Handles `Z(u, a)`, `CZ(u, w!=v)`, `CX(u, w!=v)`, `RZZ(u, w!=v)` on control `u`,
    as well as pre-/post-commuting `X(v, *)` / `CX(w!=u, v)` on target `v`.
    """
    items: List[Tuple[Any, ...]] = [("OP", op) for op in ops]
    w_set = set(wires)

    while True:
        changed = False
        w_pos: Dict[str, List[int]] = {w: [] for w in w_set}
        pos_in_w: Dict[Tuple[int, str], int] = {}
        for idx, it in enumerate(items):
            if it[0] == "RZZ":
                u, v = it[1], it[2]
                pos_in_w[(idx, u)] = len(w_pos[u])
                w_pos[u].append(idx)
                pos_in_w[(idx, v)] = len(w_pos[v])
                w_pos[v].append(idx)
            else:
                op = it[1]
                pos_in_w[(idx, op.wire)] = len(w_pos[op.wire])
                w_pos[op.wire].append(idx)
                if op.kind in _UNITARY_2Q_KINDS:
                    pos_in_w[(idx, op.other)] = len(w_pos[op.other])
                    w_pos[op.other].append(idx)

        consumed: Set[int] = set()
        merges: List[Tuple[int, str, str, Fraction]] = []

        for i1, it1 in enumerate(items):
            if i1 in consumed or it1[0] != "OP" or it1[1].kind != "CX":
                continue
            u, v = it1[1].wire, it1[1].other
            v_list = w_pos[v]
            pv = pos_in_w[(i1, v)] + 1

            # State machine on target v: 0=pre-X/CX(*,v), 1=Z(v,*), 2=post-X/CX(*,v)
            state = 0
            z_idxs: List[int] = []
            phase_sum = Fraction(0)
            i2 = -1
            while pv < len(v_list):
                k = v_list[pv]
                pv += 1
                if k in consumed:
                    state = -1
                    break
                itk = items[k]
                if itk[0] != "OP":
                    state = -1
                    break
                ok = itk[1]
                if ok.kind == "CX" and ok.wire == u and ok.other == v:
                    i2 = k
                    break
                if ok.kind == "Z":
                    if state == 2:
                        state = -1
                        break
                    state = 1
                    z_idxs.append(k)
                    phase_sum = (phase_sum + ok.phase.offset) % 2
                elif ok.kind == "X" or (ok.kind == "CX" and ok.other == v and ok.wire != u):
                    if state == 1:
                        state = 2
                else:
                    state = -1
                    break

            if state < 0 or i2 < 0:
                continue

            # Check control u between i1 and i2: only Z(u,*), CZ(u,w!=v), RZZ(u,w!=v), CX(u,w!=v)
            u_list = w_pos[u]
            pu = pos_in_w[(i1, u)] + 1
            ok_u = True
            while pu < len(u_list):
                k = u_list[pu]
                pu += 1
                if k == i2:
                    break
                if k in consumed:
                    ok_u = False
                    break
                itk = items[k]
                if itk[0] == "RZZ":
                    if itk[1] == v or itk[2] == v:
                        ok_u = False
                        break
                else:
                    ok = itk[1]
                    if ok.kind == "Z":
                        continue
                    if ok.kind == "CZ" and ok.wire != v and ok.other != v:
                        continue
                    if ok.kind == "CX" and ok.wire == u and ok.other != v:
                        continue
                    ok_u = False
                    break

            if not ok_u:
                continue

            consumed.add(i1)
            consumed.add(i2)
            for zk in z_idxs:
                consumed.add(zk)
            place = z_idxs[0] if z_idxs else i1
            merges.append((place, u, v, phase_sum))
            changed = True

        if not changed:
            break

        place_map = {m[0]: m for m in merges}
        new_items: List[Tuple[Any, ...]] = []
        for idx, it in enumerate(items):
            if idx in place_map:
                _, u, v, ph = place_map[idx]
                if ph == 0:
                    pass
                elif ph == _ONE:
                    new_items.append(("OP", LMOp("Z", u, "", AffinePhase(_ONE))))
                    new_items.append(("OP", LMOp("Z", v, "", AffinePhase(_ONE))))
                else:
                    new_items.append(("RZZ", u, v, ph))
            elif idx not in consumed:
                new_items.append(it)
        items = new_items

    return items


def _optimize_z_epoch_island(
    wires: Tuple[str, ...],
    ops: Sequence[LMOp],
) -> Optional[Tuple[List[LMOp], Fraction, Dict[str, Any]]]:
    """Partition an island into Z-diagonal epochs, schedule gadgets, and fold 1Q runs."""
    if len(wires) < 2 or len(ops) < 3:
        return None
    if len(ops) > 2500:
        # Large islands use O(K log K) pass_commuting_2q_reschedule; keep O(|ops|) 1Q Euler folding here.
        folded_ops, gp_fold, did_fold = _fold_1q_runs_in_island(ops)
        if not did_fold or len(folded_ops) >= len(ops):
            return None
        return folded_ops, gp_fold, {"qubits": len(wires), "euler_only": True}
    if not any(op.kind in _UNITARY_2Q_KINDS for op in ops):
        return None

    items = _extract_rzz_items(wires, ops)
    has_cz_or_rzz = any(
        it[0] == "RZZ" or (it[0] == "OP" and it[1].kind == "CZ")
        for it in items
    )
    if not has_cz_or_rzz:
        return None

    # Step 1: Partition each wire into Z-diagonal epochs; pull & fuse Z(w, a) and same-epoch CZ/RZZ
    cur_ep: Dict[str, int] = {w: 0 for w in wires}
    epoch_z: Dict[Tuple[str, int], Fraction] = {}
    barriers: List[Dict[str, Any]] = []
    # Deduplicate/fuse CZ and RZZ within the same ((u, eu), (v, ev))
    cz_map: Dict[Tuple[str, int, str, int], int] = {}
    rzz_map: Dict[Tuple[str, int, str, int], Tuple[str, str, Fraction, int]] = {}
    orig_seq_counter = 0

    for it in items:
        orig_seq_counter += 1
        if it[0] == "RZZ":
            _, u, v, ph = it
            eu, ev = cur_ep[u], cur_ep[v]
            key = (u, eu, v, ev) if (u, eu) < (v, ev) else (v, ev, u, eu)
            if key in rzz_map:
                ou, ov, old_ph, oseq = rzz_map[key]
                new_ph = (old_ph + ph) % 2
                if new_ph == 0:
                    del rzz_map[key]
                elif new_ph == _ONE:
                    del rzz_map[key]
                    epoch_z[(u, eu)] = (epoch_z.get((u, eu), Fraction(0)) + _ONE) % 2
                    epoch_z[(v, ev)] = (epoch_z.get((v, ev), Fraction(0)) + _ONE) % 2
                else:
                    rzz_map[key] = (ou, ov, new_ph, oseq)
            else:
                rzz_map[key] = (u, v, ph, orig_seq_counter)
        else:
            op = it[1]
            k = op.kind
            if k == "Z":
                w = op.wire
                ek = (w, cur_ep[w])
                epoch_z[ek] = (epoch_z.get(ek, Fraction(0)) + op.phase.offset) % 2
            elif k == "CZ":
                u, v = op.wire, op.other
                eu, ev = cur_ep[u], cur_ep[v]
                key = (u, eu, v, ev) if (u, eu) < (v, ev) else (v, ev, u, eu)
                if key in cz_map:
                    del cz_map[key]
                else:
                    cz_map[key] = orig_seq_counter
            elif k in ("H", "X"):
                w = op.wire
                bid = len(barriers)
                barriers.append({
                    "id": bid,
                    "kind": "1Q",
                    "w": w,
                    "e": cur_ep[w],
                    "op": op,
                    "seq": orig_seq_counter,
                })
                cur_ep[w] += 1
            elif k == "CX":
                c, t = op.wire, op.other
                bid = len(barriers)
                barriers.append({
                    "id": bid,
                    "kind": "CX",
                    "c": c,
                    "t": t,
                    "ec": cur_ep[c],
                    "et": cur_ep[t],
                    "op": op,
                    "seq": orig_seq_counter,
                })
                cur_ep[t] += 1

    # Build normalized list of Z-diagonal 2Q gadgets
    gadgets: List[Dict[str, Any]] = []
    for (u, eu, v, ev), seq in cz_map.items():
        gadgets.append({
            "id": len(gadgets),
            "kind": "CZ",
            "u": u,
            "v": v,
            "eu": eu,
            "ev": ev,
            "dur": 1,
            "phase": Fraction(0),
            "seq": seq,
        })
    for (u0, eu0, v0, ev0), (ou, ov, ph, seq) in rzz_map.items():
        eu = eu0 if ou == u0 else ev0
        ev = ev0 if ov == v0 else eu0
        gadgets.append({
            "id": len(gadgets),
            "kind": "RZZ",
            "u": ou,
            "v": ov,
            "eu": eu,
            "ev": ev,
            "dur": 2,
            "phase": ph,
            "seq": seq,
        })
    gadgets.sort(key=lambda g: g["seq"])
    for idx, g in enumerate(gadgets):
        g["id"] = idx

    # Index gadgets & barriers per wire-epoch
    ep_gadgets: Dict[Tuple[str, int], List[int]] = {}
    for g in gadgets:
        ep_gadgets.setdefault((g["u"], g["eu"]), []).append(g["id"])
        ep_gadgets.setdefault((g["v"], g["ev"]), []).append(g["id"])

    ep_cx_ctrl: Dict[Tuple[str, int], List[int]] = {}
    exit_bar: Dict[Tuple[str, int], int] = {}
    enter_bar: Dict[Tuple[str, int], int] = {}
    for b in barriers:
        if b["kind"] == "1Q":
            exit_bar[(b["w"], b["e"])] = b["id"]
            enter_bar[(b["w"], b["e"] + 1)] = b["id"]
        else:
            exit_bar[(b["t"], b["et"])] = b["id"]
            enter_bar[(b["t"], b["et"] + 1)] = b["id"]
            ep_cx_ctrl.setdefault((b["c"], b["ec"]), []).append(b["id"])

    # Step 2: Backward Lawler critical-path height DP on the epoch-barrier DAG
    H_exit: Dict[Tuple[str, int], int] = {(w, e): 0 for w in wires for e in range(cur_ep[w] + 1)}
    H_entry: Dict[Tuple[str, int], int] = {(w, e): 0 for w in wires for e in range(cur_ep[w] + 1)}

    max_dp_iters = sum(cur_ep.values()) + len(wires) + 4
    for _ in range(max_dp_iters):
        upd = False
        for w in wires:
            for e in range(cur_ep[w], -1, -1):
                if e < cur_ep[w]:
                    bid = exit_bar[(w, e)]
                    b = barriers[bid]
                    if b["kind"] == "1Q":
                        h_after = H_entry[(w, e + 1)]
                    else:
                        h_after = 1 + max(H_entry[(w, e + 1)], H_exit[(b["c"], b["ec"])])
                    if h_after > H_exit[(w, e)]:
                        H_exit[(w, e)] = h_after
                        upd = True

                # Combine all 2Q ops active inside epoch (w, e): gadgets + CX controls
                items_h: List[Tuple[int, int]] = []
                work = 0
                for gid in ep_gadgets.get((w, e), ()):
                    g = gadgets[gid]
                    dur = g["dur"]
                    work += dur
                    other_k = (g["v"], g["ev"]) if (g["u"] == w and g["eu"] == e) else (g["u"], g["eu"])
                    items_h.append((max(H_exit[(w, e)], H_exit[other_k]), dur))
                for bid in ep_cx_ctrl.get((w, e), ()):
                    b = barriers[bid]
                    work += 1
                    items_h.append((max(H_exit[(w, e)], H_entry[(b["t"], b["et"] + 1)]), 1))

                items_h.sort(reverse=True)
                acc = 0
                best_e = work + H_exit[(w, e)]
                for h_post, dur in items_h:
                    acc += dur
                    if acc + h_post > best_e:
                        best_e = acc + h_post
                if best_e > H_entry[(w, e)]:
                    H_entry[(w, e)] = best_e
                    upd = True
        if not upd:
            break

    # Decide START vs END placement of fused epoch_z[(w, e)] to maximize 1Q-barrier Euler folding
    z_place_start: Dict[Tuple[str, int], bool] = {}
    for w in wires:
        max_e = cur_ep[w]
        for e in range(max_e + 1):
            ph = epoch_z.get((w, e), Fraction(0)) % 2
            if ph == 0:
                continue
            has_enter_1q = (w, e) in enter_bar and barriers[enter_bar[(w, e)]]["kind"] == "1Q"
            has_exit_1q = (w, e) in exit_bar and barriers[exit_bar[(w, e)]]["kind"] == "1Q"
            if e == 0:
                z_place_start[(w, e)] = not has_exit_1q
            elif e == max_e:
                z_place_start[(w, e)] = has_enter_1q
            else:
                if has_enter_1q and not has_exit_1q:
                    z_place_start[(w, e)] = True
                elif has_exit_1q and not has_enter_1q:
                    z_place_start[(w, e)] = False
                else:
                    # Both adjacent barriers are 1Q: prefer placing S/Sdg next to an H barrier
                    ent_h = has_enter_1q and barriers[enter_bar[(w, e)]]["op"].kind == "H"
                    ext_h = has_exit_1q and barriers[exit_bar[(w, e)]]["op"].kind == "H"
                    if ent_h and not ext_h:
                        z_place_start[(w, e)] = True
                    elif ext_h and not ent_h:
                        z_place_start[(w, e)] = False
                    else:
                        z_place_start[(w, e)] = (e % 2 == 1)

    # Step 3: Fast event-driven disjoint-wire matching scheduler across 4 principled modes
    total_2q_ops = len(gadgets) + sum(1 for b in barriers if b["kind"] == "CX")

    def _run_schedule(mode: int) -> Tuple[int, List[LMOp]]:
        w_ep: Dict[str, int] = {w: 0 for w in wires}
        w_busy: Dict[str, int] = {w: 0 for w in wires}
        done_g = [False] * len(gadgets)
        done_b = [False] * len(barriers)
        rem_in_ep: Dict[Tuple[str, int], int] = {
            (w, e): len(ep_gadgets.get((w, e), ())) + len(ep_cx_ctrl.get((w, e), ()))
            for w in wires for e in range(cur_ep[w] + 1)
        }
        rem_work_ep: Dict[Tuple[str, int], int] = {
            (w, e): (
                sum(gadgets[gid]["dur"] for gid in ep_gadgets.get((w, e), ()))
                + len(ep_cx_ctrl.get((w, e), ()))
            )
            for w in wires for e in range(cur_ep[w] + 1)
        }

        # Incremental candidate pools: gadgets/CX-barriers whose epochs are BOTH reached!
        ready_gids: Set[int] = set()
        ready_cx_bids: Set[int] = set()
        out_ops: List[LMOp] = []
        emitted_z: Set[Tuple[str, int]] = set()

        def _maybe_emit_z(w: str, e: int, at_start: bool) -> None:
            key = (w, e)
            if key in emitted_z:
                return
            ph = epoch_z.get(key, Fraction(0)) % 2
            if ph == 0:
                emitted_z.add(key)
                return
            if at_start and z_place_start.get(key, False):
                out_ops.append(LMOp("Z", w, "", AffinePhase(ph)))
                emitted_z.add(key)
            elif not at_start:
                out_ops.append(LMOp("Z", w, "", AffinePhase(ph)))
                emitted_z.add(key)

        def _on_enter_epoch(w: str, e: int) -> None:
            _maybe_emit_z(w, e, at_start=True)
            for gid in ep_gadgets.get((w, e), ()):
                if not done_g[gid]:
                    g = gadgets[gid]
                    if w_ep[g["u"]] == g["eu"] and w_ep[g["v"]] == g["ev"]:
                        ready_gids.add(gid)
            for bid in ep_cx_ctrl.get((w, e), ()):
                if not done_b[bid]:
                    b = barriers[bid]
                    if w_ep[b["c"]] == b["ec"] and w_ep[b["t"]] == b["et"] and rem_in_ep[(b["t"], b["et"])] == 0:
                        ready_cx_bids.add(bid)
            # Also check if (w, e) exits via a CX barrier and already has rem_in_ep == 0
            if rem_in_ep[(w, e)] == 0 and (w, e) in exit_bar:
                bid = exit_bar[(w, e)]
                b = barriers[bid]
                if not done_b[bid] and b["kind"] == "CX" and w_ep[b["c"]] == b["ec"]:
                    ready_cx_bids.add(bid)

        for w in wires:
            _on_enter_epoch(w, 0)

        t = 0
        scheduled = 0

        def _fire_1q_barriers_at(cur_t: int) -> None:
            fired = True
            while fired:
                fired = False
                for w in wires:
                    if w_busy[w] > cur_t:
                        continue
                    e = w_ep[w]
                    if rem_in_ep[(w, e)] == 0 and (w, e) in exit_bar:
                        bid = exit_bar[(w, e)]
                        b = barriers[bid]
                        if not done_b[bid] and b["kind"] == "1Q":
                            _maybe_emit_z(w, e, at_start=False)
                            done_b[bid] = True
                            out_ops.append(b["op"])
                            w_ep[w] = e + 1
                            _on_enter_epoch(w, e + 1)
                            fired = True

        while scheduled < total_2q_ops:
            _fire_1q_barriers_at(t)

            # Collect currently executable (both endpoints free at t) 2Q ops
            cands: List[Tuple[Tuple[int, ...], str, int, str, str, int]] = []
            for gid in ready_gids:
                g = gadgets[gid]
                u, v = g["u"], g["v"]
                if w_busy[u] > t or w_busy[v] > t:
                    continue
                hu = H_exit[(u, g["eu"])]
                hv = H_exit[(v, g["ev"])]
                ru = rem_work_ep[(u, g["eu"])]
                rv = rem_work_ep[(v, g["ev"])]
                if mode == 0:
                    sc = (max(hu, hv), -min(ru, rv), hu + hv, g["dur"], -g["seq"])
                elif mode == 1:
                    u_hb = 1 if (u, g["eu"]) in exit_bar else 0
                    v_hb = 1 if (v, g["ev"]) in exit_bar else 0
                    bu = (hu if u_hb else -1, -ru)
                    bv = (hv if v_hb else -1, -rv)
                    sc = (max(bu, bv), min(bu, bv), -g["seq"])  # type: ignore[assignment]
                elif mode == 2:
                    eu_s = hu * 1000 - ru if hu > 0 else -100000 - ru
                    ev_s = hv * 1000 - rv if hv > 0 else -100000 - rv
                    sc = (max(eu_s, ev_s), min(eu_s, ev_s), g["dur"], -g["seq"])
                else:
                    sc = (-g["seq"],)
                cands.append((sc, "G", gid, u, v, g["dur"]))

            for bid in ready_cx_bids:
                b = barriers[bid]
                c, targ = b["c"], b["t"]
                if w_busy[c] > t or w_busy[targ] > t:
                    continue
                ht = H_entry[(targ, b["et"] + 1)]
                hc = H_exit[(c, b["ec"])]
                if mode == 3:
                    sc = (-b["seq"],)
                elif mode == 1:
                    sc = ((ht + 1, 0), (hc, 0), -b["seq"])  # type: ignore[assignment]
                else:
                    sc = (max(ht + 1, hc) + 1000, -b["seq"])
                cands.append((sc, "B", bid, c, targ, 1))

            if not cands:
                nxt_t = min((w_busy[w] for w in wires if w_busy[w] > t), default=-1)
                if nxt_t < 0:
                    break
                t = nxt_t
                continue

            cands.sort(reverse=True)
            used: Set[str] = set()
            for _, tag, oid, u, v, dur in cands:
                if u in used or v in used:
                    continue
                used.add(u)
                used.add(v)
                w_busy[u] = t + dur
                w_busy[v] = t + dur
                scheduled += 1
                if tag == "G":
                    ready_gids.remove(oid)
                    done_g[oid] = True
                    g = gadgets[oid]
                    if g["kind"] == "CZ":
                        out_ops.append(LMOp("CZ", u, v))
                    else:
                        out_ops.append(LMOp("CX", u, v))
                        out_ops.append(LMOp("Z", v, "", AffinePhase(g["phase"])))
                        out_ops.append(LMOp("CX", u, v))
                    for ww, ee in ((u, g["eu"]), (v, g["ev"])):
                        rem_in_ep[(ww, ee)] -= 1
                        rem_work_ep[(ww, ee)] -= dur
                        if rem_in_ep[(ww, ee)] == 0 and (ww, ee) in exit_bar:
                            xbid = exit_bar[(ww, ee)]
                            xb = barriers[xbid]
                            if not done_b[xbid] and xb["kind"] == "CX" and w_ep[xb["c"]] == xb["ec"]:
                                ready_cx_bids.add(xbid)
                else:
                    ready_cx_bids.remove(oid)
                    done_b[oid] = True
                    b = barriers[oid]
                    _maybe_emit_z(v, b["et"], at_start=False)
                    out_ops.append(b["op"])
                    rem_in_ep[(u, b["ec"])] -= 1
                    rem_work_ep[(u, b["ec"])] -= 1
                    if rem_in_ep[(u, b["ec"])] == 0 and (u, b["ec"]) in exit_bar:
                        xbid = exit_bar[(u, b["ec"])]
                        xb = barriers[xbid]
                        if not done_b[xbid] and xb["kind"] == "CX" and w_ep[xb["c"]] == xb["ec"]:
                            ready_cx_bids.add(xbid)
                    w_ep[v] = b["et"] + 1
                    _on_enter_epoch(v, b["et"] + 1)
            t += 1

        # Fire any trailing 1Q barriers and emit remaining final-epoch Z gates
        max_t = max(w_busy.values(), default=0)
        _fire_1q_barriers_at(max_t)
        for w in wires:
            _maybe_emit_z(w, w_ep[w], at_start=False)

        if scheduled != total_2q_ops or not all(done_b):
            return 10**9, []
        return max_t, out_ops

    best_d2q = 10**9
    best_ops: Optional[List[LMOp]] = None
    for mode in (0, 1, 2, 3):
        d2q_m, ops_m = _run_schedule(mode)
        if ops_m and d2q_m < best_d2q:
            best_d2q = d2q_m
            best_ops = ops_m

    if best_ops is None:
        return None

    # Step 4: Fold every contiguous const-1Q run across barriers via exact `_best_1q_ops_exact`
    folded_ops, gp_fold, _ = _fold_1q_runs_in_island(best_ops)

    # Step 5: Strict acceptance check:
    # (two_qubit, t_count, depth_2q, total_quantum_gates) improves AND depth_2q <= old_depth_2q
    st_old = _island_stats(wires, ops)
    st_new = _island_stats(wires, folded_ops)
    if int(st_new["depth_2q"]) > int(st_old["depth_2q"]):
        return None
    old_key = (
        int(st_old["two_qubit"]),
        int(st_old["t_count"]),
        int(st_old["depth_2q"]),
        int(st_old["total_quantum_gates"]),
    )
    new_key = (
        int(st_new["two_qubit"]),
        int(st_new["t_count"]),
        int(st_new["depth_2q"]),
        int(st_new["total_quantum_gates"]),
    )
    if not (new_key < old_key):
        return None

    detail = {
        "qubits": len(wires),
        "2q_before": st_old["two_qubit"],
        "2q_after": st_new["two_qubit"],
        "t_before": st_old["t_count"],
        "t_after": st_new["t_count"],
        "d2q_before": st_old["depth_2q"],
        "d2q_after": st_new["depth_2q"],
        "tot_before": st_old["total_quantum_gates"],
        "tot_after": st_new["total_quantum_gates"],
    }
    return folded_ops, gp_fold, detail


def pass_z_epoch_critical_schedule_and_euler1q(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass 2: Z-Epoch critical-path scheduling over CZ/RZZ & barriers + Euler-1Q folding."""
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < 3:
        return circ, False

    new_ops: List[LMOp] = []
    scalar = circ.scalar
    changed = False

    i = 0
    while i < n_ops:
        if not _is_pure_unitary_op(ops[i]):
            new_ops.append(ops[i])
            i += 1
            continue
        start = i
        while i < n_ops and _is_pure_unitary_op(ops[i]):
            i += 1
        run = ops[start:i]
        for c_wires, c_ops in _split_unitary_run_components(run):
            res = _optimize_z_epoch_island(c_wires, c_ops)
            if res is not None:
                opt_ops, gp_corr, detail = res
                new_ops.extend(opt_ops)
                if gp_corr != 0:
                    scalar = scalar.add_phase(gp_corr)
                changed = True
                _record(trace, "f5_z_epoch_critical_schedule_euler1q", detail)
            else:
                new_ops.extend(c_ops)

    if not changed:
        return circ, False
    return _rebuild_circuit(circ, new_ops, scalar), True


# ---------------------------------------------------------------------------
# PASS 3: Pure-Python Bravyi-Latone-Maslov Greedy Symplectic Clifford Synthesis
# ---------------------------------------------------------------------------

def _build_pair_1q_table() -> Dict[Tuple[int, int, int, int], Tuple[Tuple[str, Fraction], ...]]:
    """Shortest 1Q Clifford sequences mapping single-qubit Pauli pair `(d, s)` -> `(±td, ±ts)`."""
    # Pauli encoding: 0=I, 1=X, 2=Z, 3=Y
    gens: List[Tuple[str, Fraction]] = [
        ("H", Fraction(0)),
        ("Z", _HALF),
        ("X", _HALF),
    ]

    def _conj1(g: Tuple[str, Fraction], p: int) -> int:
        if p == 0:
            return 0
        k, _ = g
        if k == "H":
            return (0, 2, 1, 3)[p]
        if k == "Z":
            return (0, 3, 2, 1)[p]
        return (0, 1, 3, 2)[p]

    table: Dict[Tuple[int, int, int, int], Tuple[Tuple[str, Fraction], ...]] = {}
    for d in range(4):
        for s in range(4):
            if d == 0 and s == 0:
                continue
            src = (d, s)
            dist_map: Dict[Tuple[int, int], Tuple[Tuple[str, Fraction], ...]] = {src: ()}
            q: deque[Tuple[Tuple[int, int], Tuple[Tuple[str, Fraction], ...]]] = deque([(src, ())])
            while q:
                cur, path = q.popleft()
                for g in gens:
                    nxt = (_conj1(g, cur[0]), _conj1(g, cur[1]))
                    if nxt not in dist_map:
                        npath = path + (g,)
                        dist_map[nxt] = npath
                        q.append((nxt, npath))
            for (td, ts), path in dist_map.items():
                table[(d, s, td, ts)] = path
    return table


_PAIR_1Q_TABLE = _build_pair_1q_table()


def _extract_forward_tableau(
    n: int,
    w2i: Dict[str, int],
    ops: Sequence[LMOp],
) -> Tuple[List[int], List[int], List[int]]:
    """Extract exact 2n-row forward Clifford tableau (U X_i U^dag, U Z_i U^dag) with signs."""
    x_r = [0] * (2 * n)
    z_r = [0] * (2 * n)
    s_r = [0] * (2 * n)
    for i in range(n):
        x_r[i] = 1 << i
        z_r[n + i] = 1 << i

    for op in ops:
        k = op.kind
        a = w2i[op.wire]
        b = w2i[op.other] if k in _UNITARY_2Q_KINDS else -1
        ph = op.phase.offset
        for r in range(2 * n):
            x_r[r], z_r[r], s_r[r] = _conj_pauli_by_clifford_gate(
                k, a, b, ph, x_r[r], z_r[r], s_r[r]
            )
    return x_r, z_r, s_r


def _apply_gate_to_tableau(
    kind: str,
    a: int,
    b: int,
    phase: Fraction,
    x_r: List[int],
    z_r: List[int],
    s_r: List[int],
) -> None:
    """In-place forward conjugation of all 2n tableau rows by a single Clifford gate."""
    for r in range(len(x_r)):
        x_r[r], z_r[r], s_r[r] = _conj_pauli_by_clifford_gate(
            kind, a, b, phase, x_r[r], z_r[r], s_r[r]
        )


def _blm_greedy_disentangle(
    n: int,
    x_init: Sequence[int],
    z_init: Sequence[int],
    s_init: Sequence[int],
) -> Tuple[List[Tuple[str, int, int, Fraction]], List[int], List[int]]:
    """Bravyi-Latone-Maslov star-decoupling greedy 2Q-minimizing Clifford synthesis.

    Finds disentangling gates `g_1, ..., g_L` such that `(g_L ... g_1) U = P_pauli`,
    returning `(gates, pauli_x_bits, pauli_z_bits)` where `P_pauli = prod_q X_q^{px[q]} Z_q^{pz[q]}`.
    """
    x_r = list(x_init)
    z_r = list(z_init)
    s_r = list(s_init)
    gates: List[Tuple[str, int, int, Fraction]] = []

    def _emit(kind: str, a: int, b: int = -1, ph: Fraction = Fraction(0)) -> None:
        gates.append((kind, a, b, ph))
        _apply_gate_to_tableau(kind, a, b, ph, x_r, z_r, s_r)

    def _p_at(row: int, j: int) -> int:
        return ((x_r[row] >> j) & 1) + 2 * ((z_r[row] >> j) & 1)

    def _map_1q(q_row: int, j: int, td: int, ts: int) -> None:
        d = _p_at(q_row, j)
        s = _p_at(n + q_row, j)
        for gk, gp in _PAIR_1Q_TABLE[(d, s, td, ts)]:
            _emit(gk, j, -1, gp)

    active: List[int] = list(range(n))
    while active:
        best_q = active[0]
        best_cost = 10**9
        for q in active:
            s1 = s2 = s3 = s4 = 0
            q_cat = 0
            for j in active:
                d = _p_at(q, j)
                s = _p_at(n + q, j)
                if d == 0 and s == 0:
                    cat = 0
                elif s == 0:
                    cat = 1
                    s1 += 1
                elif d == 0:
                    cat = 2
                    s2 += 1
                elif d == s:
                    cat = 3
                    s3 += 1
                else:
                    cat = 4
                    s4 += 1
                if j == q:
                    q_cat = cat
            cost = s1 + s2 + s3 + (3 * (s4 - 1)) // 2
            if q_cat in (1, 2, 3):
                cost += 1
            elif q_cat == 0:
                cost += 3
            if cost < best_cost:
                best_cost = cost
                best_q = q

        q = best_q
        S1: List[int] = []
        S2: List[int] = []
        S3: List[int] = []
        S4: List[int] = []
        for j in active:
            d = _p_at(q, j)
            s = _p_at(n + q, j)
            if d == 0 and s == 0:
                continue
            if s == 0:
                S1.append(j)
            elif d == 0:
                S2.append(j)
            elif d == s:
                S3.append(j)
            else:
                S4.append(j)

        if q in S4:
            p = q
            others4 = [j for j in S4 if j != p]
        else:
            p = S4[0]
            others4 = S4[1:]

        # Pair up all 2t qubits in S4 \ {p} -> each pair splits into one S1 and one S2!
        for k in range(0, len(others4), 2):
            a, b = others4[k], others4[k + 1]
            _map_1q(q, a, 1, 2)
            _map_1q(q, b, 1, 2)
            _emit("CX", a, b)
            S1.append(a)
            S2.append(b)

        if q in S4:
            if S1 or S2:
                _map_1q(q, p, 1, 2)
                for j in S1:
                    _map_1q(q, j, 1, 0)
                    _emit("CX", p, j)
                for j in S2:
                    _map_1q(q, j, 0, 2)
                    _emit("CX", j, p)
            if S3:
                _map_1q(q, p, 1, 3)
                for j in S3:
                    _map_1q(q, j, 2, 2)
                    _emit("CZ", p, j)
            _map_1q(q, q, 1, 2)
        elif q in S1:
            for j in S1:
                if j != q:
                    _map_1q(q, q, 1, 0)
                    _map_1q(q, j, 1, 0)
                    _emit("CX", q, j)
            if S2:
                _map_1q(q, p, 1, 2)
                for j in S2:
                    _map_1q(q, j, 0, 2)
                    _emit("CX", j, p)
            if S3:
                _map_1q(q, p, 1, 3)
                for j in S3:
                    _map_1q(q, j, 2, 2)
                    _emit("CZ", p, j)
            _map_1q(q, q, 1, 0)
            _map_1q(q, p, 1, 2)
            _emit("CX", q, p)
            _emit("CX", p, q)
        elif q in S2:
            for j in S2:
                if j != q:
                    _map_1q(q, q, 0, 2)
                    _map_1q(q, j, 0, 2)
                    _emit("CX", j, q)
            if S1:
                _map_1q(q, p, 1, 2)
                for j in S1:
                    _map_1q(q, j, 1, 0)
                    _emit("CX", p, j)
            if S3:
                _map_1q(q, p, 1, 3)
                for j in S3:
                    _map_1q(q, j, 2, 2)
                    _emit("CZ", p, j)
            _map_1q(q, q, 0, 2)
            _map_1q(q, p, 1, 2)
            _emit("CX", p, q)
            _emit("CX", q, p)
        elif q in S3:
            for j in S3:
                if j != q:
                    _map_1q(q, q, 2, 2)
                    _map_1q(q, j, 2, 2)
                    _emit("CX", j, q)
            if S1 or S2:
                _map_1q(q, p, 1, 2)
                for j in S1:
                    _map_1q(q, j, 1, 0)
                    _emit("CX", p, j)
                for j in S2:
                    _map_1q(q, j, 0, 2)
                    _emit("CX", j, p)
            _map_1q(q, q, 1, 1)
            _map_1q(q, p, 1, 2)
            _emit("CX", q, p)
            _map_1q(q, p, 0, 2)
            _map_1q(q, q, 2, 3)
            _emit("CZ", q, p)
            _map_1q(q, q, 1, 2)
        else:  # q in S0
            if S1 or S2:
                _map_1q(q, p, 1, 2)
                for j in S1:
                    _map_1q(q, j, 1, 0)
                    _emit("CX", p, j)
                for j in S2:
                    _map_1q(q, j, 0, 2)
                    _emit("CX", j, p)
            if S3:
                _map_1q(q, p, 1, 3)
                for j in S3:
                    _map_1q(q, j, 2, 2)
                    _emit("CZ", p, j)
            _map_1q(q, p, 1, 2)
            _emit("CX", p, q)
            _emit("CX", q, p)
            _emit("CX", p, q)

        active.remove(q)

    # Read off residual right-Pauli bits:
    # P_pauli X_q P_pauli^dag = (-1)^{pz[q]} X_q,  P_pauli Z_q P_pauli^dag = (-1)^{px[q]} Z_q
    px = [s_r[n + q] for q in range(n)]
    pz = [s_r[q] for q in range(n)]
    return gates, px, pz


def _local_cx_cz_1q_polish(
    wires: Tuple[str, ...],
    ops_in: Sequence[LMOp],
) -> List[LMOp]:
    """Fold 1Q runs and apply local `CX <-> H-CZ-H` & `CX(a,b) <-> H_a H_b CX(b,a) H_a H_b`
    flips that strictly reduce 1Q gate count without changing 2Q count or 2Q depth.
    """
    ops, _, _ = _fold_1q_runs_in_island(ops_in)
    if not ops:
        return ops

    def _u_of(run: Sequence[LMOp]) -> Tuple[complex, complex, complex, complex]:
        u = _MAT2_ID
        for sop in run:
            u = _mm2(_op_mat2(sop), u)
        return u

    def _1q_len(w: str, u: Tuple[complex, complex, complex, complex]) -> Optional[Tuple[int, List[LMOp]]]:
        res = _best_1q_ops_exact(w, u)
        if res is None:
            return None
        return len(res[0]), res[0]

    for _sweep in range(3):
        # Represent circuit as alternating 2Q gates with per-wire 1Q slots between them.
        # Build wire -> ordered list of op indices
        n_ops = len(ops)
        twoq_indices = [idx for idx, op in enumerate(ops) if op.kind in _UNITARY_2Q_KINDS]
        if not twoq_indices:
            break

        # Build per-wire contiguous 1Q blocks immediately before & after each 2Q op
        # Simply partition each wire's timeline into 1Q-runs separated by 2Q ops!
        w_last_2q: Dict[str, int] = {}
        # slot_ops[(slot_id)] = list of 1Q ops; each 2Q op has before/after slot ids per wire
        slot_ops: List[List[LMOp]] = []
        slot_wire: List[str] = []
        cur_slot: Dict[str, int] = {}
        for w in wires:
            sid = len(slot_ops)
            slot_ops.append([])
            slot_wire.append(w)
            cur_slot[w] = sid

        twoq_records: List[Dict[str, Any]] = []
        for op in ops:
            if op.kind in _UNITARY_1Q_KINDS:
                slot_ops[cur_slot[op.wire]].append(op)
            else:
                a, b = op.wire, op.other
                sa_pre = cur_slot[a]
                sb_pre = cur_slot[b]
                sa_post = len(slot_ops)
                slot_ops.append([])
                slot_wire.append(a)
                cur_slot[a] = sa_post
                sb_post = len(slot_ops)
                slot_ops.append([])
                slot_wire.append(b)
                cur_slot[b] = sb_post
                twoq_records.append({
                    "kind": op.kind,
                    "a": a,
                    "b": b,
                    "sa_pre": sa_pre,
                    "sa_post": sa_post,
                    "sb_pre": sb_pre,
                    "sb_post": sb_post,
                })

        flipped = False
        for rec in twoq_records:
            k = rec["kind"]
            a, b = rec["a"], rec["b"]
            sa_pre, sa_post = rec["sa_pre"], rec["sa_post"]
            sb_pre, sb_post = rec["sb_pre"], rec["sb_post"]

            ua_pre = _u_of(slot_ops[sa_pre])
            ua_post = _u_of(slot_ops[sa_post])
            ub_pre = _u_of(slot_ops[sb_pre])
            ub_post = _u_of(slot_ops[sb_post])
            la_pre, la_post = len(slot_ops[sa_pre]), len(slot_ops[sa_post])
            lb_pre, lb_post = len(slot_ops[sb_pre]), len(slot_ops[sb_post])

            best_gain = 0
            best_action: Optional[Tuple[str, Any]] = None

            if k == "CX":
                # Option 1: CX(a, b) -> H(b); CZ(a, b); H(b)
                r_pre = _1q_len(b, _mm2(_MAT2_H, ub_pre))
                r_post = _1q_len(b, _mm2(ub_post, _MAT2_H))
                if r_pre is not None and r_post is not None:
                    gain = (lb_pre + lb_post) - (r_pre[0] + r_post[0])
                    if gain > best_gain:
                        best_gain = gain
                        best_action = ("TO_CZ", (r_pre[1], r_post[1]))

                # Option 2: CX(a, b) -> H(a); H(b); CX(b, a); H(a); H(b)
                ra_pre = _1q_len(a, _mm2(_MAT2_H, ua_pre))
                ra_post = _1q_len(a, _mm2(ua_post, _MAT2_H))
                if ra_pre is not None and ra_post is not None and r_pre is not None and r_post is not None:
                    gain = (la_pre + la_post + lb_pre + lb_post) - (
                        ra_pre[0] + ra_post[0] + r_pre[0] + r_post[0]
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_action = ("REV_CX", (ra_pre[1], ra_post[1], r_pre[1], r_post[1]))
            else:  # CZ(a, b)
                # Option 1: CZ(a, b) -> H(b); CX(a, b); H(b)
                rb_pre = _1q_len(b, _mm2(_MAT2_H, ub_pre))
                rb_post = _1q_len(b, _mm2(ub_post, _MAT2_H))
                if rb_pre is not None and rb_post is not None:
                    gain = (lb_pre + lb_post) - (rb_pre[0] + rb_post[0])
                    if gain > best_gain:
                        best_gain = gain
                        best_action = ("CZ_TO_CX_AB", (rb_pre[1], rb_post[1]))
                # Option 2: CZ(a, b) -> H(a); CX(b, a); H(a)
                ra_pre = _1q_len(a, _mm2(_MAT2_H, ua_pre))
                ra_post = _1q_len(a, _mm2(ua_post, _MAT2_H))
                if ra_pre is not None and ra_post is not None:
                    gain = (la_pre + la_post) - (ra_pre[0] + ra_post[0])
                    if gain > best_gain:
                        best_gain = gain
                        best_action = ("CZ_TO_CX_BA", (ra_pre[1], ra_post[1]))

            if best_action is not None:
                tag, payload = best_action
                flipped = True
                if tag == "TO_CZ":
                    rec["kind"] = "CZ"
                    slot_ops[sb_pre] = payload[0]
                    slot_ops[sb_post] = payload[1]
                elif tag == "REV_CX":
                    rec["a"], rec["b"] = b, a
                    rec["sa_pre"], rec["sb_pre"] = sb_pre, sa_pre
                    rec["sa_post"], rec["sb_post"] = sb_post, sa_post
                    slot_ops[sa_pre] = payload[0]
                    slot_ops[sa_post] = payload[1]
                    slot_ops[sb_pre] = payload[2]
                    slot_ops[sb_post] = payload[3]
                elif tag == "CZ_TO_CX_AB":
                    rec["kind"] = "CX"
                    slot_ops[sb_pre] = payload[0]
                    slot_ops[sb_post] = payload[1]
                elif tag == "CZ_TO_CX_BA":
                    rec["kind"] = "CX"
                    rec["a"], rec["b"] = b, a
                    rec["sa_pre"], rec["sb_pre"] = sb_pre, sa_pre
                    rec["sa_post"], rec["sb_post"] = sb_post, sa_post
                    slot_ops[sa_pre] = payload[0]
                    slot_ops[sa_post] = payload[1]

        # Reconstruct ops from slots & twoq_records
        rebuilt: List[LMOp] = []
        emitted_slots: Set[int] = set()
        for rec in twoq_records:
            for sid in (rec["sa_pre"], rec["sb_pre"]):
                if sid not in emitted_slots:
                    rebuilt.extend(slot_ops[sid])
                    emitted_slots.add(sid)
            rebuilt.append(LMOp(rec["kind"], rec["a"], rec["b"]))
        for sid, sops in enumerate(slot_ops):
            if sid not in emitted_slots:
                rebuilt.extend(sops)
                emitted_slots.add(sid)

        ops, _, _ = _fold_1q_runs_in_island(rebuilt)
        if not flipped:
            break

    return ops


def _build_clifford_candidate_ops(
    wires: Tuple[str, ...],
    perm: Sequence[int],
    gates: Sequence[Tuple[str, int, int, Fraction]],
    px: Sequence[int],
    pz: Sequence[int],
    is_adjoint: bool,
) -> List[List[LMOp]]:
    """Convert raw disentangling gates + Pauli bits into 2 candidate circuits:
    right-Pauli placement and left-Pauli placement (already mapped back through `perm`
    and inverted if `is_adjoint`).
    """
    n = len(wires)
    # Build body_ops = inv(g_L), ..., inv(g_1) in circuit order on wires[perm[i]]
    # Note: (g_L ... g_1) U = P_pauli  =>  U = g_1^dag ... g_L^dag P_pauli
    # In circuit order (right-to-left): first P_pauli, then g_L^dag, ..., g_1^dag.
    body_ops: List[LMOp] = []
    for k, a, b, ph in reversed(gates):
        wa = wires[perm[a]]
        if k in _UNITARY_2Q_KINDS:
            body_ops.append(LMOp(k, wa, wires[perm[b]]))
        elif k == "H":
            body_ops.append(LMOp("H", wa))
        else:
            body_ops.append(LMOp(k, wa, "", AffinePhase((-ph) % 2)))

    # Right-Pauli ops (executed before body_ops)
    right_paulis: List[LMOp] = []
    for q in range(n):
        w = wires[perm[q]]
        if pz[q]:
            right_paulis.append(LMOp("Z", w, "", AffinePhase(_ONE)))
        if px[q]:
            right_paulis.append(LMOp("X", w, "", AffinePhase(_ONE)))

    # Left-Pauli ops: P_left = U_body P_pauli U_body^dag (executed after body_ops)
    # Propagate single Pauli P_pauli forward through body_ops!
    w2i = {w: i for i, w in enumerate(wires)}
    lx = 0
    lz = 0
    for q in range(n):
        oi = perm[q]
        if px[q]:
            lx |= (1 << oi)
        if pz[q]:
            lz |= (1 << oi)
    ls = 0
    for op in body_ops:
        a = w2i[op.wire]
        b = w2i[op.other] if op.kind in _UNITARY_2Q_KINDS else -1
        lx, lz, ls = _conj_pauli_by_clifford_gate(op.kind, a, b, op.phase.offset, lx, lz, ls)

    left_paulis: List[LMOp] = []
    for oi in range(n):
        w = wires[oi]
        if (lz >> oi) & 1:
            left_paulis.append(LMOp("Z", w, "", AffinePhase(_ONE)))
        if (lx >> oi) & 1:
            left_paulis.append(LMOp("X", w, "", AffinePhase(_ONE)))

    cand_right = right_paulis + body_ops
    cand_left = body_ops + left_paulis

    if is_adjoint:
        cand_right = [_inv_pure_op(op) for op in reversed(cand_right)]
        cand_left = [_inv_pure_op(op) for op in reversed(cand_left)]

    return [cand_right, cand_left]


def _optimize_clifford_island(
    wires: Tuple[str, ...],
    ops: Sequence[LMOp],
    max_qubits: int,
) -> Optional[Tuple[List[LMOp], Fraction, Dict[str, Any]]]:
    """Pure-Python Bravyi-Latone-Maslov greedy symplectic synthesis for a Clifford island."""
    n = len(wires)
    if not (3 <= n <= max_qubits):
        return None
    if not all(_is_clifford_pure_op(op) for op in ops):
        return None

    st_old = _island_stats(wires, ops)
    if int(st_old["t_count"]) != 0 or int(st_old["two_qubit"]) < 4:
        return None

    w2i = {w: i for i, w in enumerate(wires)}

    # Extract exact forward tableau for U and U^dag
    orig_x, orig_z, orig_s = _extract_forward_tableau(n, w2i, ops)
    inv_ops = [_inv_pure_op(op) for op in reversed(ops)]
    adj_x, adj_z, adj_s = _extract_forward_tableau(n, w2i, inv_ops)

    # Deterministic pool: canonical + reversed + 15 deterministic shuffled permutations (= 17 total)
    rng = random.Random(20261205 ^ (n * 9973))
    perms: List[List[int]] = [list(range(n)), list(reversed(range(n)))]
    seen_p: Set[Tuple[int, ...]] = {tuple(perms[0]), tuple(perms[1])}
    attempts = 0
    while len(perms) < 17 and attempts < 64:
        attempts += 1
        p = list(range(n))
        rng.shuffle(p)
        tp = tuple(p)
        if tp not in seen_p:
            seen_p.add(tp)
            perms.append(p)

    def _permute_tableau(
        xr: Sequence[int], zr: Sequence[int], sr: Sequence[int], perm: Sequence[int]
    ) -> Tuple[List[int], List[int], List[int]]:
        """Relabel qubits so new index `ni` corresponds to original qubit `perm[ni]`."""
        nx = [0] * (2 * n)
        nz = [0] * (2 * n)
        ns = [0] * (2 * n)
        for ni in range(n):
            oi = perm[ni]
            # Destabilizer row ni <- original row oi; stabilizer row n+ni <- original row n+oi
            ns[ni] = sr[oi]
            ns[n + ni] = sr[n + oi]
            ox_d, oz_d = xr[oi], zr[oi]
            ox_s, oz_s = xr[n + oi], zr[n + oi]
            mx_d = mz_d = mx_s = mz_s = 0
            for nj in range(n):
                oj = perm[nj]
                if (ox_d >> oj) & 1:
                    mx_d |= (1 << nj)
                if (oz_d >> oj) & 1:
                    mz_d |= (1 << nj)
                if (ox_s >> oj) & 1:
                    mx_s |= (1 << nj)
                if (oz_s >> oj) & 1:
                    mz_s |= (1 << nj)
            nx[ni], nz[ni] = mx_d, mz_d
            nx[n + ni], nz[n + ni] = mx_s, mz_s
        return nx, nz, ns

    # Stage 1: Evaluate all 34 (perm x fwd/adj) candidates fast by (2Q, D2Q)
    raw_best_key: Optional[Tuple[int, int]] = None
    top_candidates: List[Tuple[Tuple[int, int], Sequence[int], List[Tuple[str, int, int, Fraction]], List[int], List[int], bool]] = []

    for is_adj, (bx, bz, bs) in ((False, (orig_x, orig_z, orig_s)), (True, (adj_x, adj_z, adj_s))):
        for perm in perms:
            px_t, pz_t, ps_t = _permute_tableau(bx, bz, bs, perm)
            gates, rpx, rpz = _blm_greedy_disentangle(n, px_t, pz_t, ps_t)
            # Fast 2Q count & depth_2q calculation
            w2q = [0] * n
            n2q = 0
            it_gates = gates if is_adj else reversed(gates)
            for gk, ga, gb, _ in it_gates:
                if gk in _UNITARY_2Q_KINDS:
                    n2q += 1
                    t_end = (w2q[ga] if w2q[ga] >= w2q[gb] else w2q[gb]) + 1
                    w2q[ga] = w2q[gb] = t_end
            d2q = max(w2q) if w2q else 0
            key2 = (n2q, d2q)
            if raw_best_key is None or key2 < raw_best_key:
                raw_best_key = key2
                top_candidates = [(key2, perm, gates, rpx, rpz, is_adj)]
            elif key2 == raw_best_key and len(top_candidates) < 4:
                top_candidates.append((key2, perm, gates, rpx, rpz, is_adj))

    old_key = (
        int(st_old["two_qubit"]),
        int(st_old["depth_2q"]),
        int(st_old["total_quantum_gates"]),
    )
    if raw_best_key is None or raw_best_key > (old_key[0], old_key[1]):
        return None

    # Stage 2: Polish top tied candidates (both right-Pauli and left-Pauli placement + local CX<->CZ flips)
    best_ops: Optional[List[LMOp]] = None
    best_stats: Optional[Dict[str, Any]] = None
    best_key = old_key

    for _, perm, gates, rpx, rpz, is_adj in top_candidates:
        for cand_raw in _build_clifford_candidate_ops(wires, perm, gates, rpx, rpz, is_adj):
            polished = _local_cx_cz_1q_polish(wires, cand_raw)
            st_c = _island_stats(wires, polished)
            ckey = (
                int(st_c["two_qubit"]),
                int(st_c["depth_2q"]),
                int(st_c["total_quantum_gates"]),
            )
            if ckey < best_key:
                best_key = ckey
                best_ops = polished
                best_stats = st_c

    if best_ops is None or best_stats is None:
        return None

    # Stage 3: Built-in exact O(n^3) symplectic tableau + Pauli-phase verification guard!
    syn_x, syn_z, syn_s = _extract_forward_tableau(n, w2i, best_ops)
    if syn_x != orig_x or syn_z != orig_z or syn_s != orig_s:
        return None

    # Stage 4: Exact global-phase alignment on n <= 14 (matches Tier 1 exact_scalar limit)
    gp_corr = Fraction(0)
    if n <= 14:
        gp_aligned = _align_global_phase_ket(wires, ops, best_ops)
        if gp_aligned is None:
            return None
        gp_corr = gp_aligned

    detail = {
        "qubits": n,
        "2q_before": st_old["two_qubit"],
        "2q_after": best_stats["two_qubit"],
        "d2q_before": st_old["depth_2q"],
        "d2q_after": best_stats["depth_2q"],
        "tot_before": st_old["total_quantum_gates"],
        "tot_after": best_stats["total_quantum_gates"],
    }
    return best_ops, gp_corr, detail


def pass_greedy_symplectic_clifford_island(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    max_qubits: int = 32,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass 3: Pure-Python Bravyi-Latone-Maslov greedy 2Q-minimizing symplectic Clifford synthesis."""
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < 4:
        return circ, False

    new_ops: List[LMOp] = []
    scalar = circ.scalar
    changed = False

    i = 0
    while i < n_ops:
        if not _is_pure_unitary_op(ops[i]):
            new_ops.append(ops[i])
            i += 1
            continue
        start = i
        while i < n_ops and _is_pure_unitary_op(ops[i]):
            i += 1
        run = ops[start:i]
        for c_wires, c_ops in _split_unitary_run_components(run):
            res = _optimize_clifford_island(c_wires, c_ops, max_qubits=max_qubits)
            if res is not None:
                opt_ops, gp_corr, detail = res
                new_ops.extend(opt_ops)
                if gp_corr != 0:
                    scalar = scalar.add_phase(gp_corr)
                changed = True
                _record(trace, "f5_greedy_symplectic_clifford", detail)
            else:
                new_ops.extend(c_ops)

    if not changed:
        return circ, False
    return _rebuild_circuit(circ, new_ops, scalar), True
