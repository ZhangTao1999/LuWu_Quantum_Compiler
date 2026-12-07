"""F1 Isometry, Clean-Ancilla AND/Unzip, Z-Copy Tree Rebalancing & Dual-Stabilizer Peeling Passes.

Implements three 100% general, algebraically exact, zero-hardcoding passes for
``LinearMapCircuit``:

  1. :func:`pass_clean_ancilla_and_and_unzip`:
     - **Sub-pass 2A (Exact 3-CX, 4-T Critical-Path-Oriented Clean-Target AND)**:
       Recognizes any clean-target ``PZ(t, 0/1)`` (including ``PZ(0); X(1)`` or
       post-G1 pre-folded ``PX(t, phi)``) + 3-wire unitary Toffoli/AND block across
       all 8 Boolean polarities ``(pa, pb, pt) in {0, 1}^3`` verified in ``O(1)`` on
       all 4 computational basis inputs ``|a, b>`` to ``< 1e-11`` (handling exact
       global phase and any linear control Z-phase residue), and replaces it with
       the exact 3-CX, 4-T sequence oriented by live 2Q depth ``early = argmin w_2q``,
       ``late = argmax w_2q``.
     - **Sub-pass 2B (Inductive Z-Diagonal Clean-Copy Toffoli Pair Unzip)**:
       Recognizes clean ancilla ``y`` starting with ``PZ(y, k)`` (``k in {0, 1}``),
       ``CX(z, y)``, optional ``CX(z, x)``, ``CCX_1(x, y, z)``, an arbitrary middle
       region ``M`` touching ``{x, y, z}`` purely Z-diagonally on ``{x, z}`` with no
       ops on ``y`` (and no ops on ``x`` when paired ``CX(z, x)`` is present),
       ``CCX_2(x, y, z)``, and optional matching ``CX(z, x)``.
       - Case A (``M`` does not touch ``z``): cancels ``CCX_1 * CCX_2 = I`` and
         paired ``CX(z, x)``.
       - Case B (``M`` touches ``z`` Z-diagonally): rewrites identically to
         ``AND_3CX(early=z, late=x, targ=y, pol) -> M[z -> y] ->
         AND_3CX^dag(early=z, late=x, targ=y, pol) -> CX(z, y) [+ X(y) if k==1]``,
         cancelling paired ``CX(z, x)``.
       Iterates to fixed point, unzipping nested MAJ/UMA hierarchies inside-out.

  2. :func:`pass_pz_cnot_tree_rebalance`:
     - Arbitrary-root Z-copy spanning-tree rebalancing: detects any wire ``r``
       fanning out via a spanning tree of ``m >= 3`` unconditional ``CX`` gates onto
       freshly prepared ``PZ(z_j, p_j)`` (``p_j in {0, 1}``) leaves. Whenever
       ``orig_local_d2q > ceil(log2(m + 1))``, rebuilds as an exact balanced binary
       doubling tree via a min-heap on ``(d_2q, tie, wire)`` achieving
       ``D2Q = ceil(log2(m + 1))``, ``m`` CNOTs, exact parity encoding directly into
       ``PZ(z_j, pi_j ^ pi_parent)`` (zero extra ``X`` gates, exact global phase 0).
     - Also runs :func:`_schedule_commuting_cz_runs`, a zero-ancilla Kempe-chain
       edge-coloring scheduler for commuting ``{CZ, Z}`` layers (exact ``Delta`` on
       bipartite graphs, ``<= Delta + 1`` in general, with duplicate-CZ cancellation).

  3. :func:`pass_dual_stabilizer_isometry_peel`:
     - Exact dual X+Z peeling for pure-Clifford CSS isometries
       (``{PX(0), PZ(0), CX}``, folding leading ``PZ(0); H -> PX(0)``) and bipartite
       ``{PX(0), CZ}`` graph states (``k = 0``, 2-coloring into ``(W, B)`` with
       output ``H`` on ``B``, folding any output ``H(b)`` where ``b`` is never a CX
       control backward into ``PX(b); CZ(*, b)``).
     - Uses incrementally maintained column bitmasks (inverted index), incremental
       dirty-generator sparsification, strong depth-aware tie-breaking, guaranteed
       termination, and a **mandatory** built-in exact ``O(n^3)`` symplectic
       Clifford tableau equivalence verifier before accepting.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import cmath
from collections import deque
from fractions import Fraction
import heapq
import math
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple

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
    "pass_clean_ancilla_and_and_unzip",
    "pass_pz_cnot_tree_rebalance",
    "pass_dual_stabilizer_isometry_peel",
    "_schedule_commuting_cz_runs",
]


# ---------------------------------------------------------------------------
# Constants & Lightweight Shared Helpers
# ---------------------------------------------------------------------------

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_ZERO_PHASE: AffinePhase = AffinePhase(Fraction(0))
_PI_PHASE: AffinePhase = AffinePhase(Fraction(1))
_UNITARY_2Q_KINDS: FrozenSet[str] = frozenset({"CX", "CZ"})
_UNITARY_1Q_KINDS: FrozenSet[str] = frozenset({"Z", "X", "H"})

if hasattr(int, "bit_count"):
    def _popcnt(x: int) -> int:
        return x.bit_count()
else:
    def _popcnt(x: int) -> int:
        return bin(x).count("1")


def _iter_bits(m: int) -> Iterator[int]:
    """Yield set bit indices of non-negative integer ``m`` in ascending order."""
    while m:
        lsb = m & -m
        yield lsb.bit_length() - 1
        m ^= lsb


def _record_trace(
    trace: Optional[List[Dict[str, Any]]],
    rule: str,
    detail: Any = None,
) -> None:
    if trace is not None:
        entry: Dict[str, Any] = {"rule": rule}
        if detail is not None:
            entry["detail"] = detail
        trace.append(entry)


def _op_wires(op: LMOp) -> Tuple[str, ...]:
    if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X"):
        return (op.wire, op.other)
    return (op.wire,)


def _build_wire_ops_index(ops: Sequence[LMOp]) -> Dict[str, List[int]]:
    idx: Dict[str, List[int]] = {}
    for i, op in enumerate(ops):
        idx.setdefault(op.wire, []).append(i)
        if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X"):
            idx.setdefault(op.other, []).append(i)
    return idx


def _rebuild_circuit(
    circ: LinearMapCircuit,
    ops: Sequence[LMOp],
    *,
    outputs: Optional[Tuple[str, ...]] = None,
    scalar: Optional[LinearMapScalar] = None,
) -> LinearMapCircuit:
    return LinearMapCircuit(
        inputs=circ.inputs,
        ops=tuple(ops),
        outputs=circ.outputs if outputs is None else outputs,
        classical_outputs=circ.classical_outputs,
        classical_map=dict(circ.classical_map),
        scalar=circ.scalar if scalar is None else scalar,
        regime=circ.regime,
        metadata=dict(circ.metadata),
    )


def _exp_i_pi(phase: Fraction) -> complex:
    p = phase % 2
    if p == 0:
        return 1.0 + 0.0j
    if p == Fraction(1, 2):
        return 0.0 + 1.0j
    if p == 1:
        return -1.0 + 0.0j
    if p == Fraction(3, 2):
        return 0.0 - 1.0j
    ang = math.pi * float(p)
    return complex(math.cos(ang), math.sin(ang))


def _prep_vec(kind: str, ph: Fraction) -> Tuple[complex, complex]:
    c = _exp_i_pi(ph)
    if kind == "PZ":
        return 0.5 * (1.0 + c), 0.5 * (1.0 - c)
    if kind == "PX":
        return _INV_SQRT2 + 0.0j, _INV_SQRT2 * c
    raise ValueError(f"Unexpected prep kind {kind!r}")


def _is_z_diag_on_wire(op: LMOp, w: str) -> bool:
    """Return True if op commutes with Z_w (leaves computational basis of w unchanged)."""
    k = op.kind
    if k == "Z":
        return True
    if k == "CZ":
        return True
    if k == "CX":
        return op.wire == w
    return False


def _local_2q_depth(ops: Sequence[LMOp]) -> int:
    w_2q: Dict[str, int] = {}
    mx = 0
    for op in ops:
        if op.kind in _UNITARY_2Q_KINDS:
            d = max(w_2q.get(op.wire, 0), w_2q.get(op.other, 0)) + 1
            w_2q[op.wire] = d
            w_2q[op.other] = d
            if d > mx:
                mx = d
    return mx


def _advance_w2q(op: LMOp, w_2q: Dict[str, int], bit_2q: Dict[str, int]) -> None:
    """Advance exact causal 2Q-depth timestamps (matching ``compute_stats``) in O(1)."""
    c_2 = 0
    ph = op.phase
    if ph.bits:
        for b in ph.bits:
            v = bit_2q.get(b, 0)
            if v > c_2:
                c_2 = v
    if ph.sign_bits:
        for b in ph.sign_bits:
            v = bit_2q.get(b, 0)
            if v > c_2:
                c_2 = v
    if op.cond is not None and op.cond.bits:
        for b in op.cond.bits:
            v = bit_2q.get(b, 0)
            if v > c_2:
                c_2 = v
    k = op.kind
    if k in ("PZ", "PX"):
        w_2q[op.wire] = c_2
    elif k in ("RESET_Z", "RESET_X"):
        w_2q[op.other] = max(w_2q.get(op.wire, 0), c_2)
    elif k in ("MZ", "MX"):
        bit_2q[op.other] = max(w_2q.get(op.wire, 0), c_2)
    elif k in ("CX", "CZ"):
        d = max(w_2q.get(op.wire, 0), w_2q.get(op.other, 0), c_2) + 1
        w_2q[op.wire] = d
        w_2q[op.other] = d
    elif k in ("Z", "X", "H"):
        if k in ("Z", "X") and ph.is_zero() and op.cond is None:
            return
        w_2q[op.wire] = max(w_2q.get(op.wire, 0), c_2)


def _local_z_and_cx_cleanup(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Fast O(|ops|) local cleanup: fuse commuting Zs and cancel adjacent identical CX/H pairs."""
    ops: List[Optional[LMOp]] = list(circ.ops)
    n = len(ops)
    if n == 0:
        return circ, False

    changed = False
    for sweep in range(4):
        sweep_changed = False
        wire_ops = _build_wire_ops_index([o for o in ops if o is not None])
        compact: List[Optional[LMOp]] = [o for o in ops if o is not None]
        m = len(compact)
        pos_in_w: Dict[Tuple[int, str], int] = {}
        for w, lst in wire_ops.items():
            for p, idx in enumerate(lst):
                pos_in_w[(idx, w)] = p

        for i in range(m):
            op = compact[i]
            if op is None:
                continue
            k = op.kind
            if k in ("Z", "X") and op.cond is None and op.phase.is_zero():
                compact[i] = None
                sweep_changed = True
                continue
            if k == "Z" and op.cond is None and op.phase.is_const():
                w = op.wire
                wl = wire_ops[w]
                p = pos_in_w[(i, w)] - 1
                hops = 0
                while p >= 0 and hops < 32:
                    j = wl[p]
                    p -= 1
                    prev = compact[j]
                    if prev is None:
                        continue
                    hops += 1
                    if prev.kind == "Z" and prev.cond is None and prev.phase.can_add(op.phase):
                        merged = prev.phase + op.phase
                        compact[j] = None
                        sweep_changed = True
                        if merged.is_zero():
                            compact[i] = None
                            op = None
                            break
                        op = LMOp("Z", w, "", merged, None)
                        compact[i] = op
                        continue
                    if prev.kind == "CZ" or (prev.kind == "CX" and prev.wire == w):
                        continue
                    break
            elif k == "CX" and op.cond is None:
                c, t = op.wire, op.other
                # Look back on c across Z(c) and on t across X(t)
                wc, wt = wire_ops[c], wire_ops[t]
                pc = pos_in_w[(i, c)] - 1
                found_c = -1
                hops = 0
                while pc >= 0 and hops < 16:
                    ic = wc[pc]
                    pc -= 1
                    oc = compact[ic]
                    if oc is None:
                        continue
                    hops += 1
                    if oc.kind == "Z":
                        continue
                    if oc.kind == "CX" and oc.cond is None and oc.wire == c and oc.other == t:
                        found_c = ic
                    break
                if found_c >= 0:
                    pt = pos_in_w[(i, t)] - 1
                    found_t = -1
                    hops = 0
                    while pt >= 0 and hops < 16:
                        it = wt[pt]
                        pt -= 1
                        ot = compact[it]
                        if ot is None:
                            continue
                        hops += 1
                        if ot.kind == "X":
                            continue
                        if it == found_c:
                            found_t = it
                        break
                    if found_t == found_c:
                        compact[found_c] = None
                        compact[i] = None
                        sweep_changed = True
                        _record_trace(trace, "f1_local_cx_cancel", (c, t))
            elif k == "H" and op.cond is None:
                w = op.wire
                wl = wire_ops[w]
                p = pos_in_w[(i, w)] - 1
                while p >= 0:
                    j = wl[p]
                    p -= 1
                    prev = compact[j]
                    if prev is None:
                        continue
                    if prev.kind == "H" and prev.cond is None:
                        compact[j] = None
                        compact[i] = None
                        sweep_changed = True
                        _record_trace(trace, "f1_local_hh_cancel", w)
                    break

        ops = [o for o in compact if o is not None]
        if sweep_changed:
            changed = True
        else:
            break

    if not changed:
        return circ, False
    return _rebuild_circuit(circ, [o for o in ops if o is not None]), True


# ===========================================================================
# PASS 1: Clean-Ancilla 3-CX 4-T AND (2A) & Inductive Toffoli Unzip (2B)
# ===========================================================================

def _and3cx_params(
    p_early: int,
    p_late: int,
    p_targ: int,
) -> Tuple[Fraction, Fraction, Fraction, Fraction, Fraction, Fraction]:
    """Exact (p0, p1, p2, p3, sph, gp_template) for 3-CX, 4-T clean-target AND.

    Computes ``|e, l> -> exp(-i*pi*gp_template) |e, l, ((e ^ p_early) & (l ^ p_late)) ^ p_targ>``
    via:
        ``PX(t, p0); CX(e, t); Z(t, p1); CX(l, t); Z(t, p2); CX(e, t); Z(t, p3); H(t); Z(t, sph)``
    so adding ``gp_template`` to ``circ.scalar`` makes the map exact with scalar +1.
    """
    se = 1 - 2 * (p_early & 1)
    sl = 1 - 2 * (p_late & 1)
    st = 1 - 2 * (p_targ & 1)
    p0 = Fraction(-st * sl, 4) % 2
    p1 = Fraction(st * se * sl, 4) % 2
    p2 = Fraction(-st * se, 4) % 2
    p3 = (Fraction(p_targ & 1, 1) + Fraction(st, 4)) % 2
    sph = Fraction(1, 2)
    f00 = ((p_early & 1) & (p_late & 1)) ^ (p_targ & 1)
    gp_template = Fraction(3, 2) if f00 else Fraction(0)
    return p0, p1, p2, p3, sph, gp_template


def _emit_and_3cx(
    early: str,
    late: str,
    targ: str,
    p_early: int,
    p_late: int,
    p_targ: int,
) -> Tuple[List[LMOp], Fraction]:
    """Emit exact 3-CX, 4-T clean-target AND ops + scalar phase correction."""
    p0, p1, p2, p3, sph, gp_template = _and3cx_params(p_early, p_late, p_targ)
    ops_out = [
        LMOp("PX", targ, "", AffinePhase(p0), None),
        LMOp("CX", early, targ),
        LMOp("Z", targ, "", AffinePhase(p1), None),
        LMOp("CX", late, targ),
        LMOp("Z", targ, "", AffinePhase(p2), None),
        LMOp("CX", early, targ),
        LMOp("Z", targ, "", AffinePhase(p3), None),
        LMOp("H", targ),
        LMOp("Z", targ, "", AffinePhase(sph), None),
    ]
    return ops_out, gp_template


def _emit_and_3cx_dag(
    early: str,
    late: str,
    targ: str,
    p_early: int,
    p_late: int,
    p_targ: int,
) -> List[LMOp]:
    """Emit exact unitary adjoint of 3-CX, 4-T clean-target AND (maps |e, l, f(e, l)> -> |e, l, 0>).

    Note: ``AND_3CX`` followed by ``AND_3CX^dag`` cancels ``gp_template`` identically (net phase 0).
    """
    p0, p1, p2, p3, sph, _ = _and3cx_params(p_early, p_late, p_targ)
    return [
        LMOp("Z", targ, "", AffinePhase((-sph) % 2), None),
        LMOp("H", targ),
        LMOp("Z", targ, "", AffinePhase((-p3) % 2), None),
        LMOp("CX", early, targ),
        LMOp("Z", targ, "", AffinePhase((-p2) % 2), None),
        LMOp("CX", late, targ),
        LMOp("Z", targ, "", AffinePhase((-p1) % 2), None),
        LMOp("CX", early, targ),
        LMOp("Z", targ, "", AffinePhase((-p0) % 2), None),
        LMOp("H", targ),
    ]


def _emit_and_3cx_dag_fused_cx(
    early: str,
    late: str,
    targ: str,
    p_early: int,
    p_late: int,
    p_targ: int,
    k_bit: int = 0,
) -> List[LMOp]:
    """Emit exact 3-2Q-gate fusion of ``AND_3CX^dag(early, late -> targ, pol); CX(early, targ); [X(targ, k)]``.

    Uses exact Clifford identities (global phase = +1):
      1. ``H(t); {Z(t, a), CX(u, t)}; H(t) === {X(t, a), CZ(u, t)}`` (eliminates both H gates!)
      2. ``CZ(e, t); X(t, -p0); CX(e, t) === Z(e, 3/2); Z(t, 3/2); CX(e, t); Z(t, 1/2); X(t, -p0)``
         (collapses 4 two-qubit gates -> 3 two-qubit gates, staying purely Z-diagonal on ``late``!).
    """
    p0, p1, p2, p3, sph, _ = _and3cx_params(p_early, p_late, p_targ)
    x_tail = (Fraction(k_bit & 1, 1) - p0) % 2
    ops_out: List[LMOp] = [
        LMOp("Z", targ, "", AffinePhase((-sph) % 2), None),
        LMOp("X", targ, "", AffinePhase((-p3) % 2), None),
        LMOp("CZ", early, targ),
        LMOp("X", targ, "", AffinePhase((-p2) % 2), None),
        LMOp("CZ", late, targ),
        LMOp("X", targ, "", AffinePhase((-p1) % 2), None),
        LMOp("Z", early, "", AffinePhase(Fraction(3, 2)), None),
        LMOp("Z", targ, "", AffinePhase(Fraction(3, 2)), None),
        LMOp("CX", early, targ),
        LMOp("Z", targ, "", AffinePhase(Fraction(1, 2)), None),
    ]
    if x_tail != 0:
        ops_out.append(LMOp("X", targ, "", AffinePhase(x_tail), None))
    return ops_out


def _analyze_3q_clean_and(
    prep_op: LMOp,
    block_ops: Sequence[LMOp],
    wa: str,
    wb: str,
    wt: str,
    *,
    tol: float = 1e-11,
) -> Optional[Tuple[int, int, int, Fraction, Fraction, Fraction]]:
    """Verify in O(1) (4 computational basis inputs) if ``prep_op + block_ops`` is a clean-target AND.

    Checks whether on all 4 inputs ``|a, b> in {0, 1}^2``:
        ``prep_op + block_ops: |a, b> -> exp(i*pi*(gp + c_a*a + c_b*b)) |a, b, f(a, b)>``
    where ``f(a, b) = ((a ^ pa) & (b ^ pb)) ^ pt`` is any of the 8 Boolean AND/NAND/OR/NOR
    polarities (weight 1 or 3 truth table) and the relative phase has zero quadratic ``a*b`` term.

    Returns ``(pa, pb, pt, gp, c_a, c_b)`` or None.
    """
    if prep_op.kind not in ("PZ", "PX") or prep_op.cond is not None or not prep_op.phase.is_const():
        return None

    wmap = {wa: 0, wb: 1, wt: 2}
    p0, p1 = _prep_vec(prep_op.kind, prep_op.phase.offset)

    truth: List[int] = [0] * 4
    amps: List[complex] = [0.0 + 0.0j] * 4

    for ab in range(4):
        x0 = (ab >> 1) & 1  # wa
        x1 = ab & 1         # wb
        state = [0.0 + 0.0j] * 8
        state[(x0 << 2) | (x1 << 1) | 0] = p0
        state[(x0 << 2) | (x1 << 1) | 1] = p1

        for op in block_ops:
            if op.cond is not None or not op.phase.is_const():
                return None
            k = op.kind
            if k == "H":
                iw = wmap.get(op.wire)
                if iw is None:
                    return None
                bit = 1 << (2 - iw)
                for s in range(8):
                    if not (s & bit):
                        u0, u1 = state[s], state[s | bit]
                        state[s] = _INV_SQRT2 * (u0 + u1)
                        state[s | bit] = _INV_SQRT2 * (u0 - u1)
            elif k == "Z":
                iw = wmap.get(op.wire)
                if iw is None:
                    return None
                bit = 1 << (2 - iw)
                c = _exp_i_pi(op.phase.offset)
                for s in range(8):
                    if s & bit:
                        state[s] *= c
            elif k == "X":
                iw = wmap.get(op.wire)
                if iw is None:
                    return None
                bit = 1 << (2 - iw)
                c = _exp_i_pi(op.phase.offset)
                a_m = 0.5 * (1.0 + c)
                b_m = 0.5 * (1.0 - c)
                for s in range(8):
                    if not (s & bit):
                        u0, u1 = state[s], state[s | bit]
                        state[s] = a_m * u0 + b_m * u1
                        state[s | bit] = b_m * u0 + a_m * u1
            elif k == "CX":
                ic = wmap.get(op.wire)
                it = wmap.get(op.other)
                if ic is None or it is None:
                    return None
                cb = 1 << (2 - ic)
                tb = 1 << (2 - it)
                for s in range(8):
                    if (s & cb) and not (s & tb):
                        state[s], state[s | tb] = state[s | tb], state[s]
            elif k == "CZ":
                ia = wmap.get(op.wire)
                ib = wmap.get(op.other)
                if ia is None or ib is None:
                    return None
                ba = 1 << (2 - ia)
                bb = 1 << (2 - ib)
                for s in range(8):
                    if (s & ba) and (s & bb):
                        state[s] = -state[s]
            else:
                return None

        idx0 = (x0 << 2) | (x1 << 1) | 0
        idx1 = idx0 | 1
        a0 = state[idx0]
        a1 = state[idx1]
        if abs(abs(a0) - 1.0) <= tol and abs(a1) <= tol:
            ft = 0
            amp = a0
            want = idx0
        elif abs(abs(a1) - 1.0) <= tol and abs(a0) <= tol:
            ft = 1
            amp = a1
            want = idx1
        else:
            return None

        # Ensure all other 6 basis amplitudes are strictly zero
        for s in range(8):
            if s != want and abs(state[s]) > tol:
                return None

        truth[ab] = ft
        amps[ab] = amp

    # Check if truth table is one of the 8 AND/NAND/OR/NOR polarities (weight 1 or 3)
    w_sum = sum(truth)
    if w_sum == 1:
        uniq = truth.index(1)
        pa = 1 - ((uniq >> 1) & 1)
        pb = 1 - (uniq & 1)
        pt = 0
    elif w_sum == 3:
        uniq = truth.index(0)
        pa = 1 - ((uniq >> 1) & 1)
        pb = 1 - (uniq & 1)
        pt = 1
    else:
        return None

    # Verify zero quadratic phase defect: amps[0]*amps[3] == amps[1]*amps[2]
    if abs(amps[0] * amps[3] - amps[1] * amps[2]) > tol:
        return None

    # Snap exact gp, c_a, c_b
    gp_rad = cmath.phase(amps[0])
    ca_rad = cmath.phase(amps[2] / amps[0])
    cb_rad = cmath.phase(amps[1] / amps[0])

    gp = snap_angle_to_fraction(gp_rad, max_denom=10000, tol=1e-10) % 2
    ca = snap_angle_to_fraction(ca_rad, max_denom=10000, tol=1e-10) % 2
    cb = snap_angle_to_fraction(cb_rad, max_denom=10000, tol=1e-10) % 2

    # Final exact amplitude verification on all 4 basis states
    for ab in range(4):
        x0 = (ab >> 1) & 1
        x1 = ab & 1
        expected = _exp_i_pi((gp + ca * x0 + cb * x1) % 2)
        if abs(amps[ab] - expected) > tol:
            return None

    return pa, pb, pt, gp, ca, cb


def _verify_3q_ccz_with_residue(
    block_ops: Sequence[LMOp],
    wa: str,
    wb: str,
    wt: str,
) -> Optional[Tuple[Fraction, Fraction]]:
    """Verify in O(1) (8 basis states) that a {CX, Z} block equals CCZ(wa, wb, wt) * Z(wa, ra) * Z(wb, rb).

    Returns ``(ra, rb)`` if exact, else None.
    """
    wmap = {wa: 0, wb: 1, wt: 2}
    phases: List[Fraction] = [Fraction(0)] * 8
    for x in range(8):
        bits = [(x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1]
        ph = Fraction(0)
        for op in block_ops:
            if op.cond is not None or not op.phase.is_const():
                return None
            if op.kind == "CX":
                ic = wmap.get(op.wire)
                it = wmap.get(op.other)
                if ic is None or it is None:
                    return None
                bits[it] ^= bits[ic]
            elif op.kind == "Z":
                iw = wmap.get(op.wire)
                if iw is None:
                    return None
                if bits[iw]:
                    ph = (ph + op.phase.offset) % 2
            else:
                return None
        if bits[0] != ((x >> 0) & 1) or bits[1] != ((x >> 1) & 1) or bits[2] != ((x >> 2) & 1):
            return None
        phases[x] = ph

    ra = phases[1]  # (1, 0, 0)
    rb = phases[2]  # (0, 1, 0)
    for x in range(8):
        x0 = (x >> 0) & 1
        x1 = (x >> 1) & 1
        x2 = (x >> 2) & 1
        expected = (ra * x0 + rb * x1 + (1 if (x0 & x1 & x2) else 0)) % 2
        if phases[x] != expected:
            return None
    return ra, rb


def _verify_3q_identity_phase_poly(
    block_ops: Sequence[LMOp],
    wa: str,
    wb: str,
    wt: str,
) -> Optional[Tuple[Fraction, Fraction]]:
    """Verify in O(1) if a {CX, Z} block equals Z(wa, ra) * Z(wb, rb) (zero z-dependence and zero x*y)."""
    wmap = {wa: 0, wb: 1, wt: 2}
    phases: List[Fraction] = [Fraction(0)] * 8
    for x in range(8):
        bits = [(x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1]
        ph = Fraction(0)
        for op in block_ops:
            if op.cond is not None or not op.phase.is_const():
                return None
            if op.kind == "CX":
                ic = wmap.get(op.wire)
                it = wmap.get(op.other)
                if ic is None or it is None:
                    return None
                bits[it] ^= bits[ic]
            elif op.kind == "Z":
                iw = wmap.get(op.wire)
                if iw is None:
                    return None
                if bits[iw]:
                    ph = (ph + op.phase.offset) % 2
            else:
                return None
        if bits[0] != ((x >> 0) & 1) or bits[1] != ((x >> 1) & 1) or bits[2] != ((x >> 2) & 1):
            return None
        phases[x] = ph

    ra = phases[1]
    rb = phases[2]
    for x in range(8):
        x0 = (x >> 0) & 1
        x1 = (x >> 1) & 1
        if phases[x] != (ra * x0 + rb * x1) % 2:
            return None
    return ra, rb


def _extract_3q_h_block_at(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    targ: str,
    h_start_pos: int,
    *,
    want_identity: bool = False,
) -> Optional[Tuple[str, str, List[int], int, Fraction, Fraction]]:
    """Extract a 3-qubit H(targ); {CX, Z}; H(targ) block equal to CCX (or identity) + Z(a, ra) Z(b, rb).

    Returns ``(wa, wb, block_op_indices, h2_pos_in_targ, ra, rb)`` or None.
    """
    t_list = wire_ops[targ]
    if h_start_pos >= len(t_list):
        return None
    h1_idx = t_list[h_start_pos]
    if ops[h1_idx].kind != "H" or ops[h1_idx].cond is not None:
        return None

    ctrls_seen: List[str] = []
    h2_pos = -1
    for p in range(h_start_pos + 1, min(len(t_list), h_start_pos + 16)):
        g = ops[t_list[p]]
        if g.cond is not None or not g.phase.is_const():
            return None
        if g.kind == "H":
            h2_pos = p
            break
        if g.kind == "CX" and g.other == targ:
            if g.wire not in ctrls_seen:
                ctrls_seen.append(g.wire)
        elif g.kind == "Z":
            continue
        else:
            return None

    if h2_pos < 0 or len(ctrls_seen) != 2:
        return None
    wa, wb = ctrls_seen[0], ctrls_seen[1]
    h2_idx = t_list[h2_pos]
    trio = {wa, wb, targ}

    merged_set: Set[int] = set()
    for w in (wa, wb, targ):
        wl = wire_ops[w]
        i0 = bisect_left(wl, h1_idx)
        i1 = bisect_right(wl, h2_idx)
        for k in range(i0, i1):
            op_i = wl[k]
            g = ops[op_i]
            if any(ww not in trio for ww in _op_wires(g)):
                return None
            merged_set.add(op_i)
    core = sorted(merged_set)
    if len(core) > 22:
        return None

    def _check(indices: List[int]) -> Optional[Tuple[Fraction, Fraction]]:
        inner: List[LMOp] = []
        h_cnt = 0
        for idx in indices:
            g = ops[idx]
            if g.kind == "H" and g.wire == targ and g.cond is None:
                h_cnt += 1
            else:
                inner.append(g)
        if h_cnt != 2:
            return None
        n_cx = sum(1 for g in inner if g.kind == "CX")
        if n_cx < (2 if want_identity else 4):
            return None
        if want_identity:
            return _verify_3q_identity_phase_poly(inner, wa, wb, targ)
        return _verify_3q_ccz_with_residue(inner, wa, wb, targ)

    res = _check(core)
    if res is not None:
        return wa, wb, core, h2_pos, res[0], res[1]

    # Extend right on {wa, wb} only (handles standard 7-T Toffoli & post-G1 Clifford CCX^2!)
    wl_a, wl_b = wire_ops[wa], wire_ops[wb]
    pa = bisect_right(wl_a, h2_idx)
    pb = bisect_right(wl_b, h2_idx)
    extra: List[int] = []
    seen_e: Set[int] = set()
    for _ in range(8):
        ca = wl_a[pa] if pa < len(wl_a) else None
        cb = wl_b[pb] if pb < len(wl_b) else None
        if ca is None and cb is None:
            break
        if ca is not None and (cb is None or ca <= cb):
            nxt_i = ca
            pa += 1
            if cb == ca:
                pb += 1
        else:
            nxt_i = cb  # type: ignore[assignment]
            pb += 1
        if nxt_i in seen_e:
            continue
        g = ops[nxt_i]
        if g.cond is not None or not g.phase.is_const():
            break
        if (g.kind == "Z" and g.wire in (wa, wb)) or (g.kind == "CX" and {g.wire, g.other} == {wa, wb}):
            seen_e.add(nxt_i)
            extra.append(nxt_i)
            trial = core + extra
            res2 = _check(trial)
            if res2 is not None:
                return wa, wb, trial, h2_pos, res2[0], res2[1]
        else:
            break

    return None


def _cancel_identity_h_phasepoly_blocks(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Eliminate 3-wire H(t); {CX, Z}; H(t) blocks whose phase polynomial is identically linear on controls.

    Handles post-G1 merged ``CCX * CCX = I`` Clifford blocks in O(|ops|).
    """
    ops = circ.ops
    if len(ops) < 6:
        return circ, False

    wire_ops = _build_wire_ops_index(ops)
    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    locked: Set[int] = set()
    changed = False

    for i, op in enumerate(ops):
        if i in locked or op.kind != "H" or op.cond is not None:
            continue
        w = op.wire
        wl = wire_ops[w]
        pos = bisect_left(wl, i)
        res = _extract_3q_h_block_at(ops, wire_ops, w, pos, want_identity=True)
        if res is None:
            continue
        wa, wb, blk, _, ra, rb = res
        if any(idx in locked for idx in blk):
            continue
        if ra != 0:
            wa_idxs = [idx for idx in blk if wa in _op_wires(ops[idx])]
            wa_anchor = wa_idxs[-1] if wa_idxs else blk[-1]
            insert_at.setdefault(wa_anchor, []).append(LMOp("Z", wa, "", AffinePhase(ra), None))
        if rb != 0:
            wb_idxs = [idx for idx in blk if wb in _op_wires(ops[idx])]
            wb_anchor = wb_idxs[-1] if wb_idxs else blk[-1]
            insert_at.setdefault(wb_anchor, []).append(LMOp("Z", wb, "", AffinePhase(rb), None))
        delete_indices.update(blk)
        locked.update(blk)
        changed = True
        _record_trace(trace, "f1_cancel_identity_ccx2", {"targ": w, "ctrls": [wa, wb], "ops_removed": len(blk)})

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for i, op in enumerate(ops):
        if i in insert_at:
            new_ops.extend(insert_at[i])
        if i not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops), True


def _subpass_2b_clean_copy_toffoli_unzip(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-pass 2B: Inductive Z-diagonal clean-copy Toffoli pair unzip (iterated to fixed point)."""
    cur = circ
    any_changed = False

    # First clear any post-G1 merged CCX^2 = I Clifford blocks & adjacent CX cancellations
    cur, ch0 = _cancel_identity_h_phasepoly_blocks(cur, trace)
    if ch0:
        any_changed = True
        cur, _ = _local_z_and_cx_cleanup(cur, trace)

    max_iters = max(len(cur.ops) // 4 + 4, 16)
    for _ in range(max_iters):
        ops = cur.ops
        n_ops = len(ops)
        if n_ops < 12:
            break

        ext_in: Set[str] = set(cur.inputs)
        wire_ops = _build_wire_ops_index(ops)

        # Collect candidate clean wires `y` starting with PZ(y, 0/1) [; X(y, 1)] ; CX(z, y)
        # Process innermost (largest CX(z, y) index) first so nested hierarchies unzip in 1 sweep per level!
        cands: List[Tuple[int, str, int, Optional[int], int, int, str]] = []
        for y, y_list in wire_ops.items():
            if y in ext_in or len(y_list) < 5:
                continue
            p0 = ops[y_list[0]]
            if p0.kind != "PZ" or p0.cond is not None or not p0.phase.is_const():
                continue
            if p0.phase.offset not in (0, 1):
                continue
            k_bit = int(p0.phase.offset)
            pos = 1
            x_init_idx: Optional[int] = None
            if pos < len(y_list):
                g1 = ops[y_list[pos]]
                if g1.kind == "X" and g1.cond is None and g1.phase.is_const() and g1.phase.offset == 1:
                    k_bit ^= 1
                    x_init_idx = y_list[pos]
                    pos += 1
            if pos >= len(y_list):
                continue
            cxy_idx = y_list[pos]
            cxy = ops[cxy_idx]
            if cxy.kind != "CX" or cxy.cond is not None or cxy.other != y:
                continue
            z = cxy.wire
            if z == y:
                continue
            cands.append((cxy_idx, y, y_list[0], x_init_idx, pos, k_bit, z))

        if not cands:
            break

        # Sort descending by cxy_idx (innermost first!)
        cands.sort(key=lambda item: item[0], reverse=True)

        step_fired = False
        for cxy_idx, y, prep_idx, x_init_idx, y_cxy_pos, k_bit, z in cands:
            y_list = wire_ops[y]
            z_list = wire_ops[z]
            pz_cxy = bisect_left(z_list, cxy_idx)
            if pz_cxy >= len(z_list) or z_list[pz_cxy] != cxy_idx:
                continue

            # Look immediately after CX(z, y) on z for optional CX(z, x) followed by H(z) of CCX_1
            idx_czx1: Optional[int] = None
            cand_x_from_czx: Optional[str] = None
            h1_z_pos = pz_cxy + 1
            if h1_z_pos < len(z_list):
                gz = ops[z_list[h1_z_pos]]
                if gz.kind == "CX" and gz.cond is None and gz.wire == z and gz.other != y:
                    idx_czx1 = z_list[h1_z_pos]
                    cand_x_from_czx = gz.other
                    h1_z_pos += 1

            # Also check if CX(z, x) appeared right BEFORE CX(z, y) on z (commuting controls!)
            if idx_czx1 is None and pz_cxy > 0:
                gz_prev = ops[z_list[pz_cxy - 1]]
                if gz_prev.kind == "CX" and gz_prev.cond is None and gz_prev.wire == z and gz_prev.other != y:
                    # Only tentatively remember; verify against CCX_1's actual control x below
                    pass

            if h1_z_pos >= len(z_list) or ops[z_list[h1_z_pos]].kind != "H":
                continue

            ccx1 = _extract_3q_h_block_at(ops, wire_ops, z, h1_z_pos, want_identity=False)
            if ccx1 is None:
                continue
            wa1, wb1, blk1, _, ra1, rb1 = ccx1
            if y not in (wa1, wb1):
                continue
            x = wb1 if wa1 == y else wa1
            rx1 = rb1 if wa1 == y else ra1
            ry1 = ra1 if wa1 == y else rb1
            if x == y or x == z:
                continue

            # Re-verify optional CX(z, x) consistency with x
            if idx_czx1 is not None:
                if cand_x_from_czx != x:
                    continue
                # Verify nothing on x between idx_czx1 and blk1[0]
                xl = wire_ops[x]
                px0 = bisect_right(xl, idx_czx1)
                px1 = bisect_left(xl, blk1[0])
                if px0 != px1:
                    continue
            else:
                # Check if CX(z, x) was immediately BEFORE CX(z, y) on z (commuting with CX(z, y))
                if pz_cxy > 0:
                    gz_prev = ops[z_list[pz_cxy - 1]]
                    if gz_prev.kind == "CX" and gz_prev.cond is None and gz_prev.wire == z and gz_prev.other == x:
                        xl = wire_ops[x]
                        px0 = bisect_right(xl, z_list[pz_cxy - 1])
                        px1 = bisect_left(xl, blk1[0])
                        if px0 == px1:
                            idx_czx1 = z_list[pz_cxy - 1]

            c_zx = 1 if idx_czx1 is not None else 0

            # Verify no ops on y between CX(z, y) and blk1
            py_after_cxy = bisect_right(y_list, cxy_idx)
            if py_after_cxy >= len(y_list) or y_list[py_after_cxy] < blk1[0]:
                continue
            # Ensure first op on y after CX(z, y) belongs to blk1
            blk1_set = set(blk1)
            if y_list[py_after_cxy] not in blk1_set:
                continue

            # Find exact closing H(z) of blk1 and verify ZERO ops on z sit in (h2_idx_1, blk1[-1]]
            z_in_blk1 = [idx for idx in blk1 if z in _op_wires(ops[idx])]
            if not z_in_blk1:
                continue
            h2_idx_1 = z_in_blk1[-1]
            h2_pos_1 = bisect_left(z_list, h2_idx_1)
            if h2_pos_1 + 1 < len(z_list) and z_list[h2_pos_1 + 1] <= blk1[-1]:
                continue

            # Walk forward on z immediately after h2_idx_1 across purely Z-diagonal ops on z until H(z) of CCX_2!
            pz_mid = h2_pos_1 + 1
            m_z_ops: List[int] = []
            h2_z_pos = -1
            valid_mid_z = True
            while pz_mid < len(z_list):
                op_i = z_list[pz_mid]
                gz = ops[op_i]
                if gz.kind == "H" and gz.cond is None:
                    h2_z_pos = pz_mid
                    break
                if not _is_z_diag_on_wire(gz, z):
                    valid_mid_z = False
                    break
                if y in _op_wires(gz):
                    valid_mid_z = False
                    break
                if c_zx == 1 and x in _op_wires(gz):
                    valid_mid_z = False
                    break
                m_z_ops.append(op_i)
                pz_mid += 1

            if not valid_mid_z or h2_z_pos < 0:
                continue

            ccx2 = _extract_3q_h_block_at(ops, wire_ops, z, h2_z_pos, want_identity=False)
            if ccx2 is None:
                continue
            wa2, wb2, blk2, _, ra2, rb2 = ccx2
            if {wa2, wb2} != {x, y}:
                continue
            rx2 = rb2 if wa2 == y else ra2
            ry2 = ra2 if wa2 == y else rb2

            if blk1[-1] >= blk2[0]:
                continue
            blk2_set = set(blk2)
            if blk1_set & blk2_set:
                continue
            # Verify ZERO external ops on z sit inside (h2_idx_2, blk2[-1]]
            z_in_blk2 = [idx for idx in blk2 if z in _op_wires(ops[idx])]
            if not z_in_blk2:
                continue
            h2_idx_2 = z_in_blk2[-1]
            h2_pos_2 = bisect_left(z_list, h2_idx_2)
            if h2_pos_2 + 1 < len(z_list) and z_list[h2_pos_2 + 1] <= blk2[-1]:
                continue

            # Verify ZERO ops on y strictly between blk1[-1] and blk2[0]
            if bisect_right(y_list, blk1[-1]) != bisect_left(y_list, blk2[0]):
                continue
            # Also ensure first op on y >= blk2[0] belongs to blk2
            py_b2 = bisect_left(y_list, blk2[0])
            if py_b2 >= len(y_list) or y_list[py_b2] not in blk2_set:
                continue

            # Verify ops on x strictly between blk1[-1] and blk2[0]
            xl = wire_ops[x]
            px_lo = bisect_right(xl, blk1[-1])
            px_hi = bisect_left(xl, blk2[0])
            if c_zx == 1:
                if px_lo != px_hi:
                    continue
            else:
                x_mid_ok = True
                for k_i in range(px_lo, px_hi):
                    gx = ops[xl[k_i]]
                    if not _is_z_diag_on_wire(gx, x) or y in _op_wires(gx):
                        x_mid_ok = False
                        break
                if not x_mid_ok:
                    continue

            # If c_zx == 1, verify matching CX(z, x) immediately after blk2 on both z and x
            idx_czx2: Optional[int] = None
            if c_zx == 1:
                pz_after = bisect_right(z_list, blk2[-1])
                px_after = bisect_right(xl, blk2[-1])
                if pz_after >= len(z_list) or px_after >= len(xl):
                    continue
                if z_list[pz_after] != xl[px_after]:
                    continue
                g_after = ops[z_list[pz_after]]
                if g_after.kind != "CX" or g_after.cond is not None or g_after.wire != z or g_after.other != x:
                    continue
                idx_czx2 = z_list[pz_after]

            # Residue phases from post-G1 phase pulling
            rx_tot = (rx1 + rx2) % 2
            ry_tot = (ry1 + ry2) % 2
            if c_zx == 1 and rx_tot != 0:
                # Only cancel paired CX(z, x) cleanly when rx_tot == 0
                continue

            # Rewrite!
            if not m_z_ops:
                # Case A: M does NOT touch z -> cancel CCX_1 * CCX_2 = I and paired CX(z, x)!
                del_set: Set[int] = set(blk1) | set(blk2)
                if idx_czx1 is not None:
                    del_set.add(idx_czx1)
                if idx_czx2 is not None:
                    del_set.add(idx_czx2)
                res_ops: List[LMOp] = []
                if rx_tot != 0:
                    res_ops.append(LMOp("Z", x, "", AffinePhase(rx_tot), None))
                if ry_tot != 0:
                    res_ops.append(LMOp("Z", y, "", AffinePhase(ry_tot), None))

                anchor = blk2[-1]
                new_ops: List[LMOp] = []
                for idx, op in enumerate(ops):
                    if idx == anchor:
                        new_ops.extend(res_ops)
                    if idx not in del_set:
                        new_ops.append(op)

                cur = _rebuild_circuit(cur, new_ops)
                _record_trace(
                    trace,
                    "f1_clean_copy_ccx_pair_cancel",
                    {"x": x, "y": y, "z": z, "c_zx": c_zx, "k": k_bit},
                )
                any_changed = True
                step_fired = True
                break
            else:
                # Case B: M touches z Z-diagonally -> exact unzip!
                # Polarity of f(e=z, l=x) = z ^ ((x ^ (c_zx & z)) & (z ^ k)):
                #   c_zx=1, k=0 -> z & x           -> (p_e=0, p_l=0, p_t=0)
                #   c_zx=1, k=1 -> z | x           -> (p_e=1, p_l=1, p_t=1)
                #   c_zx=0, k=0 -> z & (~x)        -> (p_e=0, p_l=1, p_t=0)
                #   c_zx=0, k=1 -> z | x           -> (p_e=1, p_l=1, p_t=1)
                if k_bit == 1:
                    p_e, p_l, p_t = 1, 1, 1
                elif c_zx == 1:
                    p_e, p_l, p_t = 0, 0, 0
                else:
                    p_e, p_l, p_t = 0, 1, 0

                and_ops, _ = _emit_and_3cx(z, x, y, p_e, p_l, p_t)
                # Exact 3-2Q fusion of AND_3CX^dag(z, x -> y) ; CX(z, y) ; [X(y, 1) if k==1]
                tail_ops: List[LMOp] = _emit_and_3cx_dag_fused_cx(z, x, y, p_e, p_l, p_t, k_bit=k_bit)
                if rx_tot != 0:
                    tail_ops.append(LMOp("Z", x, "", AffinePhase(rx_tot), None))
                if ry_tot != 0:
                    tail_ops.append(LMOp("Z", y, "", AffinePhase(ry_tot), None))

                del_set = set(blk1) | set(blk2) | {prep_idx, cxy_idx}
                if x_init_idx is not None:
                    del_set.add(x_init_idx)
                if idx_czx1 is not None:
                    del_set.add(idx_czx1)
                if idx_czx2 is not None:
                    del_set.add(idx_czx2)

                m_z_set = set(m_z_ops)
                anchor1 = blk1[0]
                anchor2 = blk2[-1]

                new_ops = []
                for idx, op in enumerate(ops):
                    if idx == anchor1:
                        new_ops.extend(and_ops)
                    if idx == anchor2:
                        new_ops.extend(tail_ops)
                    if idx in del_set:
                        continue
                    if idx in m_z_set:
                        w0 = y if op.wire == z else op.wire
                        w1 = y if (op.kind in ("CX", "CZ") and op.other == z) else op.other
                        new_ops.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                    else:
                        new_ops.append(op)

                cur = _rebuild_circuit(cur, new_ops)
                _record_trace(
                    trace,
                    "f1_clean_copy_ccx_pair_unzip",
                    {"x": x, "y": y, "z": z, "c_zx": c_zx, "k": k_bit, "m_z_ops": len(m_z_ops)},
                )
                any_changed = True
                step_fired = True
                break

        if not step_fired:
            break

    return cur, any_changed


def _extract_clean_target_and_block(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    targ: str,
) -> Optional[Tuple[str, str, List[int], int, int, int, Fraction, Fraction, Fraction]]:
    """Detect a clean-target 3-wire AND/Toffoli block on freshly prepared wire ``targ``.

    Supports ``PZ(t, 0)``, ``PZ(t, 1)``, ``PZ(t, 0); X(t, 1)``, post-G1 pre-folded
    ``PX(t, phi)``, Gidney temp-AND, and negated-control/negated-target wrappers across
    all 8 Boolean polarities ``(pa, pb, pt) in {0, 1}^3``.

    Returns ``(wa, wb, block_indices_excl_prep, pa, pb, pt, gp, c_a, c_b)`` or None.
    """
    t_list = wire_ops[targ]
    if len(t_list) < 5:
        return None
    prep_idx = t_list[0]
    prep = ops[prep_idx]
    if prep.kind not in ("PZ", "PX") or prep.cond is not None or not prep.phase.is_const():
        return None

    pos = 1
    if prep.kind == "PZ":
        # Allow optional leading X(t, 1) or Z(t, *) before H(t)
        while pos < min(len(t_list), 4):
            g = ops[t_list[pos]]
            if g.cond is not None or not g.phase.is_const():
                return None
            if g.kind == "H":
                break
            if g.kind == "X" and g.phase.offset == 1:
                pos += 1
            elif g.kind == "Z":
                pos += 1
            else:
                return None
        if pos >= len(t_list) or ops[t_list[pos]].kind != "H":
            return None
        scan_start = pos + 1
    else:
        scan_start = 1

    ctrls: List[str] = []
    h2_pos = -1
    for p in range(scan_start, min(len(t_list), scan_start + 16)):
        g = ops[t_list[p]]
        if g.cond is not None or not g.phase.is_const():
            return None
        if g.kind == "H":
            h2_pos = p
            break
        if g.kind == "CX" and g.other == targ:
            if g.wire not in ctrls:
                ctrls.append(g.wire)
        elif g.kind == "Z":
            continue
        else:
            return None

    if h2_pos < 0 or len(ctrls) != 2:
        return None

    wa, wb = ctrls[0], ctrls[1]
    if wa == wb or targ in (wa, wb):
        return None
    trio = {wa, wb, targ}

    # Candidate closing positions on `targ`: H, H+Z, H+X(1), H+Z+X(1)
    cand_ends = [h2_pos]
    for extra_p in (h2_pos + 1, h2_pos + 2):
        if extra_p < len(t_list):
            ge = ops[t_list[extra_p]]
            if ge.cond is None and ge.phase.is_const() and (
                ge.kind == "Z" or (ge.kind == "X" and ge.phase.offset == 1)
            ):
                cand_ends.append(extra_p)
            else:
                break

    lead_t_idxs = t_list[1:pos] if prep.kind == "PZ" else []
    lo_t_idx = t_list[pos] if prep.kind == "PZ" else t_list[1]
    wl_a, wl_b = wire_ops[wa], wire_ops[wb]

    def _try_with_optional_x_wrappers(base_blk: List[int]) -> Optional[Tuple[List[int], Tuple[int, int, int, Fraction, Fraction, Fraction]]]:
        # First test the block as-is
        res0 = _analyze_3q_clean_and(prep, [ops[i] for i in base_blk], wa, wb, targ)
        if res0 is not None:
            return base_blk, res0

        # Check symmetric X(1) wrappers around base_blk on wa and/or wb (negated-control polarities!)
        base_set = set(base_blk)

        def _find_x_pair(w: str, wl: List[int]) -> Optional[Tuple[int, int]]:
            w_idxs = [i for i in base_blk if w in _op_wires(ops[i])]
            if not w_idxs:
                return None
            p_before = bisect_left(wl, w_idxs[0]) - 1
            p_after = bisect_right(wl, w_idxs[-1])
            if p_before < 0 or p_after >= len(wl):
                return None
            ib, ia = wl[p_before], wl[p_after]
            if ib in base_set or ia in base_set:
                return None
            gb, ga = ops[ib], ops[ia]
            if (
                gb.kind == "X" and gb.cond is None and gb.phase.is_const() and gb.phase.offset == 1
                and ga.kind == "X" and ga.cond is None and ga.phase.is_const() and ga.phase.offset == 1
            ):
                return ib, ia
            return None

        xa = _find_x_pair(wa, wl_a)
        xb = _find_x_pair(wb, wl_b)
        combos: List[List[int]] = []
        if xa is not None:
            combos.append([xa[0], xa[1]])
        if xb is not None:
            combos.append([xb[0], xb[1]])
        if xa is not None and xb is not None:
            combos.append([xa[0], xa[1], xb[0], xb[1]])

        for add_idxs in combos:
            trial = sorted(base_blk + add_idxs)
            res_w = _analyze_3q_clean_and(prep, [ops[i] for i in trial], wa, wb, targ)
            if res_w is not None:
                return trial, res_w
        return None

    for end_pos in cand_ends:
        hi_t_idx = t_list[end_pos]
        merged: Set[int] = set(lead_t_idxs)
        bad = False
        for w in (wa, wb, targ):
            wl = wire_ops[w]
            i0 = bisect_left(wl, lo_t_idx)
            i1 = bisect_right(wl, hi_t_idx)
            for k in range(i0, i1):
                g = ops[wl[k]]
                if any(ww not in trio for ww in _op_wires(g)):
                    bad = True
                    break
                merged.add(wl[k])
            if bad:
                break
        if bad:
            continue

        blk = sorted(merged)
        if len(blk) > 24:
            continue

        hit = _try_with_optional_x_wrappers(blk)
        if hit is not None:
            fblk, (pa, pb, pt, gp, ca, cb) = hit
            return wa, wb, fblk, pa, pb, pt, gp, ca, cb

        # Try extending right on {wa, wb} for standard Toffoli trailing {CX, Z} block
        pa_i = bisect_right(wl_a, hi_t_idx)
        pb_i = bisect_right(wl_b, hi_t_idx)
        extra: List[int] = []
        seen_e: Set[int] = set()
        for _ in range(8):
            ca_i = wl_a[pa_i] if pa_i < len(wl_a) else None
            cb_i = wl_b[pb_i] if pb_i < len(wl_b) else None
            if ca_i is None and cb_i is None:
                break
            if ca_i is not None and (cb_i is None or ca_i <= cb_i):
                nxt_i = ca_i
                pa_i += 1
                if cb_i == ca_i:
                    pb_i += 1
            else:
                nxt_i = cb_i  # type: ignore[assignment]
                pb_i += 1
            if nxt_i in seen_e:
                continue
            g = ops[nxt_i]
            if g.cond is not None or not g.phase.is_const():
                break
            if (g.kind == "Z" and g.wire in (wa, wb)) or (g.kind == "CX" and {g.wire, g.other} == {wa, wb}):
                seen_e.add(nxt_i)
                extra.append(nxt_i)
                trial = sorted(blk + extra)
                hit2 = _try_with_optional_x_wrappers(trial)
                if hit2 is not None:
                    fblk, (pa, pb, pt, gp, ca, cb) = hit2
                    return wa, wb, fblk, pa, pb, pt, gp, ca, cb
            else:
                break

    return None


def _commuting_z_t_delta(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    w: str,
    lo_idx: int,
    hi_idx: int,
    delta_phase: Fraction,
    skip_set: Set[int],
) -> int:
    """Compute exact net T-count change of emitting Z(w, delta_phase) at [lo_idx, hi_idx]."""
    p = delta_phase % 2
    if p == 0 or AffinePhase(p).is_clifford():
        return 0
    wl = wire_ops[w]
    # Check backward from lo_idx across Z-diagonal ops on w
    pos_b = bisect_left(wl, lo_idx) - 1
    hops = 0
    while pos_b >= 0 and hops < 32:
        idx = wl[pos_b]
        pos_b -= 1
        if idx in skip_set:
            continue
        g = ops[idx]
        if g.cond is not None or not g.phase.is_const():
            break
        hops += 1
        if g.kind == "Z":
            old_nc = 0 if g.phase.is_clifford() else 1
            new_nc = 0 if AffinePhase(g.phase.offset + p).is_clifford() else 1
            return new_nc - old_nc
        if g.kind == "CZ" or (g.kind == "CX" and g.wire == w):
            continue
        break
    # Check forward from hi_idx across Z-diagonal ops on w
    pos_f = bisect_right(wl, hi_idx)
    hops = 0
    while pos_f < len(wl) and hops < 32:
        idx = wl[pos_f]
        pos_f += 1
        if idx in skip_set:
            continue
        g = ops[idx]
        if g.cond is not None or not g.phase.is_const():
            break
        hops += 1
        if g.kind == "Z":
            old_nc = 0 if g.phase.is_clifford() else 1
            new_nc = 0 if AffinePhase(g.phase.offset + p).is_clifford() else 1
            return new_nc - old_nc
        if g.kind == "CZ" or (g.kind == "CX" and g.wire == w):
            continue
        break
    return 1


def _subpass_2a_clean_target_and_3cx(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-pass 2A: Replace clean-target Toffoli/AND blocks with exact 3-CX 4-T critical-path AND."""
    ops = circ.ops
    if len(ops) < 6:
        return circ, False

    ext_in: Set[str] = set(circ.inputs)
    wire_ops = _build_wire_ops_index(ops)

    # Collect non-overlapping clean-target AND plans ordered by anchor index
    # plan[anchor] = (targ, wa, wb, pa, pb, pt, gp, ca, cb)
    plans: Dict[int, Tuple[str, str, str, int, int, int, Fraction, Fraction, Fraction]] = {}
    delete_indices: Set[int] = set()
    locked: Set[int] = set()

    # Order targets by their block start index for deterministic topological processing
    cand_targs = [w for w in wire_ops if w not in ext_in and len(wire_ops[w]) >= 5]
    cand_targs.sort(key=lambda w: wire_ops[w][1])

    for targ in cand_targs:
        prep_idx = wire_ops[targ][0]
        if prep_idx in locked:
            continue
        info = _extract_clean_target_and_block(ops, wire_ops, targ)
        if info is None:
            continue
        wa, wb, blk, pa, pb, pt, gp, ca, cb = info
        full_idxs = [prep_idx] + blk
        if any(idx in locked for idx in full_idxs):
            continue
        # Ensure every op on `targ` from `prep_idx` through `blk[-1]` is consumed by `full_idxs`,
        # and every external op on `{wa, wb}` inside `[cw_first_in_blk, blk[-1]]` is Z-diagonal on cw
        # (so anchoring the Z-controlled AND_3CX at `blk[-1]` commutes exactly with it).
        full_set_chk = set(full_idxs)
        t_wl = wire_ops[targ]
        if any(t_i not in full_set_chk for t_i in t_wl[:bisect_right(t_wl, blk[-1])]):
            continue
        ctrl_comm_ok = True
        for cw_chk in (wa, wb):
            cw_in_blk = [i for i in blk if cw_chk in _op_wires(ops[i])]
            if not cw_in_blk:
                continue
            cw_wl = wire_ops[cw_chk]
            for idx in cw_wl[bisect_left(cw_wl, cw_in_blk[0]) : bisect_right(cw_wl, blk[-1])]:
                if idx not in full_set_chk:
                    g_ext = ops[idx]
                    if targ in _op_wires(g_ext) or not _is_z_diag_on_wire(g_ext, cw_chk):
                        ctrl_comm_ok = False
                        break
            if not ctrl_comm_ok:
                break
        if not ctrl_comm_ok:
            continue

        # Compute old vs new (t_count, two_qubit) cost (accounting for immediate commuting-Z cancellation)
        old_t = 0
        old_2q = 0
        for idx in full_idxs:
            g = ops[idx]
            if g.kind in _UNITARY_2Q_KINDS:
                old_2q += 1
            elif g.kind in ("Z", "X", "PZ", "PX") and not g.phase.is_clifford():
                old_t += 1

        skip_s = set(full_idxs)
        dt_a = _commuting_z_t_delta(ops, wire_ops, wa, blk[0], blk[-1], ca, skip_s)
        dt_b = _commuting_z_t_delta(ops, wire_ops, wb, blk[0], blk[-1], cb, skip_s)
        new_t = 4 + dt_a + dt_b
        new_2q = 3

        if not (new_t <= old_t and new_2q <= old_2q and (old_t, old_2q) > (new_t, new_2q)):
            continue

        anchor = blk[-1]
        if anchor in plans:
            continue

        # Lock all ops on {wa, wb, targ} within each wire's span in blk to guarantee disjoint rewrites
        for w_lk in (wa, wb, targ):
            w_in_blk = [i for i in blk if w_lk in _op_wires(ops[i])]
            if not w_in_blk:
                continue
            wl = wire_ops[w_lk]
            p0 = bisect_left(wl, w_in_blk[0])
            p1 = bisect_right(wl, w_in_blk[-1])
            for k in range(p0, p1):
                locked.add(wl[k])
        locked.add(prep_idx)
        delete_indices.update(full_idxs)
        plans[anchor] = (targ, wa, wb, pa, pb, pt, gp, ca, cb)

    if not plans:
        return circ, False

    # Single forward emission pass tracking live causal w_2q to orient early/late dynamically!
    w_2q: Dict[str, int] = {w: 0 for w in circ.inputs}
    bit_2q: Dict[str, int] = {}
    new_ops: List[LMOp] = []
    scalar = circ.scalar

    for idx, op in enumerate(ops):
        plan = plans.get(idx)
        if plan is not None:
            targ, wa, wb, pa, pb, pt, gp, ca, cb = plan
            da = w_2q.get(wa, 0)
            db = w_2q.get(wb, 0)
            if da <= db:
                early, late = wa, wb
                p_e, p_l = pa, pb
            else:
                early, late = wb, wa
                p_e, p_l = pb, pa

            rep, gp_tpl = _emit_and_3cx(early, late, targ, p_e, p_l, pt)
            if ca != 0:
                rep.append(LMOp("Z", wa, "", AffinePhase(ca), None))
            if cb != 0:
                rep.append(LMOp("Z", wb, "", AffinePhase(cb), None))
            total_gp = (gp + gp_tpl) % 2
            if total_gp != 0:
                scalar = scalar.add_phase(total_gp)

            for rop in rep:
                new_ops.append(rop)
                _advance_w2q(rop, w_2q, bit_2q)

            _record_trace(
                trace,
                "f1_clean_target_and_3cx",
                {"targ": targ, "early": early, "late": late, "pol": [p_e, p_l, pt]},
            )

        if idx not in delete_indices:
            new_ops.append(op)
            _advance_w2q(op, w_2q, bit_2q)

    return _rebuild_circuit(circ, new_ops, scalar=scalar), True


def pass_clean_ancilla_and_and_unzip(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Run Sub-pass 2B (Inductive Clean-Copy Toffoli Pair Unzip) and Sub-pass 2A (3-CX 4-T Clean-Target AND).

    Designed to work cleanly both pre-G0/G1 and post-G1 with exact scalar preservation.
    """
    cur = circ
    any_changed = False

    # 1. Sub-pass 2B: Inductive Z-diagonal clean-copy Toffoli pair unzip (to fixed point)
    cur, ch_b = _subpass_2b_clean_copy_toffoli_unzip(cur, trace)
    if ch_b:
        any_changed = True

    # 2. Sub-pass 2A: 3-CX 4-T critical-path-oriented clean-target AND (up to 2 sweeps so
    #    post-G1 residue Z gates exposed by sweep 1 cancel merged S gates on sweep 2!)
    for _ in range(2):
        cur, ch_a = _subpass_2a_clean_target_and_3cx(cur, trace)
        if not ch_a:
            break
        any_changed = True
        cur, _ = _local_z_and_cx_cleanup(cur, trace)

    # 3. Clean up any remaining commuting Z residues or adjacent CX pairs if 2B fired
    if any_changed:
        cur, _ = _local_z_and_cx_cleanup(cur, trace)

    return cur, any_changed


# ===========================================================================
# PASS 2: Arbitrary-Root Z-Copy Tree Rebalancing & Commuting-CZ Scheduler
# ===========================================================================

def _kempe_edge_color_cz(cz_ops: Sequence[LMOp]) -> List[List[LMOp]]:
    """Edge-color a simple graph of commuting CZ gates using Kempe-chain alternating paths.

    Achieves exact chromatic index ``Delta`` on every bipartite graph (Konig's theorem,
    e.g., 2D grids -> depth 4, chains -> depth 2) and ``<= Delta + 1`` on general graphs.
    """
    # Deduplicate edges mod 2 (CZ(u, v) * CZ(u, v) = I)
    edge_par: Dict[Tuple[str, str], Optional[LMOp]] = {}
    edge_order: List[Tuple[str, str]] = []
    for op in cz_ops:
        u, v = op.wire, op.other
        key = (u, v) if u < v else (v, u)
        if key in edge_par:
            if edge_par[key] is None:
                edge_par[key] = op
            else:
                edge_par[key] = None
        else:
            edge_par[key] = op
            edge_order.append(key)

    edges: List[Tuple[str, str, LMOp]] = []
    deg: Dict[str, int] = {}
    for key in edge_order:
        op = edge_par[key]
        if op is None:
            continue
        u, v = key
        edges.append((u, v, op))
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1

    if not edges:
        return []

    delta = max(deg.values())
    # color_adj[u][c] = neighbor v connected by color c
    color_adj: Dict[str, Dict[int, str]] = {u: {} for u in deg}
    edge_color: Dict[Tuple[str, str], int] = {}
    max_color_used = -1

    def _free_color(u: str, limit: int) -> int:
        used = color_adj[u]
        for c in range(limit):
            if c not in used:
                return c
        return limit

    for u, v, _ in edges:
        # 1. Try common free color in [0, delta)
        used_u = color_adj[u]
        used_v = color_adj[v]
        common = -1
        for c in range(delta):
            if c not in used_u and c not in used_v:
                common = c
                break
        if common >= 0:
            used_u[common] = v
            used_v[common] = u
            edge_color[(u, v)] = common
            if common > max_color_used:
                max_color_used = common
            continue

        # 2. Kempe-chain alternating-path augmentation within [0, delta)
        c1 = _free_color(u, delta)
        c2 = _free_color(v, delta)
        placed = False
        if c1 < delta and c2 < delta and c1 != c2:
            # Trace alternating (c1, c2) path starting from v along c1
            path_nodes: List[str] = [v]
            path_colors: List[int] = []
            cur = v
            want = c1
            while want in color_adj[cur]:
                nxt = color_adj[cur][want]
                path_nodes.append(nxt)
                path_colors.append(want)
                cur = nxt
                want = c2 if want == c1 else c1
            if path_nodes[-1] != u:
                # Flip colors along path (guaranteed to succeed on all bipartite graphs!)
                for idx_e in range(len(path_colors)):
                    a, b = path_nodes[idx_e], path_nodes[idx_e + 1]
                    old_c = path_colors[idx_e]
                    del color_adj[a][old_c]
                    del color_adj[b][old_c]
                for idx_e in range(len(path_colors)):
                    a, b = path_nodes[idx_e], path_nodes[idx_e + 1]
                    new_c = c2 if path_colors[idx_e] == c1 else c1
                    color_adj[a][new_c] = b
                    color_adj[b][new_c] = a
                    ek = (a, b) if a < b else (b, a)
                    edge_color[ek] = new_c
                color_adj[u][c1] = v
                color_adj[v][c1] = u
                edge_color[(u, v)] = c1
                if c1 > max_color_used:
                    max_color_used = c1
                placed = True

        if not placed:
            # 3. Non-bipartite odd cycle fallback: pick lowest common free color (<= delta or higher)
            c_fb = 0
            while c_fb in used_u or c_fb in used_v:
                c_fb += 1
            used_u[c_fb] = v
            used_v[c_fb] = u
            edge_color[(u, v)] = c_fb
            if c_fb > max_color_used:
                max_color_used = c_fb

    layers: List[List[LMOp]] = [[] for _ in range(max_color_used + 1)]
    for u, v, op in edges:
        layers[edge_color[(u, v)]].append(op)
    return [lay for lay in layers if lay]


def _schedule_commuting_cz_runs(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Zero-ancilla Kempe/edge-coloring scheduler for contiguous commuting {CZ, Z} blocks.

    Reduces ``depth_2q`` on commuting ``{CZ, Z}`` layers with 0 extra gates and 0 ancillas,
    also cancelling mod-2 duplicate ``CZ(u, v)`` pairs within the same block.
    """
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < 2:
        return circ, False

    new_ops: List[LMOp] = []
    changed = False
    i = 0
    while i < n_ops:
        op = ops[i]
        if op.cond is not None or op.kind not in ("CZ", "Z"):
            new_ops.append(op)
            i += 1
            continue

        start = i
        z_ops: List[LMOp] = []
        cz_ops: List[LMOp] = []
        while i < n_ops and ops[i].cond is None and ops[i].kind in ("CZ", "Z"):
            if ops[i].kind == "Z":
                z_ops.append(ops[i])
            else:
                cz_ops.append(ops[i])
            i += 1

        if len(cz_ops) < 2:
            new_ops.extend(ops[start:i])
            continue

        orig_d2q = _local_2q_depth(cz_ops)
        layers = _kempe_edge_color_cz(cz_ops)
        new_cz_count = sum(len(lay) for lay in layers)
        new_d2q = len(layers)

        if new_cz_count < len(cz_ops) or new_d2q < orig_d2q:
            new_ops.extend(z_ops)
            for lay in layers:
                new_ops.extend(lay)
            changed = True
            _record_trace(
                trace,
                "f1_commuting_cz_edge_color",
                {
                    "orig_cz": len(cz_ops),
                    "new_cz": new_cz_count,
                    "orig_depth_2q": orig_d2q,
                    "new_depth_2q": new_d2q,
                },
            )
        else:
            new_ops.extend(ops[start:i])

    if not changed:
        return circ, False

    cand = _rebuild_circuit(circ, new_ops)
    st_old = compute_stats(circ)
    st_new = compute_stats(cand)
    if (int(st_new["two_qubit"]), int(st_new["depth_2q"])) < (
        int(st_old["two_qubit"]),
        int(st_old["depth_2q"]),
    ):
        return cand, True
    return circ, False


def _rebalance_pz_cnot_trees(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Arbitrary-root Z-copy spanning-tree rebalancing to exact depth ceil(log2(m + 1))."""
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < 4:
        return circ, False

    # Wire state tracking:
    #   fresh_z_p[w]    : int in {0, 1} if w is freshly prepared PZ(w, 0/1) [+ optional X(w, 1)]
    #   fresh_z_ops[w]  : list of op indices preparing w
    #   tree_of[w]      : root wire name r if w belongs to an active (or frozen) Z-copy tree
    fresh_z_p: Dict[str, int] = {}
    fresh_z_ops: Dict[str, List[int]] = {}

    tree_of: Dict[str, str] = {}
    parity: Dict[str, int] = {}         # parity of w relative to root r
    tree_leaves: Dict[str, List[str]] = {}
    tree_cx_idxs: Dict[str, List[int]] = {}
    tree_prep_idxs: Dict[str, List[int]] = {}
    tree_frozen: Set[str] = set()

    def _freeze_wire(w: str) -> None:
        r = tree_of.get(w)
        if r is not None:
            tree_frozen.add(r)
        fresh_z_p.pop(w, None)
        fresh_z_ops.pop(w, None)

    for i, op in enumerate(ops):
        k = op.kind
        if k == "PZ" and op.cond is None and op.phase.is_const() and op.phase.offset in (0, 1):
            fresh_z_p[op.wire] = int(op.phase.offset)
            fresh_z_ops[op.wire] = [i]
            continue

        if (
            k == "X"
            and op.cond is None
            and op.phase.is_const()
            and op.phase.offset == 1
            and op.wire in fresh_z_p
        ):
            fresh_z_p[op.wire] ^= 1
            fresh_z_ops[op.wire].append(i)
            continue

        if k == "CX" and op.cond is None:
            c, t = op.wire, op.other
            if t in fresh_z_p and c not in fresh_z_p:
                r = tree_of.get(c)
                if r is None:
                    # Start a new arbitrary-root Z-copy tree rooted at c
                    r = c
                    tree_of[c] = r
                    parity[c] = 0
                    tree_leaves[r] = []
                    tree_cx_idxs[r] = []
                    tree_prep_idxs[r] = []
                if r not in tree_frozen:
                    p_t = fresh_z_p.pop(t)
                    p_ops = fresh_z_ops.pop(t)
                    tree_of[t] = r
                    parity[t] = parity[c] ^ p_t
                    tree_leaves[r].append(t)
                    tree_prep_idxs[r].extend(p_ops)
                    tree_cx_idxs[r].append(i)
                    continue
            # Non-tree CX: freeze any trees touching c or t
            _freeze_wire(c)
            _freeze_wire(t)
            continue

        # Any other op freezes any trees touching its wires
        for w in _op_wires(op):
            _freeze_wire(w)

    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    changed = False

    for r, leaves in tree_leaves.items():
        m = len(leaves)
        if m < 3:
            continue
        cx_idxs = tree_cx_idxs[r]
        orig_d2q = _local_2q_depth([ops[idx] for idx in cx_idxs])
        target_d2q = (m).bit_length()  # exact ceil(log2(m + 1)) for integer m >= 1!
        if orig_d2q <= target_d2q:
            continue

        # Rebuild as exact balanced binary doubling tree using min-heap on (d_2q, tie, wire).
        # Encode exact target parity directly into each leaf's PZ(leaf, pi_leaf ^ pi_parent)
        # so ZERO trailing X gates are needed and global phase is identically 0!
        heap: List[Tuple[int, int, str]] = [(0, 0, r)]
        tie = 1
        edges: List[Tuple[str, str]] = []
        leaf_init_p: Dict[str, int] = {}

        for leaf in leaves:
            d_u, _, u = heapq.heappop(heap)
            leaf_init_p[leaf] = parity[leaf] ^ parity[u]
            edges.append((u, leaf))
            nd = d_u + 1
            heapq.heappush(heap, (nd, tie, u))
            tie += 1
            heapq.heappush(heap, (nd, tie, leaf))
            tie += 1

        rep: List[LMOp] = []
        for leaf in leaves:
            ph = _PI_PHASE if leaf_init_p[leaf] else _ZERO_PHASE
            rep.append(LMOp("PZ", leaf, "", ph, None))
        for u, leaf in edges:
            rep.append(LMOp("CX", u, leaf))

        anchor = cx_idxs[-1]
        delete_indices.update(tree_prep_idxs[r])
        delete_indices.update(cx_idxs)
        insert_at[anchor] = rep
        changed = True
        _record_trace(
            trace,
            "f1_pz_cnot_tree_rebalance",
            {"root": r, "leaves": m, "orig_depth_2q": orig_d2q, "new_depth_2q": target_d2q},
        )

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in insert_at:
            new_ops.extend(insert_at[idx])
        if idx not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops), True


def pass_pz_cnot_tree_rebalance(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    schedule_cz: bool = True,
) -> Tuple[LinearMapCircuit, bool]:
    """Rebalance arbitrary-root Z-copy CNOT trees to O(log m) depth + schedule commuting CZ layers."""
    cur = circ
    any_changed = False

    cur, ch1 = _rebalance_pz_cnot_trees(cur, trace)
    if ch1:
        any_changed = True

    if schedule_cz:
        cur, ch2 = _schedule_commuting_cz_runs(cur, trace)
        if ch2:
            any_changed = True

    return cur, any_changed


# ===========================================================================
# PASS 3: Dual X+Z Stabilizer Isometry Peeling (CSS + Bipartite Graph States)
# ===========================================================================

def _pauli_mul_signed(
    x1: int, z1: int, s1: int,
    x2: int, z2: int, s2: int,
) -> Tuple[int, int, int]:
    """Exact multiplication of commuting Hermitian Paulis (-1)^s * i^(x.z) X^x Z^z."""
    # Single-qubit exponents of i in P1 * P2:
    # +1: Z*X, X*Y, Y*Z
    # -1: X*Z, Y*X, Z*Y
    pos = (
        (z1 & x2 & ~x1 & ~z2)
        | (x1 & ~z1 & x2 & z2)
        | (x1 & z1 & ~x2 & z2)
    )
    neg = (
        (x1 & z2 & ~z1 & ~x2)
        | (x1 & z1 & x2 & ~z2)
        | (~x1 & z1 & x2 & z2)
    )
    ph4 = (2 * (s1 ^ s2) + _popcnt(pos) - _popcnt(neg)) & 3
    if ph4 & 1:
        raise ValueError("Non-commuting Paulis multiplied in stabilizer verifier")
    return x1 ^ x2, z1 ^ z2, (ph4 >> 1) & 1


def _simulate_clifford_tableau(
    circ: LinearMapCircuit,
) -> Optional[Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]], List[Tuple[int, int, int]]]]:
    """Simulate exact signed stabilizer & logical tableau for a {PZ(0), PX(0), H, CX, CZ} isometry.

    Returns ``(stabilizers, logical_x, logical_z)`` ordered over output slots ``0..n-1``,
    where each entry is ``(x_mask, z_mask, sign_bit)``, or None if unsupported ops appear.
    """
    n = len(circ.outputs)
    w2i = {w: i for i, w in enumerate(circ.outputs)}
    in_set = set(circ.inputs)

    # Verify every input wire appears in outputs (pure isometry without closing ops)
    for w in circ.inputs:
        if w not in w2i:
            return None

    stabs: List[Tuple[int, int, int]] = []
    lx: List[Tuple[int, int, int]] = [(1 << w2i[w], 0, 0) for w in circ.inputs]
    lz: List[Tuple[int, int, int]] = [(0, 1 << w2i[w], 0) for w in circ.inputs]

    # Pre-verify ops and build initial stabilizer rows before applying gates
    # Note: in an SSA circuit where every prep happens before gates on that wire,
    # prep adds its stabilizer dynamically when encountered.
    def _apply_h(tbl: List[Tuple[int, int, int]], q: int) -> None:
        bit = 1 << q
        for idx, (xm, zm, sg) in enumerate(tbl):
            xb = (xm >> q) & 1
            zb = (zm >> q) & 1
            if xb and zb:
                sg ^= 1
            if xb != zb:
                xm ^= bit
                zm ^= bit
            tbl[idx] = (xm, zm, sg)

    def _apply_cx(tbl: List[Tuple[int, int, int]], c: int, t: int) -> None:
        bc = 1 << c
        bt = 1 << t
        for idx, (xm, zm, sg) in enumerate(tbl):
            xc = (xm >> c) & 1
            zc = (zm >> c) & 1
            xt = (xm >> t) & 1
            zt = (zm >> t) & 1
            if xc and zt and (1 ^ zc ^ xt):
                sg ^= 1
            if xc:
                xm ^= bt
            if zt:
                zm ^= bc
            tbl[idx] = (xm, zm, sg)

    def _apply_cz(tbl: List[Tuple[int, int, int]], a: int, b: int) -> None:
        ba = 1 << a
        bb = 1 << b
        for idx, (xm, zm, sg) in enumerate(tbl):
            xa = (xm >> a) & 1
            za = (zm >> a) & 1
            xb = (xm >> b) & 1
            zb = (zm >> b) & 1
            if xa and xb and (za ^ zb):
                sg ^= 1
            if xa:
                zm ^= bb
            if xb:
                zm ^= ba
            tbl[idx] = (xm, zm, sg)

    for op in circ.ops:
        if op.cond is not None or not op.phase.is_const():
            return None
        k = op.kind
        if k == "PZ":
            if not op.phase.is_zero() or op.wire not in w2i or op.wire in in_set:
                return None
            stabs.append((0, 1 << w2i[op.wire], 0))
        elif k == "PX":
            if not op.phase.is_zero() or op.wire not in w2i or op.wire in in_set:
                return None
            stabs.append((1 << w2i[op.wire], 0, 0))
        elif k == "H":
            if op.wire not in w2i:
                return None
            q = w2i[op.wire]
            _apply_h(stabs, q)
            _apply_h(lx, q)
            _apply_h(lz, q)
        elif k == "CX":
            if op.wire not in w2i or op.other not in w2i:
                return None
            c, t = w2i[op.wire], w2i[op.other]
            _apply_cx(stabs, c, t)
            _apply_cx(lx, c, t)
            _apply_cx(lz, c, t)
        elif k == "CZ":
            if op.wire not in w2i or op.other not in w2i:
                return None
            a, b = w2i[op.wire], w2i[op.other]
            _apply_cz(stabs, a, b)
            _apply_cz(lx, a, b)
            _apply_cz(lz, a, b)
        else:
            return None

    return stabs, lx, lz


def _verify_symplectic_isometry_exact(
    orig: LinearMapCircuit,
    cand: LinearMapCircuit,
) -> bool:
    """Mandatory exact O(n^3) F_2 symplectic + sign verification of Clifford isometry equivalence."""
    if len(orig.inputs) != len(cand.inputs) or len(orig.outputs) != len(cand.outputs):
        return False
    n = len(orig.outputs)
    k = len(orig.inputs)

    t1 = _simulate_clifford_tableau(orig)
    t2 = _simulate_clifford_tableau(cand)
    if t1 is None or t2 is None:
        return False
    s1, lx1, lz1 = t1
    s2, lx2, lz2 = t2
    if len(s1) != n - k or len(s2) != n - k:
        return False

    # Build signed RREF basis of s1 over 2n-bit key (xm << n) | zm
    pivots: Dict[int, Tuple[int, int, int]] = {}
    for xm, zm, sg in s1:
        cur_x, cur_z, cur_s = xm, zm, sg
        while cur_x or cur_z:
            key = (cur_x << n) | cur_z
            piv = key.bit_length() - 1
            entry = pivots.get(piv)
            if entry is None:
                # Eliminate piv from existing basis rows
                for bp, (bx, bz, bs) in list(pivots.items()):
                    bkey = (bx << n) | bz
                    if (bkey >> piv) & 1:
                        pivots[bp] = _pauli_mul_signed(bx, bz, bs, cur_x, cur_z, cur_s)
                pivots[piv] = (cur_x, cur_z, cur_s)
                break
            cur_x, cur_z, cur_s = _pauli_mul_signed(cur_x, cur_z, cur_s, entry[0], entry[1], entry[2])
        else:
            if cur_s != 0:
                return False

    if len(pivots) != n - k:
        return False

    def _in_stabilizer_group(xm: int, zm: int, sg: int) -> bool:
        cx, cz, cs = xm, zm, sg
        # Check commutation with every pivot first
        for px, pz, _ in pivots.values():
            if _popcnt((cx & pz) ^ (cz & px)) & 1:
                return False
        while cx or cz:
            key = (cx << n) | cz
            piv = key.bit_length() - 1
            entry = pivots.get(piv)
            if entry is None:
                return False
            cx, cz, cs = _pauli_mul_signed(cx, cz, cs, entry[0], entry[1], entry[2])
        return cs == 0

    # 1. Every generator of s2 lies in <s1> with exact +1 sign
    for xm, zm, sg in s2:
        if not _in_stabilizer_group(xm, zm, sg):
            return False

    # 2. Every logical pair matches modulo <s1> with exact +1 sign
    for j in range(k):
        # LX_1[j] * LX_2[j] must lie in <s1> with sign 0
        x1, z1, g1 = lx1[j]
        x2, z2, g2 = lx2[j]
        if _popcnt((x1 & z2) ^ (z1 & x2)) & 1:
            return False
        dx, dz, ds = _pauli_mul_signed(x1, z1, g1, x2, z2, g2)
        if not _in_stabilizer_group(dx, dz, ds):
            return False

        # LZ_1[j] * LZ_2[j] must lie in <s1> with sign 0
        x1, z1, g1 = lz1[j]
        x2, z2, g2 = lz2[j]
        if _popcnt((x1 & z2) ^ (z1 & x2)) & 1:
            return False
        dx, dz, ds = _pauli_mul_signed(x1, z1, g1, x2, z2, g2)
        if not _in_stabilizer_group(dx, dz, ds):
            return False

    return True


def _peel_css_dual(
    n: int,
    sx_init: Sequence[int],
    sz_init: Sequence[int],
    lx_init: Sequence[int],
    lz_init: Sequence[int],
    *,
    b_set: FrozenSet[int] = frozenset(),
    max_steps: int = 0,
) -> Optional[Tuple[Dict[int, Any], List[Tuple[int, int]]]]:
    """Exact dual X+Z peeling for a pure CSS isometry with inverted index + dirty sparsification.

    Returns ``(prep_kind, forward_cxs)`` where ``prep_kind[q]`` is ``"PX"``, ``"PZ"``,
    or ``("IN", logical_idx)``, and ``forward_cxs`` is the ordered list of ``(ctrl, targ)`` pairs.
    """
    r = len(sx_init)
    s = len(sz_init)
    k = len(lx_init)
    if r + s + k != n:
        return None
    if max_steps <= 0:
        max_steps = max(4 * n * n, 256)

    x_rows = list(sx_init) + list(lx_init)
    z_rows = list(sz_init) + list(lz_init)
    x_wt = [_popcnt(v) for v in x_rows]
    z_wt = [_popcnt(v) for v in z_rows]
    x_alive = [True] * (r + k)
    z_alive = [True] * (s + k)

    col_x = [0] * n
    col_z = [0] * n
    for i, v in enumerate(x_rows):
        b = 1 << i
        for q in _iter_bits(v):
            col_x[q] |= b
    for i, v in enumerate(z_rows):
        b = 1 << i
        for q in _iter_bits(v):
            col_z[q] |= b
    col_x_wt = [_popcnt(m) for m in col_x]
    col_z_wt = [_popcnt(m) for m in col_z]

    stab_x_mask = (1 << r) - 1
    stab_z_mask = (1 << s) - 1
    active_q: Set[int] = set(range(n))
    prep_kind: Dict[int, Any] = {}
    peeled_cxs: List[Tuple[int, int]] = []
    b_depth = [0] * n

    def _set_x(i: int, new_v: int) -> None:
        old_v = x_rows[i]
        if old_v == new_v:
            return
        diff = old_v ^ new_v
        bit_i = 1 << i
        for q in _iter_bits(diff):
            if (new_v >> q) & 1:
                col_x[q] |= bit_i
                col_x_wt[q] += 1
            else:
                col_x[q] &= ~bit_i
                col_x_wt[q] -= 1
        x_rows[i] = new_v
        x_wt[i] = _popcnt(new_v)

    def _set_z(i: int, new_v: int) -> None:
        old_v = z_rows[i]
        if old_v == new_v:
            return
        diff = old_v ^ new_v
        bit_i = 1 << i
        for q in _iter_bits(diff):
            if (new_v >> q) & 1:
                col_z[q] |= bit_i
                col_z_wt[q] += 1
            else:
                col_z[q] &= ~bit_i
                col_z_wt[q] -= 1
        z_rows[i] = new_v
        z_wt[i] = _popcnt(new_v)

    def _sparsify_side(is_x: bool, dirty: List[int]) -> None:
        rows = x_rows if is_x else z_rows
        wts = x_wt if is_x else z_wt
        alive = x_alive if is_x else z_alive
        cols = col_x if is_x else col_z
        n_stab = r if is_x else s
        stab_mask = stab_x_mask if is_x else stab_z_mask
        setter = _set_x if is_x else _set_z

        in_q: Set[int] = set(dirty)
        dq: deque[int] = deque(dirty)
        while dq:
            i = dq.popleft()
            in_q.discard(i)
            if not alive[i]:
                continue
            v = rows[i]
            w = wts[i]
            if w <= 1:
                continue

            # 1. Reduce row i against overlapping active stabilizers
            reduced = True
            while reduced and w > 1:
                reduced = False
                cands = 0
                for q in _iter_bits(v):
                    cands |= cols[q]
                cands &= stab_mask
                if i < n_stab:
                    cands &= ~(1 << i)
                for j in _iter_bits(cands):
                    if not alive[j]:
                        continue
                    cand = v ^ rows[j]
                    wc = _popcnt(cand)
                    if wc < w:
                        setter(i, cand)
                        v = cand
                        w = wc
                        reduced = True
                        break

            # 2. If row i is a stabilizer, propagate reduction to overlapping rows
            if i < n_stab and w >= 1:
                cands = 0
                for q in _iter_bits(v):
                    cands |= cols[q]
                cands &= ~(1 << i)
                for j in _iter_bits(cands):
                    if not alive[j]:
                        continue
                    cand = rows[j] ^ v
                    wc = _popcnt(cand)
                    if wc < wts[j]:
                        setter(j, cand)
                        if j not in in_q:
                            in_q.add(j)
                            dq.append(j)

    def _sparsify_and_retire(dx: List[int], dz: List[int]) -> None:
        while True:
            if dx:
                _sparsify_side(True, dx)
                dx = []
            if dz:
                _sparsify_side(False, dz)
                dz = []

            retired_any = False

            # Retire weight-1 X stabilizers -> PX(q, 0)
            for i in range(r):
                if x_alive[i] and x_wt[i] == 1:
                    q = x_rows[i].bit_length() - 1
                    prep_kind[q] = "PX"
                    active_q.discard(q)
                    x_alive[i] = False
                    _set_x(i, 0)
                    others = col_x[q]
                    bit_q = 1 << q
                    for j in _iter_bits(others):
                        if x_alive[j]:
                            _set_x(j, x_rows[j] ^ bit_q)
                            dx.append(j)
                    retired_any = True

            # Retire weight-1 Z stabilizers -> PZ(q, 0)
            for i in range(s):
                if z_alive[i] and z_wt[i] == 1:
                    q = z_rows[i].bit_length() - 1
                    prep_kind[q] = "PZ"
                    active_q.discard(q)
                    z_alive[i] = False
                    _set_z(i, 0)
                    others = col_z[q]
                    bit_q = 1 << q
                    for j in _iter_bits(others):
                        if z_alive[j]:
                            _set_z(j, z_rows[j] ^ bit_q)
                            dz.append(j)
                    retired_any = True

            # Retire weight-1 canonical logical pairs lx[j] == lz[j] == (1 << q)
            for j in range(k):
                xi = r + j
                zi = s + j
                if x_alive[xi] and x_wt[xi] == 1 and z_wt[zi] == 1 and x_rows[xi] == z_rows[zi]:
                    q = x_rows[xi].bit_length() - 1
                    prep_kind[q] = ("IN", j)
                    active_q.discard(q)
                    x_alive[xi] = False
                    z_alive[zi] = False
                    _set_x(xi, 0)
                    _set_z(zi, 0)
                    retired_any = True

            if not retired_any:
                break

    def _apply_peel_cx(c: int, t: int) -> Tuple[List[int], List[int]]:
        peeled_cxs.append((c, t))
        nd = (b_depth[c] if b_depth[c] >= b_depth[t] else b_depth[t]) + 1
        b_depth[c] = nd
        b_depth[t] = nd
        bc = 1 << c
        bt = 1 << t
        dx: List[int] = []
        for idx in _iter_bits(col_x[c]):
            _set_x(idx, x_rows[idx] ^ bt)
            dx.append(idx)
        dz: List[int] = []
        for idx in _iter_bits(col_z[t]):
            _set_z(idx, z_rows[idx] ^ bc)
            dz.append(idx)
        return dx, dz

    _sparsify_and_retire(list(range(r + k)), list(range(s + k)))

    steps = 0
    while active_q:
        if steps >= max_steps:
            return None

        # Collect weight-2 stabilizer pairs
        w2_pairs: Set[Tuple[int, int]] = set()
        for i in range(r):
            if x_alive[i] and x_wt[i] == 2:
                v = x_rows[i]
                b1 = (v & -v).bit_length() - 1
                b2 = (v ^ (1 << b1)).bit_length() - 1
                w2_pairs.add((b1, b2))
                w2_pairs.add((b2, b1))
        for i in range(s):
            if z_alive[i] and z_wt[i] == 2:
                v = z_rows[i]
                b1 = (v & -v).bit_length() - 1
                b2 = (v ^ (1 << b1)).bit_length() - 1
                w2_pairs.add((b1, b2))
                w2_pairs.add((b2, b1))

        best_key: Optional[Tuple[int, int, int, int, int, int]] = None
        best_pair: Optional[Tuple[int, int]] = None

        for c in active_q:
            cxc = col_x[c]
            czc = col_z[c]
            wzc = col_z_wt[c]
            dc = b_depth[c]
            is_bc = 1 if c in b_set else 0

            # Inverted index: only partners sharing an active X or Z row can improve weight or retire
            partner_mask = 0
            for idx in _iter_bits(cxc):
                partner_mask |= x_rows[idx]
            for idx in _iter_bits(czc):
                partner_mask |= z_rows[idx]
            partner_mask &= ~(1 << c)

            for t in _iter_bits(partner_mask):
                if t not in active_q:
                    continue
                dwx = _popcnt(col_x[t] ^ cxc) - col_x_wt[t]
                dwz = _popcnt(czc ^ col_z[t]) - wzc
                dw = dwx + dwz
                retires = 1 if (c, t) in w2_pairs else 0
                if dw >= 0 and not retires:
                    continue
                d_gate = (dc if dc >= b_depth[t] else b_depth[t]) + 1
                # Strong depth-first & H-folding tie-breaking on equal weight reduction!
                key = (dw, d_gate, is_bc, -retires, c, t)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (c, t)

        if best_pair is not None:
            dx, dz = _apply_peel_cx(best_pair[0], best_pair[1])
            steps += 1
            _sparsify_and_retire(dx, dz)
            continue

        # Guaranteed-termination atomic chain fallback:
        # Peel a minimum-weight active stabilizer (or logical pair if no stabilizers remain)
        # straight to weight 1 so |active_q| strictly decreases!
        best_stab_w = 10**9
        best_stab_is_x = True
        best_stab_idx = -1
        for i in range(r):
            if x_alive[i] and 2 <= x_wt[i] < best_stab_w:
                best_stab_w = x_wt[i]
                best_stab_is_x = True
                best_stab_idx = i
        for i in range(s):
            if z_alive[i] and 2 <= z_wt[i] < best_stab_w:
                best_stab_w = z_wt[i]
                best_stab_is_x = False
                best_stab_idx = i

        if best_stab_idx >= 0:
            row_val = x_rows[best_stab_idx] if best_stab_is_x else z_rows[best_stab_idx]
            bits = sorted(_iter_bits(row_val), key=lambda q: (b_depth[q], 1 if q in b_set else 0, q))
            # Peel as balanced binary reduction tree down to bits[0]
            dx_all: List[int] = []
            dz_all: List[int] = []
            layer = list(bits)
            while len(layer) > 1:
                nxt_layer: List[int] = []
                for p_i in range(0, len(layer) - 1, 2):
                    u, v = layer[p_i], layer[p_i + 1]
                    if best_stab_is_x:
                        dx, dz = _apply_peel_cx(u, v)
                    else:
                        dx, dz = _apply_peel_cx(v, u)
                    steps += 1
                    dx_all.extend(dx)
                    dz_all.extend(dz)
                    nxt_layer.append(u)
                if len(layer) & 1:
                    nxt_layer.append(layer[-1])
                layer = nxt_layer
            _sparsify_and_retire(dx_all, dz_all)
        else:
            # Pure unitary logical CNOT network: peel one logical pair (lx[j], lz[j]) to (1<<p, 1<<p)
            chosen_j = -1
            for j in range(k):
                if x_alive[r + j]:
                    chosen_j = j
                    break
            if chosen_j < 0:
                return None
            vx = x_rows[r + chosen_j]
            vz = z_rows[s + chosen_j]
            common = vx & vz
            if common == 0:
                return None
            piv = (common & -common).bit_length() - 1
            dx_all = []
            dz_all = []
            # 1. Clear all other bits in lx[chosen_j] using CX(piv, q)
            for q in list(_iter_bits(vx & ~(1 << piv))):
                dx, dz = _apply_peel_cx(piv, q)
                steps += 1
                dx_all.extend(dx)
                dz_all.extend(dz)
            # 2. Clear all other bits in lz[chosen_j] using CX(q, piv)
            vz_now = z_rows[s + chosen_j]
            for q in list(_iter_bits(vz_now & ~(1 << piv))):
                dx, dz = _apply_peel_cx(q, piv)
                steps += 1
                dx_all.extend(dx)
                dz_all.extend(dz)
            _sparsify_and_retire(dx_all, dz_all)

    if len(prep_kind) != n:
        return None
    return prep_kind, list(reversed(peeled_cxs))


def _recognize_css_or_bipartite_graph(
    circ: LinearMapCircuit,
    max_qubits: int,
) -> Optional[Tuple[str, int, List[int], List[int], List[int], List[int], Optional[Tuple[List[int], List[int]]]]]:
    """Recognize either a pure CSS isometry ({PX(0), PZ(0), CX}) or a bipartite {PX(0), CZ} graph state.

    Folds leading ``PZ(w, 0); H(w) -> PX(w, 0)`` during recognition so both pre-G1 and post-G1
    circuits are accepted seamlessly.
    """
    n = len(circ.outputs)
    if n < 3 or n > max_qubits:
        return None
    if circ.classical_outputs or circ.scalar.is_zero:
        return None
    k = len(circ.inputs)
    w2i = {w: i for i, w in enumerate(circ.outputs)}
    in_set = set(circ.inputs)
    for w in circ.inputs:
        if w not in w2i:
            return None

    # First pass: fold leading PZ(w, 0); H(w) -> PX(w, 0) virtually and classify op kinds
    prep_state: Dict[str, str] = {}   # "PZ" or "PX" while wire has had no 2Q ops yet
    seen_2q: Set[str] = set()
    cx_list: List[Tuple[int, int]] = []
    cz_list: List[Tuple[int, int]] = []
    has_non_leading_h = False

    for op in circ.ops:
        if op.cond is not None or not op.phase.is_const():
            return None
        kind = op.kind
        if kind in ("PZ", "PX"):
            if not op.phase.is_zero() or op.wire not in w2i or op.wire in in_set:
                return None
            prep_state[op.wire] = kind
        elif kind == "H":
            w = op.wire
            if w in prep_state and w not in seen_2q:
                prep_state[w] = "PX" if prep_state[w] == "PZ" else "PZ"
            else:
                has_non_leading_h = True
                break
        elif kind == "CX":
            if op.wire not in w2i or op.other not in w2i:
                return None
            seen_2q.add(op.wire)
            seen_2q.add(op.other)
            cx_list.append((w2i[op.wire], w2i[op.other]))
        elif kind == "CZ":
            if op.wire not in w2i or op.other not in w2i:
                return None
            seen_2q.add(op.wire)
            seen_2q.add(op.other)
            cz_list.append((w2i[op.wire], w2i[op.other]))
        else:
            return None

    if has_non_leading_h:
        return None
    if len(prep_state) != n - k:
        return None

    # Mode 1: Pure CSS isometry ({PX(0), PZ(0), CX})
    if not cz_list and cx_list:
        sx: List[int] = []
        sz: List[int] = []
        lx: List[int] = [1 << w2i[w] for w in circ.inputs]
        lz: List[int] = [1 << w2i[w] for w in circ.inputs]
        for w, pk in prep_state.items():
            bit = 1 << w2i[w]
            if pk == "PX":
                sx.append(bit)
            else:
                sz.append(bit)
        for c, t in cx_list:
            bc, bt = 1 << c, 1 << t
            sx = [v ^ bt if (v & bc) else v for v in sx]
            lx = [v ^ bt if (v & bc) else v for v in lx]
            sz = [v ^ bc if (v & bt) else v for v in sz]
            lz = [v ^ bc if (v & bt) else v for v in lz]
        return "css", n, sx, sz, lx, lz, None

    # Mode 2: Bipartite {PX(0), CZ} graph state (k == 0)
    if k == 0 and not cx_list and cz_list:
        if any(pk != "PX" for pk in prep_state.values()):
            return None
        adj: List[Set[int]] = [set() for _ in range(n)]
        for u, v in cz_list:
            if v in adj[u]:
                adj[u].remove(v)
                adj[v].remove(u)
            else:
                adj[u].add(v)
                adj[v].add(u)

        # BFS 2-coloring (check bipartiteness in O(V + E))
        color = [-1] * n
        for start in range(n):
            if color[start] != -1:
                continue
            color[start] = 0
            q: deque[int] = deque([start])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if color[v] == -1:
                        color[v] = 1 - color[u]
                        q.append(v)
                    elif color[v] == color[u]:
                        return None  # Odd cycle -> not bipartite

        w_nodes = [i for i in range(n) if color[i] == 0]
        b_nodes = [i for i in range(n) if color[i] == 1]
        # Prefer putting H on the smaller partition (|B| <= |W|)
        if len(b_nodes) > len(w_nodes):
            w_nodes, b_nodes = b_nodes, w_nodes

        # Transform |G> via H(B) into pure CSS state |\tilde{G}>:
        #   X-stabilizers: X_w * prod_{b in N(w)} X_b   for w in W
        #   Z-stabilizers: Z_b * prod_{w in N(b)} Z_w   for b in B
        sx = []
        for w in w_nodes:
            m = 1 << w
            for b in adj[w]:
                m |= 1 << b
            sx.append(m)
        sz = []
        for b in b_nodes:
            m = 1 << b
            for w in adj[b]:
                m |= 1 << w
            sz.append(m)
        return "bipartite_graph", n, sx, sz, [], [], (w_nodes, b_nodes)

    return None


def _build_synthesized_circuit(
    orig: LinearMapCircuit,
    n: int,
    prep_kind: Dict[int, Any],
    forward_cxs: Sequence[Tuple[int, int]],
    b_nodes: Sequence[int] = (),
) -> LinearMapCircuit:
    """Assemble SSA-valid LinearMapCircuit from peeled (prep_kind, forward_cxs) + H(B) folding."""
    # Map output slot indices 0..n-1 to SSA wire names preserving circ.inputs exact names
    slot_names: List[str] = [""] * n
    used_names: Set[str] = set(orig.inputs)
    for q, pk in prep_kind.items():
        if isinstance(pk, tuple) and pk[0] == "IN":
            slot_names[q] = orig.inputs[pk[1]]
    for q in range(n):
        if slot_names[q]:
            continue
        cand_name = orig.outputs[q]
        if cand_name not in used_names:
            slot_names[q] = cand_name
            used_names.add(cand_name)
    fresh_ctr = 0
    for q in range(n):
        if not slot_names[q]:
            while True:
                cand_name = f"_css_{fresh_ctr}"
                fresh_ctr += 1
                if cand_name not in used_names:
                    slot_names[q] = cand_name
                    used_names.add(cand_name)
                    break

    b_set = set(b_nodes)
    cx_ctrls: Set[int] = {c for c, _ in forward_cxs}
    # Any b in B that is NEVER a CX control folds its trailing H(b) all the way backward:
    #   PZ(b, 0) -> PX(b, 0), PX(b, 0) -> PZ(b, 0), CX(u, b) -> CZ(u, b), and H(b) disappears!
    folded_b: Set[int] = {b for b in b_set if b not in cx_ctrls}
    remaining_h_b: List[int] = [b for b in b_nodes if b not in folded_b]

    ops_out: List[LMOp] = []
    for q in range(n):
        pk = prep_kind[q]
        if isinstance(pk, tuple) and pk[0] == "IN":
            continue
        if q in folded_b:
            eff_pk = "PX" if pk == "PZ" else "PZ"
        else:
            eff_pk = str(pk)
        ops_out.append(LMOp(eff_pk, slot_names[q], "", _ZERO_PHASE, None))

    for c, t in forward_cxs:
        if t in folded_b:
            ops_out.append(LMOp("CZ", slot_names[c], slot_names[t]))
        else:
            ops_out.append(LMOp("CX", slot_names[c], slot_names[t]))

    for b in remaining_h_b:
        ops_out.append(LMOp("H", slot_names[b]))

    return _rebuild_circuit(orig, ops_out, outputs=tuple(slot_names))


def _f2_canonical_rref(rows: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Compute exact canonical Reduced Row-Echelon Form over F_2 (independent of input generator basis)."""
    pivots: Dict[int, int] = {}
    for m in rows:
        v = m
        while v:
            p = v.bit_length() - 1
            if p in pivots:
                v ^= pivots[p]
            else:
                for bp, bv in pivots.items():
                    if (v >> bp) & 1:
                        v ^= bv
                for bp, bv in list(pivots.items()):
                    if (bv >> p) & 1:
                        pivots[bp] = bv ^ v
                pivots[p] = v
                break
    sorted_pivs = sorted(pivots.keys())
    return [pivots[p] for p in sorted_pivs], sorted_pivs


def _f2_reduce_mod_rref(v: int, basis: Sequence[int], pivs: Sequence[int]) -> int:
    for bv, p in zip(basis, pivs):
        if (v >> p) & 1:
            v ^= bv
    return v


def pass_dual_stabilizer_isometry_peel(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    max_qubits: int = 128,
) -> Tuple[LinearMapCircuit, bool]:
    """Exact dual X+Z stabilizer peeling for CSS isometries and bipartite graph states.

    Enforces a mandatory exact ``O(n^3)`` symplectic Clifford tableau verification guard
    before accepting, and accepts strictly if ``(two_qubit, depth_2q, total_quantum_gates)``
    improves without increasing ``two_qubit``.
    """
    rec = _recognize_css_or_bipartite_graph(circ, max_qubits=max_qubits)
    if rec is None:
        return circ, False

    mode, n, sx, sz, lx, lz, bipart = rec
    st_old = compute_stats(circ)
    old_2q = int(st_old["two_qubit"])
    old_key = (old_2q, int(st_old["depth_2q"]), int(st_old["total_quantum_gates"]))

    candidates: List[Tuple[LinearMapCircuit, Dict[str, Any], Tuple[int, int, int]]] = []

    if mode == "css":
        bases_to_try: List[Tuple[List[int], List[int], List[int], List[int]]] = [(sx, sz, lx, lz)]
        if n <= 64:
            rx, px = _f2_canonical_rref(sx)
            rz, pz = _f2_canonical_rref(sz)
            rlx = [_f2_reduce_mod_rref(v, rx, px) for v in lx]
            rlz = [_f2_reduce_mod_rref(v, rz, pz) for v in lz]
            if rx != sx or rz != sz or rlx != lx or rlz != lz:
                bases_to_try.append((rx, rz, rlx, rlz))
        for cur_sx, cur_sz, cur_lx, cur_lz in bases_to_try:
            res = _peel_css_dual(n, cur_sx, cur_sz, cur_lx, cur_lz, max_steps=max(4 * old_2q + 2 * n, 256))
            if res is not None:
                pk, fwd_cxs = res
                cand = _build_synthesized_circuit(circ, n, pk, fwd_cxs)
                st_c = compute_stats(cand)
                ckey = (int(st_c["two_qubit"]), int(st_c["depth_2q"]), int(st_c["total_quantum_gates"]))
                candidates.append((cand, st_c, ckey))
    else:
        assert bipart is not None
        w_nodes, b_nodes = bipart
        colorings = [(w_nodes, b_nodes, sx, sz)]
        # On small bipartite graphs (n <= 32), also try swapped 2-coloring (B, W)
        if n <= 32:
            colorings.append((b_nodes, w_nodes, sz, sx))

        for _, bn, cur_sx, cur_sz in colorings:
            res = _peel_css_dual(
                n,
                cur_sx,
                cur_sz,
                [],
                [],
                b_set=frozenset(bn),
                max_steps=max(4 * old_2q + 2 * n, 256),
            )
            if res is None:
                continue
            pk, fwd_cxs = res
            cand = _build_synthesized_circuit(circ, n, pk, fwd_cxs, b_nodes=bn)
            st_c = compute_stats(cand)
            ckey = (int(st_c["two_qubit"]), int(st_c["depth_2q"]), int(st_c["total_quantum_gates"]))
            candidates.append((cand, st_c, ckey))

    if not candidates:
        return circ, False

    candidates.sort(key=lambda item: item[2])
    best_cand, best_st, best_key = candidates[0]

    # Strict acceptance guard: never increase two_qubit, strictly improve (2Q, D2Q, Tot)
    if best_key[0] > old_2q or not (best_key < old_key):
        return circ, False

    # Mandatory structural + exact O(n^3) symplectic verification guard!
    validate_linear_map_circuit(best_cand)
    if not _verify_symplectic_isometry_exact(circ, best_cand):
        return circ, False

    _record_trace(
        trace,
        "f1_dual_stabilizer_isometry_peel",
        {
            "mode": mode,
            "qubits": n,
            "old_2q": old_key[0],
            "new_2q": best_key[0],
            "old_depth_2q": old_key[1],
            "new_depth_2q": best_key[1],
            "old_total": old_key[2],
            "new_total": best_key[2],
        },
    )
    return best_cand, True
