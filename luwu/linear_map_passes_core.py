"""Core Evolutionary ZX_perp + hybrid General Linear-Map Compiler Passes: G0..3 (LuWu).

Implements:
  - G0 (`pass_seed_norm`): Canonical reset lowering, condition/Pauli normalization,
    1Q fusion, H-conjugation, and 2Q cancellation across commuting 1Q ops.
  - G1 (`pass_boundary_copy_and_stateprep`): Bidirectional Pauli-leaf & Euler
    boundary absorption, COPY rules, ZX_perp + hybrid Ry-canonical multiplexer basis flip,
    Z-equivalence stabilizer-cone propagation, and non-unitary phase-gadget fusion/synthesis.
  - G2 (`pass_ground_and_eager_meas`): Dead private measurement -> DISCARD,
    backward ZX_ground causal-cone pruning, exact Z/X-dephasing ancilla elimination,
    and no-FF-safe deferred-to-eager measurement commutation.
  - G3 (`pass_global_pauli_frame`): O(|ops|) global Clifford Pauli-frame tracking
    with exact scalar phase, classical bit substitution, classical_map absorption,
    and dead-measurement/ground cleanup.
  - Cumulative wrappers: `run_linear_map_g0`, `run_linear_map_g1`, `run_linear_map_g2`, `run_linear_map_g3`.

Every pass has signature:
    (circ: LinearMapCircuit, trace: Optional[List[Dict[str, Any]]] = None, ...)
        -> Tuple[LinearMapCircuit, bool]
and runs in O(|ops|) or O(|ops| log |ops|) time while preserving exact semantics
(Tier 1 exact matrix / exact scalar and Tier 2 exact labeled Choi family).
"""

from __future__ import annotations

import cmath
from fractions import Fraction
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    lower_resets,
    snap_angle_to_fraction,
)

__all__ = [
    "pass_seed_norm",
    "pass_boundary_copy_and_stateprep",
    "pass_ground_and_eager_meas",
    "pass_global_pauli_frame",
    "run_linear_map_g0",
    "run_linear_map_g1",
    "run_linear_map_g2",
    "run_linear_map_g3",
]

_ZERO_BIT = AffineBit(0, frozenset())
_ONE_BIT = AffineBit(1, frozenset())
_ZERO_PHASE = AffinePhase(Fraction(0))
_HALF = Fraction(1, 2)
_THREE_HALVES = Fraction(3, 2)
_ONE = Fraction(1, 1)
_QUARTER = Fraction(1, 4)
_SEVEN_QUARTERS = Fraction(7, 4)

if hasattr(int, "bit_count"):
    def _popcount(x: int) -> int:
        return x.bit_count()
else:
    def _popcount(x: int) -> int:
        return bin(x).count("1")


# ---------------------------------------------------------------------------
# Internal Utilities
# ---------------------------------------------------------------------------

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


def _op_wires(op: LMOp) -> Tuple[str, ...]:
    if op.kind in ("CX", "CZ"):
        return (op.wire, op.other)
    if op.kind in ("RESET_Z", "RESET_X"):
        return (op.wire, op.other)
    return (op.wire,)


def _op_bits(op: LMOp) -> Set[str]:
    bits: Set[str] = set()
    if op.phase.bits:
        bits.update(op.phase.bits)
    if op.phase.sign_bits:
        bits.update(op.phase.sign_bits)
    if op.cond is not None and op.cond.bits:
        bits.update(op.cond.bits)
    return bits


def _used_raw_bits(
    ops: Sequence[LMOp],
    classical_outputs: Tuple[str, ...],
    classical_map: Dict[str, AffineBit],
) -> Set[str]:
    used: Set[str] = set()
    for c in classical_outputs:
        ab = classical_map.get(c)
        if ab is not None:
            used.update(ab.bits)
        else:
            used.add(c)
    for op in ops:
        if op.phase.bits:
            used.update(op.phase.bits)
        if op.phase.sign_bits:
            used.update(op.phase.sign_bits)
        if op.cond is not None and op.cond.bits:
            used.update(op.cond.bits)
    return used


def _cost_tuple(stats: Dict[str, Any]) -> Tuple[int, ...]:
    return (
        int(stats["two_qubit"]),
        int(stats["non_clifford"]),
        int(stats["feedforward_ops"]),
        int(stats["meas_count"]),
        int(stats["reset_equiv_count"]),
        int(stats["total_quantum_gates"]),
        int(stats["depth_causal"]),
    )


def _build_wire_lists(
    ops: Sequence[LMOp],
    *,
    need_pos: bool = True,
) -> Tuple[Dict[str, List[int]], Dict[Tuple[int, str], int]]:
    """Build per-wire ordered op index lists and optional position lookup in O(|ops|)."""
    wire_ops: Dict[str, List[int]] = {}
    pos_in_wire: Dict[Tuple[int, str], int] = {}
    if need_pos:
        for idx, op in enumerate(ops):
            w = op.wire
            lst = wire_ops.get(w)
            if lst is None:
                lst = []
                wire_ops[w] = lst
            pos_in_wire[(idx, w)] = len(lst)
            lst.append(idx)
            if op.kind in ("CX", "CZ"):
                w2 = op.other
                lst2 = wire_ops.get(w2)
                if lst2 is None:
                    lst2 = []
                    wire_ops[w2] = lst2
                pos_in_wire[(idx, w2)] = len(lst2)
                lst2.append(idx)
    else:
        for idx, op in enumerate(ops):
            w = op.wire
            lst = wire_ops.get(w)
            if lst is None:
                wire_ops[w] = [idx]
            else:
                lst.append(idx)
            if op.kind in ("CX", "CZ"):
                w2 = op.other
                lst2 = wire_ops.get(w2)
                if lst2 is None:
                    wire_ops[w2] = [idx]
                else:
                    lst2.append(idx)
    return wire_ops, pos_in_wire


def _prev_active_on_wire(
    ops: Sequence[Optional[LMOp]],
    wire_ops: Dict[str, List[int]],
    w: str,
    pos: int,
) -> Tuple[int, int]:
    """Return (op_idx, pos_in_wire) of nearest non-None op strictly before `pos` on `w`, or (-1, -1)."""
    lst = wire_ops[w]
    p = pos - 1
    while p >= 0:
        idx = lst[p]
        if ops[idx] is not None:
            return idx, p
        p -= 1
    return -1, -1


def _next_active_on_wire(
    ops: Sequence[Optional[LMOp]],
    wire_ops: Dict[str, List[int]],
    w: str,
    pos: int,
) -> Tuple[int, int]:
    """Return (op_idx, pos_in_wire) of nearest non-None op strictly after `pos` on `w`, or (-1, -1)."""
    lst = wire_ops[w]
    n = len(lst)
    p = pos + 1
    while p < n:
        idx = lst[p]
        if ops[idx] is not None:
            return idx, p
        p += 1
    return -1, -1


# ---------------------------------------------------------------------------
# G0: Seed Normalization
# ---------------------------------------------------------------------------

def _seed_norm_single_sweep(
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """One O(|ops|) linear sweep of G0 algebraic normalization rules."""
    changed = False

    # Step 1: Condition & Pauli-phase normalization + zero-phase deletion
    norm_ops: List[LMOp] = []
    for op in ops_in:
        cond = op.cond
        ph = op.phase
        kind = op.kind

        if cond is not None:
            if cond.is_zero():
                changed = True
                _record(trace, "drop_false_cond", kind=kind, wire=op.wire)
                continue
            if cond.is_one():
                cond = None
                changed = True
                _record(trace, "strip_true_cond", kind=kind, wire=op.wire)
            elif kind in ("Z", "X") and ph.is_const() and ph.offset == 1:
                ph = AffinePhase(offset=Fraction(cond.const), bits=cond.bits)
                cond = None
                changed = True
                _record(trace, "norm_cond_pauli", kind=kind, wire=op.wire)

        if kind in ("Z", "X") and ph.is_zero():
            changed = True
            _record(trace, "drop_zero_phase", kind=kind, wire=op.wire)
            continue

        if cond is not op.cond or ph is not op.phase:
            norm_ops.append(LMOp(kind=kind, wire=op.wire, other=op.other, phase=ph, cond=cond))
        else:
            norm_ops.append(op)

    n = len(norm_ops)
    if n == 0:
        return [], scalar, changed

    # Build per-wire doubly-linked active chains via compact lists
    ops: List[Optional[LMOp]] = list(norm_ops)
    wire_ops, pos_in_wire = _build_wire_lists(norm_ops)
    _MAX_COMMUTE_HOPS = 24

    for i in range(n):
        op = ops[i]
        if op is None:
            continue
        kind = op.kind
        w = op.wire

        # --- Z / X fusion across commuting 2Q gates & same-axis ops ---
        if kind in ("Z", "X"):
            cur = op
            pos = pos_in_wire[(i, w)]
            # Walk backward on w across commuting ops to find fusible same-axis op
            # or Z(a); X(1); Z(b) / X(a); Z(1); X(b) sandwich!
            p = pos - 1
            hops = 0
            while p >= 0 and hops < _MAX_COMMUTE_HOPS:
                j = wire_ops[w][p]
                prev = ops[j]
                p -= 1
                if prev is None:
                    continue
                hops += 1

                if prev.kind == kind:
                    if prev.cond == cur.cond and prev.phase.can_add(cur.phase):
                        merged_ph = prev.phase + cur.phase
                        ops[j] = None
                        changed = True
                        if merged_ph.is_zero():
                            ops[i] = None
                            _record(trace, f"cancel_{kind.lower()}_pair", wire=w)
                            cur = None
                            break
                        else:
                            cur = LMOp(kind=kind, wire=w, phase=merged_ph, cond=cur.cond)
                            ops[i] = cur
                            _record(trace, f"fuse_{kind.lower()}", wire=w)
                            continue
                    # Check adaptive-angle + const cancellation:
                    # Z(a) + Z((-1)^S * (-a)) -> cond(S): Z(2a)
                    # Z(a) + Z((-1)^S * (+a)) -> cond(1^S): Z(2a)
                    if prev.cond is None and cur.cond is None:
                        c_ph, s_ph = None, None
                        if prev.phase.is_const() and cur.phase.sign_bits and not cur.phase.bits:
                            c_ph, s_ph = prev.phase, cur.phase
                        elif cur.phase.is_const() and prev.phase.sign_bits and not prev.phase.bits:
                            c_ph, s_ph = cur.phase, prev.phase
                        if c_ph is not None and s_ph is not None:
                            a_off = c_ph.offset
                            b_off = s_ph.offset
                            cond_const = -1
                            if (a_off + b_off) % 2 == 0:
                                cond_const = 0  # fires when XOR(S) == 1 => a + a = 2a
                            elif a_off == b_off:
                                cond_const = 1  # fires when XOR(S) == 0 => a + a = 2a
                            if cond_const != -1:
                                two_a = (2 * a_off) % 2
                                ops[j] = None
                                changed = True
                                if two_a == 0:
                                    ops[i] = None
                                    _record(trace, "fuse_adaptive_const_cancel", kind=kind, wire=w)
                                    cur = None
                                    break
                                if two_a == 1:
                                    cur = LMOp(
                                        kind=kind,
                                        wire=w,
                                        phase=AffinePhase(offset=Fraction(cond_const), bits=s_ph.sign_bits),
                                    )
                                else:
                                    cur = LMOp(
                                        kind=kind,
                                        wire=w,
                                        phase=AffinePhase(offset=two_a),
                                        cond=AffineBit(cond_const, s_ph.sign_bits),
                                    )
                                ops[i] = cur
                                _record(trace, "fuse_adaptive_const_to_cond", kind=kind, wire=w)
                                continue
                    # Different cond or incompatible sign_bits: Z commutes with Z, X with X
                    continue

                # Commuting 2Q gates
                if kind == "Z":
                    if prev.kind == "CZ" or (prev.kind == "CX" and prev.wire == w):
                        continue
                else:  # kind == "X"
                    if prev.kind == "CX" and prev.other == w:
                        continue

                # Check adjacent (hops == 1) Pauli sandwich:
                # Z(a); X(1); Z(b) -> X(1); Z(b - a) (+ scalar a)
                # X(a); Z(1); X(b) -> Z(1); X(b - a) (+ scalar a)
                opp = "X" if kind == "Z" else "Z"
                if (
                    hops == 1
                    and prev.kind == opp
                    and prev.cond is None
                    and prev.phase.is_const()
                    and prev.phase.offset == 1
                    and cur.cond is None
                    and cur.phase.is_const()
                ):
                    k_idx, _ = _prev_active_on_wire(ops, wire_ops, w, p + 1)
                    if k_idx >= 0:
                        pre2 = ops[k_idx]
                        if (
                            pre2 is not None
                            and pre2.kind == kind
                            and pre2.cond is None
                            and pre2.phase.is_const()
                        ):
                            a_off = pre2.phase.offset
                            b_off = cur.phase.offset
                            new_off = (b_off - a_off) % 2
                            scalar = scalar.add_phase(a_off)
                            ops[k_idx] = None
                            changed = True
                            if new_off == 0:
                                ops[i] = None
                                _record(trace, "pauli_sandwich_cancel", kind=kind, wire=w)
                                cur = None
                            else:
                                cur = LMOp(kind=kind, wire=w, phase=AffinePhase(new_off))
                                ops[i] = cur
                                _record(trace, "pauli_sandwich_merge", kind=kind, wire=w)
                break
            continue

        # --- H*H = I and H*Z(a)*H = X(a) / H*X(a)*H = Z(a) ---
        if kind == "H":
            pos = pos_in_wire[(i, w)]
            j, j_pos = _prev_active_on_wire(ops, wire_ops, w, pos)
            if j < 0:
                continue
            prev = ops[j]
            assert prev is not None
            if prev.kind == "H" and prev.cond == op.cond:
                ops[j] = None
                ops[i] = None
                changed = True
                _record(trace, "cancel_h_pair", wire=w)
                continue
            if op.cond is None and prev.kind in ("Z", "X"):
                k, _ = _prev_active_on_wire(ops, wire_ops, w, j_pos)
                if k >= 0:
                    pre2 = ops[k]
                    if pre2 is not None and pre2.kind == "H" and pre2.cond is None:
                        new_kind = "X" if prev.kind == "Z" else "Z"
                        ops[k] = None
                        ops[i] = None
                        ops[j] = LMOp(
                            kind=new_kind,
                            wire=w,
                            phase=prev.phase,
                            cond=prev.cond,
                        )
                        changed = True
                        _record(trace, "h_conjugate", old=prev.kind, new=new_kind, wire=w)
            continue

        # --- CX(c, t) * CX(c, t) = I across commuting 1Q ops ---
        if kind == "CX":
            c, t = op.wire, op.other
            # Walk back on c across Z(c, *), and on t across X(t, *)
            pc = pos_in_wire[(i, c)] - 1
            found_c = -1
            hops = 0
            while pc >= 0 and hops < _MAX_COMMUTE_HOPS:
                idx_c = wire_ops[c][pc]
                pc -= 1
                oc = ops[idx_c]
                if oc is None:
                    continue
                hops += 1
                if oc.kind == "Z":
                    continue
                if oc.kind == "CX" and oc.wire == c and oc.other == t and oc.cond == op.cond:
                    found_c = idx_c
                break
            if found_c >= 0:
                pt = pos_in_wire[(i, t)] - 1
                found_t = -1
                hops = 0
                while pt >= 0 and hops < _MAX_COMMUTE_HOPS:
                    idx_t = wire_ops[t][pt]
                    pt -= 1
                    ot = ops[idx_t]
                    if ot is None:
                        continue
                    hops += 1
                    if ot.kind == "X":
                        continue
                    if idx_t == found_c:
                        found_t = idx_t
                    break
                if found_t == found_c:
                    ops[found_c] = None
                    ops[i] = None
                    changed = True
                    _record(trace, "cancel_cx_pair", ctrl=c, targ=t)
            continue

        # --- CZ(a, b) * CZ(a, b) = I across commuting 1Q Z ops ---
        if kind == "CZ":
            a, b = op.wire, op.other
            pa = pos_in_wire[(i, a)] - 1
            found_a = -1
            hops = 0
            while pa >= 0 and hops < _MAX_COMMUTE_HOPS:
                idx_a = wire_ops[a][pa]
                pa -= 1
                oa = ops[idx_a]
                if oa is None:
                    continue
                hops += 1
                if oa.kind == "Z":
                    continue
                if oa.kind == "CZ" and oa.cond == op.cond and (
                    (oa.wire == a and oa.other == b) or (oa.wire == b and oa.other == a)
                ):
                    found_a = idx_a
                break
            if found_a >= 0:
                pb = pos_in_wire[(i, b)] - 1
                found_b = -1
                hops = 0
                while pb >= 0 and hops < _MAX_COMMUTE_HOPS:
                    idx_b = wire_ops[b][pb]
                    pb -= 1
                    ob = ops[idx_b]
                    if ob is None:
                        continue
                    hops += 1
                    if ob.kind == "Z":
                        continue
                    if idx_b == found_a:
                        found_b = idx_b
                    break
                if found_b == found_a:
                    ops[found_a] = None
                    ops[i] = None
                    changed = True
                    _record(trace, "cancel_cz_pair", a=a, b=b)
            continue

    out_ops = [op for op in ops if op is not None]
    return out_ops, scalar, changed


def pass_seed_norm(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """G0: Canonical reset lowering + O(|ops|) local 1Q/2Q normalization fixed point."""
    any_changed = False
    cur = circ

    if any(op.kind in ("RESET_Z", "RESET_X") for op in cur.ops):
        cur = lower_resets(cur)
        any_changed = True
        _record(trace, "lower_resets")

    ops = list(cur.ops)
    scalar = cur.scalar
    for _ in range(16):
        ops, scalar, ch = _seed_norm_single_sweep(ops, scalar, trace)
        if not ch:
            break
        any_changed = True

    if not any_changed:
        return circ, False
    return _rebuild(cur, ops, scalar=scalar), True


# ---------------------------------------------------------------------------
# G1: Boundary Absorption, COPY, Ry-Canonical Multiplexer & Phase-Gadget Fusion
# ---------------------------------------------------------------------------

def _boundary_forward_pass(
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """Forward Pauli-leaf & Euler absorption, forward COPY, and 1Q prep-effect contraction."""
    ops: List[Optional[LMOp]] = list(ops_in)
    # prep_idx[w] = index in `ops` of the pure PZ/PX op if w has had NO non-absorbed ops since
    prep_idx: Dict[str, int] = {}
    changed = False

    for i, op in enumerate(ops):
        if op is None:
            continue
        kind = op.kind
        w = op.wire

        if kind in ("PZ", "PX"):
            prep_idx[w] = i
            continue

        if kind == "Z":
            pidx = prep_idx.get(w)
            if pidx is not None:
                prep = ops[pidx]
                assert prep is not None
                p_ph = prep.phase
                a_ph = op.phase
                if op.cond is None:
                    if prep.kind == "PX" and p_ph.can_add(a_ph):
                        # Move fused PX to position i so any bits in a_ph are already defined
                        ops[pidx] = None
                        ops[i] = LMOp(kind="PX", wire=w, phase=p_ph + a_ph)
                        prep_idx[w] = i
                        changed = True
                        _record(trace, "fuse_z_into_px", wire=w)
                        continue
                    if prep.kind == "PZ":
                        if p_ph.is_const() and a_ph.is_const():
                            po = p_ph.offset
                            ao = a_ph.offset
                            if po == 0:
                                ops[i] = None
                                changed = True
                                _record(trace, "absorb_z_on_pz0", wire=w)
                                continue
                            if po == 1:
                                ops[i] = None
                                scalar = scalar.add_phase(ao)
                                changed = True
                                _record(trace, "absorb_z_on_pz1", wire=w)
                                continue
                            if po == _HALF:
                                # PZ(1/2) = e^{i*pi/4} PX(3/2); Z(a) PZ(1/2) = e^{i*pi/4} PX(a + 3/2)
                                ops[pidx] = None
                                ops[i] = LMOp(kind="PX", wire=w, phase=AffinePhase(ao + _THREE_HALVES))
                                scalar = scalar.add_phase(_QUARTER)
                                prep_idx[w] = i
                                changed = True
                                _record(trace, "euler_z_on_pz_half", wire=w)
                                continue
                            if po == _THREE_HALVES:
                                # PZ(3/2) = e^{i*7*pi/4} PX(1/2); Z(a) PZ(3/2) = e^{i*7*pi/4} PX(a + 1/2)
                                ops[pidx] = None
                                ops[i] = LMOp(kind="PX", wire=w, phase=AffinePhase(ao + _HALF))
                                scalar = scalar.add_phase(_SEVEN_QUARTERS)
                                prep_idx[w] = i
                                changed = True
                                _record(trace, "euler_z_on_pz_3half", wire=w)
                                continue
                        elif p_ph.is_const() and p_ph.offset == 0:
                            # Z(a) on |0> = |0> even when a depends on bits!
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_z_on_pz0", wire=w)
                            continue
                        elif p_ph.is_pauli_only() and p_ph.bits:
                            # CPTP branch global phase e^{i*pi*a*b} cancels in K rho K^dag
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_z_on_pz_pauli_branch", wire=w)
                            continue
                else:
                    # Conditional Z on PZ(0) or Pauli-branch PZ(b)
                    if prep.kind == "PZ":
                        if (p_ph.is_const() and p_ph.offset == 0) or (p_ph.is_pauli_only() and p_ph.bits):
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_cond_z_on_pz", wire=w)
                            continue
                prep_idx.pop(w, None)
            continue

        if kind == "X":
            pidx = prep_idx.get(w)
            if pidx is not None:
                prep = ops[pidx]
                assert prep is not None
                p_ph = prep.phase
                a_ph = op.phase
                if op.cond is None:
                    if prep.kind == "PZ" and p_ph.can_add(a_ph):
                        ops[pidx] = None
                        ops[i] = LMOp(kind="PZ", wire=w, phase=p_ph + a_ph)
                        prep_idx[w] = i
                        changed = True
                        _record(trace, "fuse_x_into_pz", wire=w)
                        continue
                    if prep.kind == "PX":
                        if p_ph.is_const() and a_ph.is_const():
                            po = p_ph.offset
                            ao = a_ph.offset
                            if po == 0:
                                ops[i] = None
                                changed = True
                                _record(trace, "absorb_x_on_px0", wire=w)
                                continue
                            if po == 1:
                                ops[i] = None
                                scalar = scalar.add_phase(ao)
                                changed = True
                                _record(trace, "absorb_x_on_px1", wire=w)
                                continue
                            if po == _HALF:
                                ops[pidx] = None
                                ops[i] = LMOp(kind="PZ", wire=w, phase=AffinePhase(ao + _THREE_HALVES))
                                scalar = scalar.add_phase(_QUARTER)
                                prep_idx[w] = i
                                changed = True
                                _record(trace, "euler_x_on_px_half", wire=w)
                                continue
                            if po == _THREE_HALVES:
                                ops[pidx] = None
                                ops[i] = LMOp(kind="PZ", wire=w, phase=AffinePhase(ao + _HALF))
                                scalar = scalar.add_phase(_SEVEN_QUARTERS)
                                prep_idx[w] = i
                                changed = True
                                _record(trace, "euler_x_on_px_3half", wire=w)
                                continue
                        elif p_ph.is_const() and p_ph.offset == 0:
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_x_on_px0", wire=w)
                            continue
                        elif p_ph.is_pauli_only() and p_ph.bits:
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_x_on_px_pauli_branch", wire=w)
                            continue
                else:
                    if prep.kind == "PX":
                        if (p_ph.is_const() and p_ph.offset == 0) or (p_ph.is_pauli_only() and p_ph.bits):
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_cond_x_on_px", wire=w)
                            continue
                prep_idx.pop(w, None)
            continue

        if kind == "H":
            pidx = prep_idx.get(w)
            if pidx is not None and op.cond is None:
                prep = ops[pidx]
                assert prep is not None
                new_kind = "PX" if prep.kind == "PZ" else "PZ"
                ops[pidx] = LMOp(kind=new_kind, wire=w, phase=prep.phase)
                ops[i] = None
                changed = True
                _record(trace, "h_on_prep", old=prep.kind, new=new_kind, wire=w)
                continue
            prep_idx.pop(w, None)
            continue

        if kind == "CX":
            c, t = op.wire, op.other
            if op.cond is None:
                c_pidx = prep_idx.get(c)
                if c_pidx is not None:
                    c_prep = ops[c_pidx]
                    assert c_prep is not None
                    if c_prep.kind == "PZ" and c_prep.phase.is_pauli_only():
                        if c_prep.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_cx_ctrl_pz0", ctrl=c, targ=t)
                            continue
                        else:
                            # Replace CX with X(t, c_prep.phase); c remains pure PZ!
                            x_op = LMOp(kind="X", wire=t, phase=c_prep.phase)
                            ops[i] = x_op
                            changed = True
                            _record(trace, "copy_cx_ctrl_pz_pauli", ctrl=c, targ=t)
                            # Immediately try absorbing x_op into t if t is pure PZ
                            t_pidx = prep_idx.get(t)
                            if t_pidx is not None:
                                t_prep = ops[t_pidx]
                                assert t_prep is not None
                                if t_prep.kind == "PZ" and t_prep.phase.can_add(x_op.phase):
                                    ops[t_pidx] = None
                                    ops[i] = LMOp(kind="PZ", wire=t, phase=t_prep.phase + x_op.phase)
                                    prep_idx[t] = i
                                else:
                                    prep_idx.pop(t, None)
                            continue
                t_pidx = prep_idx.get(t)
                if t_pidx is not None:
                    t_prep = ops[t_pidx]
                    assert t_prep is not None
                    if t_prep.kind == "PX" and t_prep.phase.is_pauli_only():
                        if t_prep.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_cx_targ_px0", ctrl=c, targ=t)
                            continue
                        else:
                            z_op = LMOp(kind="Z", wire=c, phase=t_prep.phase)
                            ops[i] = z_op
                            changed = True
                            _record(trace, "copy_cx_targ_px_pauli", ctrl=c, targ=t)
                            c_pidx2 = prep_idx.get(c)
                            if c_pidx2 is not None:
                                c_prep2 = ops[c_pidx2]
                                assert c_prep2 is not None
                                if c_prep2.kind == "PX" and c_prep2.phase.can_add(z_op.phase):
                                    ops[c_pidx2] = None
                                    ops[i] = LMOp(kind="PX", wire=c, phase=c_prep2.phase + z_op.phase)
                                    prep_idx[c] = i
                                else:
                                    prep_idx.pop(c, None)
                            continue
            prep_idx.pop(c, None)
            prep_idx.pop(t, None)
            continue

        if kind == "CZ":
            a, b = op.wire, op.other
            if op.cond is None:
                a_pidx = prep_idx.get(a)
                if a_pidx is not None:
                    a_prep = ops[a_pidx]
                    assert a_prep is not None
                    if a_prep.kind == "PZ" and a_prep.phase.is_pauli_only():
                        if a_prep.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_cz_pz0", a=a, b=b)
                            continue
                        else:
                            z_op = LMOp(kind="Z", wire=b, phase=a_prep.phase)
                            ops[i] = z_op
                            changed = True
                            _record(trace, "copy_cz_pz_pauli", a=a, b=b)
                            prep_idx.pop(b, None)
                            continue
                b_pidx = prep_idx.get(b)
                if b_pidx is not None:
                    b_prep = ops[b_pidx]
                    assert b_prep is not None
                    if b_prep.kind == "PZ" and b_prep.phase.is_pauli_only():
                        if b_prep.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_cz_pz0", a=b, b=a)
                            continue
                        else:
                            z_op = LMOp(kind="Z", wire=a, phase=b_prep.phase)
                            ops[i] = z_op
                            changed = True
                            _record(trace, "copy_cz_pz_pauli", a=b, b=a)
                            prep_idx.pop(a, None)
                            continue
            prep_idx.pop(a, None)
            prep_idx.pop(b, None)
            continue

        # Closed 1-qubit prep-to-postselect exact scalar contraction!
        if kind in ("POST_Z", "POST_X"):
            pidx = prep_idx.pop(w, None)
            if pidx is not None:
                prep = ops[pidx]
                assert prep is not None
                if prep.phase.is_const() and op.phase.is_const():
                    p = prep.phase.offset
                    q = op.phase.offset
                    same_basis = (prep.kind == "PZ" and kind == "POST_Z") or (
                        prep.kind == "PX" and kind == "POST_X"
                    )
                    if same_basis:
                        # (1 + exp(i*pi*(p + q))) / 2
                        scalar = scalar.mul_power2(-2).add_phase_node((p + q) % 2)
                        ops[pidx] = None
                        ops[i] = None
                        changed = True
                        _record(trace, "contract_1q_scalar_same", wire=w)
                        continue
                    else:
                        # Cross basis: exact when p in {0, 1} or q in {0, 1}
                        if p == 0 or q == 0:
                            scalar = scalar.mul_power2(-1)
                            ops[pidx] = None
                            ops[i] = None
                            changed = True
                            _record(trace, "contract_1q_scalar_cross", wire=w)
                            continue
                        if p == 1:
                            scalar = scalar.mul_power2(-1).add_phase(q)
                            ops[pidx] = None
                            ops[i] = None
                            changed = True
                            _record(trace, "contract_1q_scalar_cross", wire=w)
                            continue
                        if q == 1:
                            scalar = scalar.mul_power2(-1).add_phase(p)
                            ops[pidx] = None
                            ops[i] = None
                            changed = True
                            _record(trace, "contract_1q_scalar_cross", wire=w)
                            continue
            continue

        # Closing ops invalidate prep_idx
        if kind in ("MZ", "MX", "DISCARD"):
            prep_idx.pop(w, None)
            continue

    out_ops = [op for op in ops if op is not None]
    return out_ops, scalar, changed


def _boundary_backward_pass(
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """Backward Pauli-effect & Euler absorption + backward COPY into POST_Z / POST_X."""
    n = len(ops_in)
    if n == 0:
        return [], scalar, False

    # Precompute bit definition indices so backward COPY never moves a bit before its definition
    bit_def_idx: Dict[str, int] = {}
    for idx, op in enumerate(ops_in):
        if op.kind in ("MZ", "MX"):
            bit_def_idx[op.other] = idx

    def _bits_ready_at(ph: AffinePhase, target_idx: int) -> bool:
        for b in ph.bits:
            if bit_def_idx.get(b, n) >= target_idx:
                return False
        for b in ph.sign_bits:
            if bit_def_idx.get(b, n) >= target_idx:
                return False
        return True

    ops: List[Optional[LMOp]] = list(ops_in)
    post_idx: Dict[str, int] = {}
    changed = False

    for i in range(n - 1, -1, -1):
        op = ops[i]
        if op is None:
            continue
        kind = op.kind
        w = op.wire

        if kind in ("POST_Z", "POST_X"):
            post_idx[w] = i
            continue

        if kind == "Z":
            eidx = post_idx.get(w)
            if eidx is not None:
                eff = ops[eidx]
                assert eff is not None
                e_ph = eff.phase
                a_ph = op.phase
                if op.cond is None:
                    if eff.kind == "POST_X" and e_ph.can_add(a_ph):
                        # Keep POST_X at eidx (later index => all bits defined!)
                        ops[eidx] = LMOp(kind="POST_X", wire=w, phase=e_ph + a_ph)
                        ops[i] = None
                        changed = True
                        _record(trace, "fuse_z_into_postx", wire=w)
                        continue
                    if eff.kind == "POST_Z":
                        if e_ph.is_const() and a_ph.is_const():
                            eo = e_ph.offset
                            ao = a_ph.offset
                            if eo == 0:
                                ops[i] = None
                                changed = True
                                _record(trace, "absorb_z_into_postz0", wire=w)
                                continue
                            if eo == 1:
                                ops[i] = None
                                scalar = scalar.add_phase(ao)
                                changed = True
                                _record(trace, "absorb_z_into_postz1", wire=w)
                                continue
                            if eo == _HALF:
                                ops[eidx] = LMOp(kind="POST_X", wire=w, phase=AffinePhase(ao + _THREE_HALVES))
                                ops[i] = None
                                scalar = scalar.add_phase(_QUARTER)
                                changed = True
                                _record(trace, "euler_z_into_postz_half", wire=w)
                                continue
                            if eo == _THREE_HALVES:
                                ops[eidx] = LMOp(kind="POST_X", wire=w, phase=AffinePhase(ao + _HALF))
                                ops[i] = None
                                scalar = scalar.add_phase(_SEVEN_QUARTERS)
                                changed = True
                                _record(trace, "euler_z_into_postz_3half", wire=w)
                                continue
                        elif e_ph.is_const() and e_ph.offset == 0:
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_z_into_postz0", wire=w)
                            continue
                else:
                    if eff.kind == "POST_Z" and e_ph.is_const() and e_ph.offset == 0:
                        ops[i] = None
                        changed = True
                        _record(trace, "absorb_cond_z_into_postz0", wire=w)
                        continue
                post_idx.pop(w, None)
            continue

        if kind == "X":
            eidx = post_idx.get(w)
            if eidx is not None:
                eff = ops[eidx]
                assert eff is not None
                e_ph = eff.phase
                a_ph = op.phase
                if op.cond is None:
                    if eff.kind == "POST_Z" and e_ph.can_add(a_ph):
                        ops[eidx] = LMOp(kind="POST_Z", wire=w, phase=e_ph + a_ph)
                        ops[i] = None
                        changed = True
                        _record(trace, "fuse_x_into_postz", wire=w)
                        continue
                    if eff.kind == "POST_X":
                        if e_ph.is_const() and a_ph.is_const():
                            eo = e_ph.offset
                            ao = a_ph.offset
                            if eo == 0:
                                ops[i] = None
                                changed = True
                                _record(trace, "absorb_x_into_postx0", wire=w)
                                continue
                            if eo == 1:
                                ops[i] = None
                                scalar = scalar.add_phase(ao)
                                changed = True
                                _record(trace, "absorb_x_into_postx1", wire=w)
                                continue
                            if eo == _HALF:
                                ops[eidx] = LMOp(kind="POST_Z", wire=w, phase=AffinePhase(ao + _THREE_HALVES))
                                ops[i] = None
                                scalar = scalar.add_phase(_QUARTER)
                                changed = True
                                _record(trace, "euler_x_into_postx_half", wire=w)
                                continue
                            if eo == _THREE_HALVES:
                                ops[eidx] = LMOp(kind="POST_Z", wire=w, phase=AffinePhase(ao + _HALF))
                                ops[i] = None
                                scalar = scalar.add_phase(_SEVEN_QUARTERS)
                                changed = True
                                _record(trace, "euler_x_into_postx_3half", wire=w)
                                continue
                        elif e_ph.is_const() and e_ph.offset == 0:
                            ops[i] = None
                            changed = True
                            _record(trace, "absorb_x_into_postx0", wire=w)
                            continue
                else:
                    if eff.kind == "POST_X" and e_ph.is_const() and e_ph.offset == 0:
                        ops[i] = None
                        changed = True
                        _record(trace, "absorb_cond_x_into_postx0", wire=w)
                        continue
                post_idx.pop(w, None)
            continue

        if kind == "H":
            eidx = post_idx.get(w)
            if eidx is not None and op.cond is None:
                eff = ops[eidx]
                assert eff is not None
                new_kind = "POST_X" if eff.kind == "POST_Z" else "POST_Z"
                ops[eidx] = LMOp(kind=new_kind, wire=w, phase=eff.phase)
                ops[i] = None
                changed = True
                _record(trace, "h_into_post", old=eff.kind, new=new_kind, wire=w)
                continue
            post_idx.pop(w, None)
            continue

        if kind == "CX":
            c, t = op.wire, op.other
            if op.cond is None:
                c_eidx = post_idx.get(c)
                if c_eidx is not None:
                    c_eff = ops[c_eidx]
                    assert c_eff is not None
                    if c_eff.kind == "POST_Z" and c_eff.phase.is_pauli_only() and _bits_ready_at(c_eff.phase, i):
                        if c_eff.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_back_cx_postz0", ctrl=c, targ=t)
                            continue
                        else:
                            ops[i] = LMOp(kind="X", wire=t, phase=c_eff.phase)
                            changed = True
                            _record(trace, "copy_back_cx_postz_pauli", ctrl=c, targ=t)
                            t_eidx = post_idx.get(t)
                            if t_eidx is not None:
                                t_eff = ops[t_eidx]
                                assert t_eff is not None
                                if t_eff.kind == "POST_Z" and t_eff.phase.can_add(c_eff.phase):
                                    ops[t_eidx] = LMOp(kind="POST_Z", wire=t, phase=t_eff.phase + c_eff.phase)
                                    ops[i] = None
                                else:
                                    post_idx.pop(t, None)
                            continue
                t_eidx = post_idx.get(t)
                if t_eidx is not None:
                    t_eff = ops[t_eidx]
                    assert t_eff is not None
                    if t_eff.kind == "POST_X" and t_eff.phase.is_pauli_only() and _bits_ready_at(t_eff.phase, i):
                        if t_eff.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_back_cx_postx0", ctrl=c, targ=t)
                            continue
                        else:
                            ops[i] = LMOp(kind="Z", wire=c, phase=t_eff.phase)
                            changed = True
                            _record(trace, "copy_back_cx_postx_pauli", ctrl=c, targ=t)
                            c_eidx2 = post_idx.get(c)
                            if c_eidx2 is not None:
                                c_eff2 = ops[c_eidx2]
                                assert c_eff2 is not None
                                if c_eff2.kind == "POST_X" and c_eff2.phase.can_add(t_eff.phase):
                                    ops[c_eidx2] = LMOp(kind="POST_X", wire=c, phase=c_eff2.phase + t_eff.phase)
                                    ops[i] = None
                                else:
                                    post_idx.pop(c, None)
                            continue
            post_idx.pop(c, None)
            post_idx.pop(t, None)
            continue

        if kind == "CZ":
            a, b = op.wire, op.other
            if op.cond is None:
                a_eidx = post_idx.get(a)
                if a_eidx is not None:
                    a_eff = ops[a_eidx]
                    assert a_eff is not None
                    if a_eff.kind == "POST_Z" and a_eff.phase.is_pauli_only() and _bits_ready_at(a_eff.phase, i):
                        if a_eff.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_back_cz_postz0", a=a, b=b)
                            continue
                        else:
                            ops[i] = LMOp(kind="Z", wire=b, phase=a_eff.phase)
                            changed = True
                            _record(trace, "copy_back_cz_postz_pauli", a=a, b=b)
                            post_idx.pop(b, None)
                            continue
                b_eidx = post_idx.get(b)
                if b_eidx is not None:
                    b_eff = ops[b_eidx]
                    assert b_eff is not None
                    if b_eff.kind == "POST_Z" and b_eff.phase.is_pauli_only() and _bits_ready_at(b_eff.phase, i):
                        if b_eff.phase.is_zero():
                            ops[i] = None
                            changed = True
                            _record(trace, "copy_back_cz_postz0", a=b, b=a)
                            continue
                        else:
                            ops[i] = LMOp(kind="Z", wire=a, phase=b_eff.phase)
                            changed = True
                            _record(trace, "copy_back_cz_postz_pauli", a=b, b=a)
                            post_idx.pop(a, None)
                            continue
            post_idx.pop(a, None)
            post_idx.pop(b, None)
            continue

        post_idx.pop(w, None)

    out_ops = [op for op in ops if op is not None]
    return out_ops, scalar, changed


# ---------------------------------------------------------------------------
# Lightweight Exact 2x2 SU(2) Helpers & ZX_perp + hybrid Bell-Gadget Fusion
# ---------------------------------------------------------------------------

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_MAT2_ID: Tuple[complex, complex, complex, complex] = (1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j)
_MAT2_X: Tuple[complex, complex, complex, complex] = (0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 0.0j)
_MAT2_Z: Tuple[complex, complex, complex, complex] = (1.0 + 0.0j, 0.0j, 0.0j, -1.0 + 0.0j)
_MAT2_H: Tuple[complex, complex, complex, complex] = (
    complex(_INV_SQRT2),
    complex(_INV_SQRT2),
    complex(_INV_SQRT2),
    complex(-_INV_SQRT2),
)


def _exp_ipi(f: Fraction) -> complex:
    p = f % 2
    if p == 0:
        return 1.0 + 0.0j
    if p == _HALF:
        return 1.0j
    if p == 1:
        return -1.0 + 0.0j
    if p == _THREE_HALVES:
        return -1.0j
    ang = math.pi * float(p)
    return complex(math.cos(ang), math.sin(ang))


def _mm2(
    a: Tuple[complex, complex, complex, complex],
    b: Tuple[complex, complex, complex, complex],
) -> Tuple[complex, complex, complex, complex]:
    a00, a01, a10, a11 = a
    b00, b01, b10, b11 = b
    return (
        a00 * b00 + a01 * b10,
        a00 * b01 + a01 * b11,
        a10 * b00 + a11 * b10,
        a10 * b01 + a11 * b11,
    )


def _mv2(
    m: Tuple[complex, complex, complex, complex],
    v: Tuple[complex, complex],
) -> Tuple[complex, complex]:
    return (m[0] * v[0] + m[1] * v[1], m[2] * v[0] + m[3] * v[1])


def _mat2_x(phase_pi: Fraction) -> Tuple[complex, complex, complex, complex]:
    c = _exp_ipi(phase_pi)
    a = 0.5 * (1.0 + c)
    b = 0.5 * (1.0 - c)
    return (a, b, b, a)


def _mat2_z(phase_pi: Fraction) -> Tuple[complex, complex, complex, complex]:
    return (1.0 + 0.0j, 0.0j, 0.0j, _exp_ipi(phase_pi))


def _op_mat2(op: LMOp) -> Tuple[complex, complex, complex, complex]:
    k = op.kind
    if k == "Z":
        return (1.0 + 0.0j, 0.0j, 0.0j, _exp_ipi(op.phase.offset))
    if k == "X":
        c = _exp_ipi(op.phase.offset)
        a = 0.5 * (1.0 + c)
        b = 0.5 * (1.0 - c)
        return (a, b, b, a)
    return _MAT2_H


def _prep_vec2(op: LMOp) -> Tuple[complex, complex]:
    c = _exp_ipi(op.phase.offset)
    if op.kind == "PZ":
        return (0.5 * (1.0 + c), 0.5 * (1.0 - c))
    return (complex(_INV_SQRT2), _INV_SQRT2 * c)


def _snap_pi(rad: float) -> Fraction:
    return snap_angle_to_fraction(rad, max_denom=1_000_000_000_000, tol=1e-13) % 2


def _euler_zxz_ops(
    wire: str, u: Tuple[complex, complex, complex, complex]
) -> Optional[Tuple[List[LMOp], Fraction]]:
    """Exact Z(c); X(b); Z(a) + global phase g decomposition of 2x2 unitary u, verified < 1e-11."""
    u00, u01, u10, u11 = u
    r00 = abs(u00)
    r01 = abs(u01)
    ops_out: List[LMOp] = []
    if r01 < 1e-12:
        g = _snap_pi(cmath.phase(u00))
        a = _snap_pi(cmath.phase(u11) - cmath.phase(u00))
        if a != 0:
            ops_out.append(LMOp(kind="Z", wire=wire, phase=AffinePhase(a)))
    elif r00 < 1e-12:
        g = _snap_pi(cmath.phase(u01))
        a = _snap_pi(cmath.phase(u10) - cmath.phase(u01))
        ops_out.append(LMOp(kind="X", wire=wire, phase=AffinePhase(_ONE)))
        if a != 0:
            ops_out.append(LMOp(kind="Z", wire=wire, phase=AffinePhase(a)))
    else:
        b = _snap_pi(2.0 * math.atan2(abs(u01), r00))
        ph00 = cmath.phase(u00)
        g = _snap_pi(ph00 - 0.5 * math.pi * float(b))
        c = _snap_pi(cmath.phase(u01) - ph00 + 0.5 * math.pi)
        a = _snap_pi(cmath.phase(u10) - ph00 + 0.5 * math.pi)
        if c != 0:
            ops_out.append(LMOp(kind="Z", wire=wire, phase=AffinePhase(c)))
        if b != 0:
            ops_out.append(LMOp(kind="X", wire=wire, phase=AffinePhase(b)))
        if a != 0:
            ops_out.append(LMOp(kind="Z", wire=wire, phase=AffinePhase(a)))
    rec = _MAT2_ID
    for sop in ops_out:
        rec = _mm2(_op_mat2(sop), rec)
    gp = _exp_ipi(g)
    if max(abs(gp * rec[k] - u[k]) for k in range(4)) > 1e-11:
        return None
    return ops_out, g


def _euler_xzx_angles(
    u: Tuple[complex, complex, complex, complex]
) -> Optional[Tuple[Fraction, Fraction, Fraction, Fraction]]:
    """Exact (c, b, a, g) for circuit order X(c); Z(b); X(a) (+ global phase g) == u, verified < 1e-11."""
    uh = _mm2(_MAT2_H, _mm2(u, _MAT2_H))
    u00, u01, u10, u11 = uh
    r00 = abs(u00)
    r01 = abs(u01)
    if r01 < 1e-12:
        g = _snap_pi(cmath.phase(u00))
        a = _snap_pi(cmath.phase(u11) - cmath.phase(u00))
        c = Fraction(0)
        b = Fraction(0)
    elif r00 < 1e-12:
        g = _snap_pi(cmath.phase(u01))
        a = _snap_pi(cmath.phase(u10) - cmath.phase(u01))
        c = Fraction(0)
        b = _ONE
    else:
        b = _snap_pi(2.0 * math.atan2(r01, r00))
        ph00 = cmath.phase(u00)
        g = _snap_pi(ph00 - 0.5 * math.pi * float(b))
        c = _snap_pi(cmath.phase(u01) - ph00 + 0.5 * math.pi)
        a = _snap_pi(cmath.phase(u10) - ph00 + 0.5 * math.pi)
    rec = _MAT2_ID
    if c != 0:
        rec = _mm2(_mat2_x(c), rec)
    if b != 0:
        rec = _mm2(_mat2_z(b), rec)
    if a != 0:
        rec = _mm2(_mat2_x(a), rec)
    gp = _exp_ipi(g)
    if max(abs(gp * rec[k] - u[k]) for k in range(4)) > 1e-11:
        return None
    return c, b, a, g


def _euler_xzx_ops(
    wire: str, u: Tuple[complex, complex, complex, complex]
) -> Optional[Tuple[List[LMOp], Fraction]]:
    """Exact X(c); Z(b); X(a) + global phase g decomposition of 2x2 unitary u, verified < 1e-11."""
    res = _euler_xzx_angles(u)
    if res is None:
        return None
    c, b, a, g = res
    ops_out: List[LMOp] = []
    if c != 0:
        ops_out.append(LMOp(kind="X", wire=wire, phase=AffinePhase(c)))
    if b != 0:
        ops_out.append(LMOp(kind="Z", wire=wire, phase=AffinePhase(b)))
    if a != 0:
        ops_out.append(LMOp(kind="X", wire=wire, phase=AffinePhase(a)))
    return ops_out, g


def _best_euler_1q_ops(
    wire: str, u: Tuple[complex, complex, complex, complex]
) -> Optional[Tuple[List[LMOp], Fraction]]:
    """Pick minimal-(non_clifford, gate_count) exact decomposition among H, ZXZ, and XZX."""
    # Fast exact single-Hadamard check (prevents expanding H into 3 Clifford gates)
    if abs(abs(u[0]) - _INV_SQRT2) < 1e-11 and abs(abs(u[1]) - _INV_SQRT2) < 1e-11:
        gh = _snap_pi(cmath.phase(u[0]))
        gph = _exp_ipi(gh)
        if max(abs(gph * _MAT2_H[k] - u[k]) for k in range(4)) < 1e-11:
            return [LMOp(kind="H", wire=wire)], gh
    cands: List[Tuple[List[LMOp], Fraction]] = []
    e1 = _euler_zxz_ops(wire, u)
    if e1 is not None:
        cands.append(e1)
    e2 = _euler_xzx_ops(wire, u)
    if e2 is not None:
        cands.append(e2)
    if not cands:
        return None
    return min(
        cands,
        key=lambda item: (
            sum(1 for op in item[0] if not op.phase.is_clifford()),
            len(item[0]),
        ),
    )


def _prep_state_ops(
    wire: str, v: Tuple[complex, complex]
) -> Optional[Tuple[LMOp, List[LMOp], Fraction]]:
    """Exact minimal (prep_op, post_1q_ops, global_phase) for 2-vector v, verified < 1e-11."""
    v0, v1 = v
    r0, r1 = abs(v0), abs(v1)
    post: List[LMOp] = []
    if r1 < 1e-12:
        prep_op = LMOp(kind="PZ", wire=wire, phase=_ZERO_PHASE)
        g = _snap_pi(cmath.phase(v0))
    elif r0 < 1e-12:
        prep_op = LMOp(kind="PZ", wire=wire, phase=AffinePhase(_ONE))
        g = _snap_pi(cmath.phase(v1))
    elif abs(r0 - r1) < 1e-12:
        g = _snap_pi(cmath.phase(v0))
        p = _snap_pi(cmath.phase(v1) - cmath.phase(v0))
        prep_op = LMOp(kind="PX", wire=wire, phase=AffinePhase(p))
    else:
        b = _snap_pi(2.0 * math.atan2(r1, r0))
        ph0 = cmath.phase(v0)
        g = _snap_pi(ph0 - 0.5 * math.pi * float(b))
        a = _snap_pi(cmath.phase(v1) - ph0 + 0.5 * math.pi)
        prep_op = LMOp(kind="PZ", wire=wire, phase=AffinePhase(b))
        if a != 0:
            post.append(LMOp(kind="Z", wire=wire, phase=AffinePhase(a)))
    rv = _prep_vec2(prep_op)
    for sop in post:
        rv = _mv2(_op_mat2(sop), rv)
    gp = _exp_ipi(g)
    if max(abs(gp * rv[0] - v0), abs(gp * rv[1] - v1)) > 1e-11:
        return None
    return prep_op, post, g


def _bell_gadget_color_change_pass(
    ops_in: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], bool]:
    """O(|ops|) exact ZX_perp + hybrid Bell-basis XX-gadget color change:

        H(a); H(b); CX(a, b); Z(b, q); CX(a, b); H(a); H(b)
            === CX(a, b); X(a, q); CX(a, b)   (exact, global phase = 1)

    Also aligns CX orientation with an adjacent CX(b, a) when present so adjacent
    ZZ + XX commuting Pauli gadgets immediately cancel 2 CNOTs and 4 H gates!
    """
    n = len(ops_in)
    if n < 7:
        return list(ops_in), False

    ops: List[Optional[LMOp]] = list(ops_in)
    wire_ops, pos_in_wire = _build_wire_lists(ops_in)
    changed = False

    for i in range(n):
        op = ops[i]
        if op is None or op.kind != "CX" or op.cond is not None:
            continue
        a, b = op.wire, op.other
        pa = pos_in_wire[(i, a)]
        pb = pos_in_wire[(i, b)]

        ha1, _ = _prev_active_on_wire(ops, wire_ops, a, pa)
        hb1, _ = _prev_active_on_wire(ops, wire_ops, b, pb)
        if ha1 < 0 or hb1 < 0:
            continue
        oa1 = ops[ha1]
        ob1 = ops[hb1]
        if oa1 is None or ob1 is None or oa1.kind != "H" or ob1.kind != "H" or oa1.cond is not None or ob1.cond is not None:
            continue

        nxt_a, nxt_a_pos = _next_active_on_wire(ops, wire_ops, a, pa)
        z_idx, z_pos = _next_active_on_wire(ops, wire_ops, b, pb)
        if nxt_a < 0 or z_idx < 0:
            continue
        z_op = ops[z_idx]
        if z_op is None or z_op.kind != "Z" or z_op.cond is not None:
            continue
        cx2_b, cx2_b_pos = _next_active_on_wire(ops, wire_ops, b, z_pos)
        if cx2_b != nxt_a:
            continue
        cx2 = ops[nxt_a]
        if cx2 is None or cx2.kind != "CX" or cx2.cond is not None or cx2.wire != a or cx2.other != b:
            continue

        ha2, _ = _next_active_on_wire(ops, wire_ops, a, nxt_a_pos)
        hb2, _ = _next_active_on_wire(ops, wire_ops, b, cx2_b_pos)
        if ha2 < 0 or hb2 < 0:
            continue
        oa2 = ops[ha2]
        ob2 = ops[hb2]
        if oa2 is None or ob2 is None or oa2.kind != "H" or ob2.kind != "H" or oa2.cond is not None or ob2.cond is not None:
            continue

        # Check if adjacent CX on (a, b) before ha1/hb1 or after ha2/hb2 has reversed direction CX(b, a)
        use_rev = False
        prev_a_before, _ = _prev_active_on_wire(ops, wire_ops, a, pos_in_wire[(ha1, a)])
        prev_b_before, _ = _prev_active_on_wire(ops, wire_ops, b, pos_in_wire[(hb1, b)])
        if prev_a_before >= 0 and prev_a_before == prev_b_before:
            pb_op = ops[prev_a_before]
            if pb_op is not None and pb_op.kind == "CX" and pb_op.cond is None and pb_op.wire == b and pb_op.other == a:
                use_rev = True
        if not use_rev:
            nxt_a_after, _ = _next_active_on_wire(ops, wire_ops, a, pos_in_wire[(ha2, a)])
            nxt_b_after, _ = _next_active_on_wire(ops, wire_ops, b, pos_in_wire[(hb2, b)])
            if nxt_a_after >= 0 and nxt_a_after == nxt_b_after:
                na_op = ops[nxt_a_after]
                if na_op is not None and na_op.kind == "CX" and na_op.cond is None and na_op.wire == b and na_op.other == a:
                    use_rev = True

        ops[ha1] = None
        ops[hb1] = None
        ops[ha2] = None
        ops[hb2] = None
        if use_rev:
            ops[i] = LMOp(kind="CX", wire=b, other=a)
            ops[z_idx] = LMOp(kind="X", wire=b, phase=z_op.phase)
            ops[nxt_a] = LMOp(kind="CX", wire=b, other=a)
        else:
            ops[z_idx] = LMOp(kind="X", wire=a, phase=z_op.phase)
        changed = True
        _record(trace, "bell_xx_gadget_color_change", a=a, b=b)

    if not changed:
        return list(ops_in), False
    return [op for op in ops if op is not None], True


def _ry_canonical_euler_flip_pass(
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """ZX_perp + hybrid Ry-canonical Euler flip & Pauli-sweep around CX(*, t) targets in O(|ops|).

    Converts Z-outer Ry/U Euler triples adjacent to CX(*, w) targets into X-outer
    triples (`Z(3/2) X(p) Z(1/2) <-> X(1/2) Z(p) X(3/2)` and `PZ(p) Z(1/2) <->
    PZ(1/2) Z(p) X(3/2)`), and sweeps Pauli Z(1)/X(1) blockers past X(+-1/2)/Z(a)
    so adjacent X(+-1/2) gates commute across CX(*, w) and annihilate, exposing
    pure {CX(*, w), Z(w, a)} diagonal phase-polynomial blocks.
    """
    n = len(ops_in)
    if n < 2:
        return list(ops_in), scalar, False

    wire_ops, pos_in_wire = _build_wire_lists(ops_in)
    # replacements[idx] = list of replacement LMOps; None means keep ops_in[idx]
    repl: Dict[int, List[LMOp]] = {}
    consumed: Set[int] = set()
    changed = False

    def _is_cx_target(op: LMOp, w: str) -> bool:
        return op.kind == "CX" and op.other == w and op.cond is None

    def _is_const_z(op: LMOp) -> bool:
        return op.kind == "Z" and op.cond is None and op.phase.is_const()

    def _is_const_x(op: LMOp) -> bool:
        return op.kind == "X" and op.cond is None and op.phase.is_const()

    for w, lst in wire_ops.items():
        m = len(lst)
        if m < 2:
            continue
        # Quick filter: only analyze wires that serve as target of at least one CX
        has_cx_targ = False
        for idx in lst:
            if _is_cx_target(ops_in[idx], w):
                has_cx_targ = True
                break
        if not has_cx_targ:
            continue

        k = 0
        while k < m:
            i0 = lst[k]
            if i0 in consumed:
                k += 1
                continue
            o0 = ops_in[i0]

            # Pattern 1: PZ(w, p); Z(w, 1/2 or 3/2) immediately before CX(*, w)
            # (with p non-Clifford; Clifford p already folded in _boundary_forward_pass)
            if (
                o0.kind == "PZ"
                and o0.phase.is_const()
                and not o0.phase.is_clifford()
                and k + 2 < m
            ):
                i1 = lst[k + 1]
                i2 = lst[k + 2]
                if i1 not in consumed and i2 not in consumed:
                    o1 = ops_in[i1]
                    o2 = ops_in[i2]
                    if _is_const_z(o1) and o1.phase.offset in (_HALF, _THREE_HALVES) and _is_cx_target(o2, w):
                        p = o0.phase.offset
                        if o1.phase.offset == _HALF:
                            # PZ(p); Z(1/2) = PZ(1/2); Z(p); X(3/2)  (exact, scalar = 1)
                            repl[i0] = [LMOp(kind="PZ", wire=w, phase=AffinePhase(_HALF))]
                            repl[i1] = [
                                LMOp(kind="Z", wire=w, phase=AffinePhase(p)),
                                LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                            ]
                        else:
                            # PZ(p); Z(3/2) = PZ(3/2); Z(p); X(1/2)  (exact, scalar = 1)
                            repl[i0] = [LMOp(kind="PZ", wire=w, phase=AffinePhase(_THREE_HALVES))]
                            repl[i1] = [
                                LMOp(kind="Z", wire=w, phase=AffinePhase(p)),
                                LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                            ]
                        consumed.add(i0)
                        consumed.add(i1)
                        changed = True
                        _record(trace, "ry_euler_flip_pz", wire=w)
                        k += 2
                        continue

            # Pattern 2: Z(a); X(p); Z(b) with a, b in {1/2, 3/2}, adjacent to CX(*, w)
            if _is_const_z(o0) and o0.phase.offset in (_HALF, _THREE_HALVES) and k + 2 < m:
                i1 = lst[k + 1]
                i2 = lst[k + 2]
                if i1 not in consumed and i2 not in consumed:
                    o1 = ops_in[i1]
                    o2 = ops_in[i2]
                    if (
                        _is_const_x(o1)
                        and _is_const_z(o2)
                        and o2.phase.offset in (_HALF, _THREE_HALVES)
                    ):
                        prev_is_cx = k > 0 and _is_cx_target(ops_in[lst[k - 1]], w)
                        next_is_cx = (k + 3 < m) and _is_cx_target(ops_in[lst[k + 3]], w)
                        if prev_is_cx or next_is_cx:
                            a_off = o0.phase.offset
                            p_off = o1.phase.offset
                            b_off = o2.phase.offset
                            if a_off == _THREE_HALVES and b_off == _HALF:
                                # Z(3/2); X(p); Z(1/2) = X(1/2); Z(p); X(3/2)
                                seq = [
                                    LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                                    LMOp(kind="Z", wire=w, phase=AffinePhase(p_off)),
                                    LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                                ]
                            elif a_off == _HALF and b_off == _THREE_HALVES:
                                # Z(1/2); X(p); Z(3/2) = X(3/2); Z(p); X(1/2)
                                seq = [
                                    LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                                    LMOp(kind="Z", wire=w, phase=AffinePhase(p_off)),
                                    LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                                ]
                            elif a_off == _HALF and b_off == _HALF:
                                # Z(1/2); X(p); Z(1/2): put X on side adjacent to CX
                                if prev_is_cx:
                                    # Z(1/2); X(p); Z(3/2); Z(1) = X(3/2); Z(p); X(1/2); Z(1)
                                    seq = [
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(p_off)),
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(_ONE)),
                                    ]
                                else:
                                    # Z(1); Z(3/2); X(p); Z(1/2) = Z(1); X(1/2); Z(p); X(3/2)
                                    seq = [
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(_ONE)),
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(p_off)),
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                                    ]
                            else:  # a_off == _THREE_HALVES and b_off == _THREE_HALVES
                                if prev_is_cx:
                                    # Z(3/2); X(p); Z(1/2); Z(1) = X(1/2); Z(p); X(3/2); Z(1)
                                    seq = [
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(p_off)),
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(_ONE)),
                                    ]
                                else:
                                    # Z(1); Z(1/2); X(p); Z(3/2) = Z(1); X(3/2); Z(p); X(1/2)
                                    seq = [
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(_ONE)),
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                                        LMOp(kind="Z", wire=w, phase=AffinePhase(p_off)),
                                        LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                                    ]
                            repl[i0] = seq
                            repl[i1] = []
                            repl[i2] = []
                            consumed.add(i0)
                            consumed.add(i1)
                            consumed.add(i2)
                            changed = True
                            _record(trace, "ry_euler_flip_zxz", wire=w)
                            k += 3
                            continue

            # Pattern 3: Pauli Z(1) immediately before X(+-1/2) when preceded by CX(*, w)
            # Push Z(1) right past X(+-1/2): Z(1); X(k/2) = X(-k/2); Z(1) (+ scalar k/2)
            # Only fires when preceded by CX(*, w) (so X(-k/2) can commute across CX!)
            if (
                _is_const_z(o0)
                and o0.phase.offset == 1
                and k > 0
                and _is_cx_target(ops_in[lst[k - 1]], w)
                and k + 1 < m
            ):
                i1 = lst[k + 1]
                if i1 not in consumed:
                    o1 = ops_in[i1]
                    if _is_const_x(o1) and o1.phase.offset in (_HALF, _THREE_HALVES):
                        x_off = o1.phase.offset
                        repl[i0] = [
                            LMOp(kind="X", wire=w, phase=AffinePhase((-x_off) % 2)),
                            LMOp(kind="Z", wire=w, phase=AffinePhase(_ONE)),
                        ]
                        repl[i1] = []
                        scalar = scalar.add_phase(x_off)
                        consumed.add(i0)
                        consumed.add(i1)
                        changed = True
                        _record(trace, "sweep_z1_right_past_x_half", wire=w)
                        k += 2
                        continue

            # Pattern 4: X(+-1/2); Z(1) when Z(1) is followed by CX(*, w) OR preceded by Z(a)
            # Push Z(1) left past X(+-1/2): X(k/2); Z(1) = Z(1); X(-k/2) (+ scalar k/2)
            if _is_const_x(o0) and o0.phase.offset in (_HALF, _THREE_HALVES) and k + 1 < m:
                i1 = lst[k + 1]
                if i1 not in consumed:
                    o1 = ops_in[i1]
                    if _is_const_z(o1) and o1.phase.offset == 1:
                        prev_is_z = k > 0 and _is_const_z(ops_in[lst[k - 1]])
                        next_is_cx = (k + 2 < m) and _is_cx_target(ops_in[lst[k + 2]], w)
                        if prev_is_z or next_is_cx:
                            x_off = o0.phase.offset
                            repl[i0] = [
                                LMOp(kind="Z", wire=w, phase=AffinePhase(_ONE)),
                                LMOp(kind="X", wire=w, phase=AffinePhase((-x_off) % 2)),
                            ]
                            repl[i1] = []
                            scalar = scalar.add_phase(x_off)
                            consumed.add(i0)
                            consumed.add(i1)
                            changed = True
                            _record(trace, "sweep_z1_left_past_x_half", wire=w)
                            k += 2
                            continue

            # Pattern 5: X(1) before Z(a) inside a CX(*, w) multiplexer -> push X(1) right past Z(a)
            # ONLY if an X(w, *) follows (across Z and CX(*, w)) so X(1) strictly merges and terminates!
            if _is_const_x(o0) and o0.phase.offset == 1 and k + 1 < m:
                i1 = lst[k + 1]
                if i1 not in consumed:
                    o1 = ops_in[i1]
                    if _is_const_z(o1):
                        # Bounded lookahead along wire w across Z and CX(*, w) for another X
                        found_x = False
                        look = k + 2
                        limit = min(m, k + 12)
                        while look < limit:
                            ol = ops_in[lst[look]]
                            if _is_const_z(ol) or _is_cx_target(ol, w):
                                look += 1
                                continue
                            if _is_const_x(ol):
                                found_x = True
                            break
                        if found_x:
                            z_off = o1.phase.offset
                            repl[i0] = [
                                LMOp(kind="Z", wire=w, phase=AffinePhase((-z_off) % 2)),
                                LMOp(kind="X", wire=w, phase=AffinePhase(_ONE)),
                            ]
                            repl[i1] = []
                            scalar = scalar.add_phase(z_off)
                            consumed.add(i0)
                            consumed.add(i1)
                            changed = True
                            _record(trace, "sweep_x1_right_past_z", wire=w)
                            k += 2
                            continue

            # Pattern 6: PX(w, 1/2 or 3/2) followed by CX(*, w) chain then X(w, +-1/2 or 1)
            # Convert PX(1/2) -> PZ(0); X(3/2) (+ scalar 1/4) or PX(3/2) -> PZ(0); X(1/2) (+ scalar 7/4)
            # so X commutes right through CX(*, w) and merges/cancels with trailing X!
            if o0.kind == "PX" and o0.phase.is_const() and o0.phase.offset in (_HALF, _THREE_HALVES) and k + 1 < m:
                # Check if followed by >=1 CX(*, w) then a const X(w, *)
                look = k + 1
                seen_cx = False
                found_x = False
                limit = min(m, k + 12)
                while look < limit:
                    ol = ops_in[lst[look]]
                    if _is_cx_target(ol, w):
                        seen_cx = True
                        look += 1
                        continue
                    if seen_cx and _is_const_x(ol):
                        found_x = True
                    break
                if found_x:
                    if o0.phase.offset == _HALF:
                        repl[i0] = [
                            LMOp(kind="PZ", wire=w, phase=_ZERO_PHASE),
                            LMOp(kind="X", wire=w, phase=AffinePhase(_THREE_HALVES)),
                        ]
                        scalar = scalar.add_phase(_QUARTER)
                    else:
                        repl[i0] = [
                            LMOp(kind="PZ", wire=w, phase=_ZERO_PHASE),
                            LMOp(kind="X", wire=w, phase=AffinePhase(_HALF)),
                        ]
                        scalar = scalar.add_phase(_SEVEN_QUARTERS)
                    consumed.add(i0)
                    changed = True
                    _record(trace, "px_half_to_pz0_x_cancel", wire=w)
                    k += 1
                    continue

            k += 1

    if not changed:
        return list(ops_in), scalar, False

    out_ops: List[LMOp] = []
    for idx, op in enumerate(ops_in):
        if idx in repl:
            out_ops.extend(repl[idx])
        else:
            out_ops.append(op)
    return out_ops, scalar, True


def _general_xzx_mux_align_pass(
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """O(|ops|) General ZX_perp + hybrid X-Z-X Euler Commutation Sweep across CX(*, t) multiplexers.

    For every maximal run of `{uncond const 1Q on t, uncond CX(*, t)}` with >= 2 CXs
    (optionally preceded by a pure constant PZ/PX prep on t), pushes outgoing X(a) factors
    from X-Z-X Euler decompositions right across every CX(*, t) target:
      1. Recognizes arbitrary Z(a); X(1/2); Z(b); X(1/2); Z(c) / H-Z-H / Ry gauges and
         collapses aligned multiplexers completely to pure `{CX(*, t), Z(t, *)}` blocks.
      2. Even on general SU(2) UCGate multiplexers, collapses 5-gate (3 non-Clifford)
         interior segments into at most 2-gate `X(c); Z(b)` segments with < 1e-11 exactness.
    """
    n = len(ops_in)
    if n < 3:
        return list(ops_in), scalar, False

    wire_ops, _ = _build_wire_lists(ops_in, need_pos=False)
    repl: Dict[int, List[LMOp]] = {}
    pre_cx: Dict[int, List[LMOp]] = {}
    post_cx: Dict[int, List[LMOp]] = {}
    changed = False

    def _is_const_1q(op: LMOp, w: str) -> bool:
        return op.wire == w and op.kind in ("Z", "X", "H") and op.cond is None and op.phase.is_const()

    def _is_cx_targ(op: LMOp, w: str) -> bool:
        return op.kind == "CX" and op.other == w and op.cond is None

    def _nc_count(op_list: Sequence[LMOp]) -> int:
        cnt = 0
        for o in op_list:
            if o.kind in ("Z", "X", "PZ", "PX") and not o.phase.is_clifford():
                cnt += 1
        return cnt

    for w, lst in wire_ops.items():
        m_len = len(lst)
        if m_len < 3:
            continue
        # Quick check: at least 2 CX(*, w)
        cx_total_w = 0
        for idx in lst:
            if _is_cx_targ(ops_in[idx], w):
                cx_total_w += 1
                if cx_total_w >= 2:
                    break
        if cx_total_w < 2:
            continue

        k = 0
        while k < m_len:
            prep_idx: Optional[int] = None
            prep_op: Optional[LMOp] = None
            o_start = ops_in[lst[k]]
            run_start = k
            if o_start.kind in ("PZ", "PX") and o_start.wire == w and o_start.phase.is_const():
                prep_idx = lst[k]
                prep_op = o_start
                run_start = k + 1

            # Scan maximal contiguous run of {const 1Q on w, uncond CX(*, w)}
            cx_idxs: List[int] = []
            seg_idxs: List[List[int]] = [[]]
            pos = run_start
            while pos < m_len:
                idx = lst[pos]
                op = ops_in[idx]
                if _is_cx_targ(op, w):
                    cx_idxs.append(idx)
                    seg_idxs.append([])
                    pos += 1
                elif _is_const_1q(op, w):
                    seg_idxs[-1].append(idx)
                    pos += 1
                else:
                    break

            k = pos if pos > k else (k + 1)
            num_cx = len(cx_idxs)
            if num_cx < 2:
                continue

            # Compute original stats on this run
            orig_interior_has_non_z = False
            orig_1q = 0
            orig_nc = (1 if (prep_op is not None and not prep_op.phase.is_clifford()) else 0)
            for si, s_list in enumerate(seg_idxs):
                orig_1q += len(s_list)
                for oi in s_list:
                    oo = ops_in[oi]
                    if oo.kind in ("Z", "X") and not oo.phase.is_clifford():
                        orig_nc += 1
                    if 1 <= si <= num_cx - 1 and oo.kind != "Z":
                        orig_interior_has_non_z = True

            # Skip if already minimal pure-{Z} interior with <= 1 gate on boundaries
            if (
                not orig_interior_has_non_z
                and len(seg_idxs[0]) <= 1
                and len(seg_idxs[-1]) <= 1
                and all(len(s) <= 1 for s in seg_idxs[1:-1])
            ):
                continue

            # Skip runs where no interior segment has len(seg) >= 2 or an X(alpha != 1)
            # rotation (a lone Clifford H or X(1) between CXs can never simplify via X push).
            has_actionable_interior = False
            for si in range(1, num_cx):
                s_list = seg_idxs[si]
                if len(s_list) >= 2:
                    has_actionable_interior = True
                    break
                if len(s_list) == 1:
                    oo = ops_in[s_list[0]]
                    if oo.kind == "X" and oo.phase.offset != _ONE:
                        has_actionable_interior = True
                        break
            if not has_actionable_interior:
                continue

            # Compute exact 2x2 matrices of all segments
            seg_mats: List[Tuple[complex, complex, complex, complex]] = []
            for s_list in seg_idxs:
                mat = _MAT2_ID
                for oi in s_list:
                    mat = _mm2(_op_mat2(ops_in[oi]), mat)
                seg_mats.append(mat)

            # Build candidate initial X pushes (init_x in Fraction mod 2)
            init_cands: List[Fraction] = [Fraction(0)]
            pure_x_accum = Fraction(0)
            for j in range(1, num_cx):
                ang = _euler_xzx_angles(seg_mats[j])
                if ang is None:
                    break
                c_j, b_j, a_j, _ = ang
                if b_j == 0:
                    pure_x_accum = (pure_x_accum + a_j) % 2
                    continue
                cand1 = (-c_j - pure_x_accum) % 2
                cand2 = (cand1 + _ONE) % 2
                for cc in (cand1, cand2):
                    if cc not in init_cands:
                        init_cands.append(cc)
                break

            best_sol: Optional[
                Tuple[
                    Tuple[int, int, int],
                    Optional[LMOp],
                    List[List[LMOp]],
                    Fraction,
                    bool,
                    int,
                    int,
                ]
            ] = None

            for init_x in init_cands:
                ok_cand = True
                tot_gp = Fraction(0)
                new_segs: List[List[LMOp]] = []
                new_prep: Optional[LMOp] = None

                # Left boundary (seg 0 + optional prep)
                if prep_op is not None:
                    v_old = _mv2(seg_mats[0], _prep_vec2(prep_op))
                    v_new = _mv2(_mat2_x((-init_x) % 2), v_old)
                    pr = _prep_state_ops(w, v_new)
                    if pr is None:
                        continue
                    np_op, s0_ops, g0 = pr
                    # Verify mat_x(init_x) * (s0_ops |np_op>) * e^{i*pi*g0} == v_old
                    vr = _prep_vec2(np_op)
                    for sop in s0_ops:
                        vr = _mv2(_op_mat2(sop), vr)
                    vr = _mv2(_mat2_x(init_x), vr)
                    gp0 = _exp_ipi(g0)
                    if max(abs(gp0 * vr[0] - v_old[0]), abs(gp0 * vr[1] - v_old[1])) > 1e-11:
                        continue
                    new_prep = np_op
                    new_segs.append(s0_ops)
                    tot_gp = (tot_gp + g0) % 2
                else:
                    m_left = _mm2(_mat2_x((-init_x) % 2), seg_mats[0])
                    eu0 = _best_euler_1q_ops(w, m_left)
                    if eu0 is None:
                        continue
                    s0_ops, g0 = eu0
                    # Verify mat_x(init_x) * prod(s0_ops) * e^{i*pi*g0} == seg_mats[0]
                    rm = _MAT2_ID
                    for sop in s0_ops:
                        rm = _mm2(_op_mat2(sop), rm)
                    rm = _mm2(_mat2_x(init_x), rm)
                    gp0 = _exp_ipi(g0)
                    if max(abs(gp0 * rm[t_i] - seg_mats[0][t_i]) for t_i in range(4)) > 1e-11:
                        continue
                    new_segs.append(s0_ops)
                    tot_gp = (tot_gp + g0) % 2

                # Interior segments 1 .. num_cx - 1
                rem_x = init_x
                all_z_interior = True
                for j in range(1, num_cx):
                    m_eff = _mm2(seg_mats[j], _mat2_x(rem_x))
                    ang = _euler_xzx_angles(m_eff)
                    if ang is None:
                        ok_cand = False
                        break
                    c_j, b_j, a_j, g_j = ang
                    if b_j == 0:
                        sj_ops: List[LMOp] = []
                        next_rem = a_j
                        seg_gp = g_j
                    elif c_j == 0:
                        sj_ops = [LMOp(kind="Z", wire=w, phase=AffinePhase(b_j))]
                        next_rem = a_j
                        seg_gp = g_j
                    elif c_j == _ONE:
                        sj_ops = [LMOp(kind="Z", wire=w, phase=AffinePhase((-b_j) % 2))]
                        next_rem = (a_j + _ONE) % 2
                        seg_gp = (g_j + b_j) % 2
                    else:
                        sj_ops = [
                            LMOp(kind="X", wire=w, phase=AffinePhase(c_j)),
                            LMOp(kind="Z", wire=w, phase=AffinePhase(b_j)),
                        ]
                        next_rem = a_j
                        seg_gp = g_j
                        all_z_interior = False
                    # Exact segment verification
                    rm = _MAT2_ID
                    for sop in sj_ops:
                        rm = _mm2(_op_mat2(sop), rm)
                    rm = _mm2(_mat2_x(next_rem), rm)
                    gpj = _exp_ipi(seg_gp)
                    if max(abs(gpj * rm[t_i] - m_eff[t_i]) for t_i in range(4)) > 1e-11:
                        ok_cand = False
                        break
                    new_segs.append(sj_ops)
                    rem_x = next_rem
                    tot_gp = (tot_gp + seg_gp) % 2

                if not ok_cand:
                    continue

                # Right boundary (seg num_cx)
                m_right = _mm2(seg_mats[num_cx], _mat2_x(rem_x))
                eum = _best_euler_1q_ops(w, m_right)
                if eum is None:
                    continue
                sm_ops, gm = eum
                rm = _MAT2_ID
                for sop in sm_ops:
                    rm = _mm2(_op_mat2(sop), rm)
                gpm = _exp_ipi(gm)
                if max(abs(gpm * rm[t_i] - m_right[t_i]) for t_i in range(4)) > 1e-11:
                    continue
                new_segs.append(sm_ops)
                tot_gp = (tot_gp + gm) % 2

                # Score candidate
                new_nc = (1 if (new_prep is not None and not new_prep.phase.is_clifford()) else 0)
                new_1q = 0
                for sj in new_segs:
                    new_1q += len(sj)
                    new_nc += _nc_count(sj)
                score = (0 if all_z_interior else 1, new_nc, new_1q)
                if best_sol is None or score < best_sol[0]:
                    best_sol = (score, new_prep, new_segs, tot_gp, all_z_interior, new_nc, new_1q)

            if best_sol is None:
                continue

            _, new_prep, new_segs, tot_gp, all_z_interior, new_nc, new_1q = best_sol

            # Strict acceptance gate (no oscillation, no Clifford gate blowup!)
            accept = False
            if orig_interior_has_non_z and all_z_interior and new_nc <= orig_nc and (new_nc < orig_nc or new_1q <= orig_1q):
                accept = True
            elif (new_nc, new_1q) < (orig_nc, orig_1q):
                if orig_interior_has_non_z or all_z_interior:
                    accept = True

            if not accept:
                continue

            # Apply in-place replacements strictly on wire w
            if prep_idx is not None and new_prep is not None:
                repl[prep_idx] = [new_prep]

            # seg 0
            if seg_idxs[0]:
                repl[seg_idxs[0][0]] = list(new_segs[0])
                for oi in seg_idxs[0][1:]:
                    repl[oi] = []
            elif new_segs[0]:
                pre_cx.setdefault(cx_idxs[0], []).extend(new_segs[0])

            # interior segs 1 .. num_cx - 1
            for j in range(1, num_cx):
                if seg_idxs[j]:
                    repl[seg_idxs[j][0]] = list(new_segs[j])
                    for oi in seg_idxs[j][1:]:
                        repl[oi] = []
                elif new_segs[j]:
                    pre_cx.setdefault(cx_idxs[j], []).extend(new_segs[j])

            # trailing seg num_cx
            if seg_idxs[num_cx]:
                repl[seg_idxs[num_cx][0]] = list(new_segs[num_cx])
                for oi in seg_idxs[num_cx][1:]:
                    repl[oi] = []
            elif new_segs[num_cx]:
                post_cx.setdefault(cx_idxs[-1], []).extend(new_segs[num_cx])

            if tot_gp != 0:
                scalar = scalar.add_phase(tot_gp)
            changed = True
            _record(
                trace,
                "general_xzx_mux_align",
                wire=w,
                cx=num_cx,
                all_z=all_z_interior,
                old_nc=orig_nc,
                new_nc=new_nc,
            )

    if not changed:
        return list(ops_in), scalar, False

    out_ops2: List[LMOp] = []
    for idx, op in enumerate(ops_in):
        if idx in pre_cx:
            out_ops2.extend(pre_cx[idx])
        if idx in repl:
            out_ops2.extend(repl[idx])
        else:
            out_ops2.append(op)
        if idx in post_cx:
            out_ops2.extend(post_cx[idx])
    return out_ops2, scalar, True


class _ZEquivTracker:
    """O(1)/O(log n) ZX_perp + hybrid Stabilizer-Cone tracker for Z_w = (-1)^p and Z_a Z_b = (-1)^d."""

    __slots__ = ("z_class", "members", "x_val", "birth_order", "_next_cid", "_birth_seq")

    def __init__(self, inputs: Sequence[str]) -> None:
        # cid 0 is reserved for CONST_Z: (0, 0) => Z_w = +1 (|0>), (0, 1) => Z_w = -1 (|1>)
        self.z_class: Dict[str, Tuple[int, int]] = {}
        self.members: Dict[int, Set[str]] = {0: set()}
        self.x_val: Dict[str, Optional[int]] = {}
        self.birth_order: Dict[str, int] = {}
        self._next_cid: int = 1
        self._birth_seq: int = 0
        for w in inputs:
            self.add_fresh_unknown(w)

    def add_fresh_unknown(self, w: str) -> None:
        cid = self._next_cid
        self._next_cid += 1
        self.z_class[w] = (cid, 0)
        self.members[cid] = {w}
        self.x_val[w] = None
        self.birth_order[w] = self._birth_seq
        self._birth_seq += 1

    def set_const_z(self, w: str, val: int) -> None:
        self._detach_internal(w)
        self.z_class[w] = (0, val & 1)
        self.members[0].add(w)
        self.x_val[w] = None
        if w not in self.birth_order:
            self.birth_order[w] = self._birth_seq
            self._birth_seq += 1

    def _detach_internal(self, w: str) -> None:
        old = self.z_class.get(w)
        if old is not None:
            old_cid = old[0]
            s = self.members.get(old_cid)
            if s is not None:
                s.discard(w)
                if old_cid != 0 and not s:
                    del self.members[old_cid]

    def detach(self, w: str) -> None:
        self._detach_internal(w)
        cid = self._next_cid
        self._next_cid += 1
        self.z_class[w] = (cid, 0)
        self.members[cid] = {w}

    def remove_wire(self, w: str) -> None:
        self._detach_internal(w)
        self.z_class.pop(w, None)
        self.x_val.pop(w, None)

    def flip_z_parity(self, w: str) -> None:
        cid, par = self.z_class[w]
        self.z_class[w] = (cid, par ^ 1)

    def copy_z_class(self, src: str, dst: str, parity_offset: int) -> None:
        """Set Z_dst = (-1)^parity_offset * Z_src."""
        src_cid, src_par = self.z_class[src]
        self._detach_internal(dst)
        self.z_class[dst] = (src_cid, src_par ^ (parity_offset & 1))
        self.members[src_cid].add(dst)

    def get_z(self, w: str) -> Tuple[int, int]:
        return self.z_class[w]


def _stabilizer_and_phase_poly_pass(
    circ: LinearMapCircuit,
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """O(|ops|) Z-equivalence stabilizer propagation + non-unitary phase-gadget fusion & synthesis.

    1. Tracks Z_w = +-1, X_w = +-1, and Z_a Z_b = +-1 across the entire circuit.
    2. Eliminates redundant Z/CZ/CX on stabilizer states & pair-equal wires (including
       CX(a, |0>_b); Z(b, theta); CX(a, b) -> Z(a, theta) + |0>_b).
    3. Identifies maximal single-target {CX(*, t), Z(t, a)} multiplexer blocks (optionally
       seeded by PX(t, alpha)) and resynthesizes them with minimal CNOTs using exact
       Z-class parity equivalence + Gray-code/nearest-neighbor ordering!
    4. Identifies general multi-wire {CX, Z} blocks and fuses identical-parity Z(p, a)
       rotations (dropping deterministic-0 parities and absorbing deterministic-1 parities).
    """
    n = len(ops_in)
    if n == 0:
        return [], scalar, False

    tracker = _ZEquivTracker(circ.inputs)
    wire_ops, pos_in_wire = _build_wire_lists(ops_in)

    out_ops: List[LMOp] = []
    changed = False
    i = 0
    diag_fusion_skip_until = 0
    mux_skip_until = 0

    def _is_const_z(op: LMOp) -> bool:
        return op.kind == "Z" and op.cond is None and op.phase.is_const()

    def _is_const_x1(op: LMOp) -> bool:
        return op.kind == "X" and op.cond is None and op.phase.is_const() and op.phase.offset == 1

    def _is_uncond_cx(op: LMOp) -> bool:
        return op.kind == "CX" and op.cond is None

    def _try_single_zclass_ctrl1q(start_idx: int) -> Tuple[int, bool]:
        """O(|block|) exact collapse of a target wire controlled by ONE single Z-class cid != 0.

        Handles arbitrary 1Q Euler gauges (e.g. Qiskit StatePreparation GHZ6+ multiplexers)
        where all controls share Z-class `cid`: evaluates exact 2x2 matrices V0, V1 for
        v_cid in {0, 1} and collapses up to 31+ CNOTs to 0 or 1 CNOT with < 1e-12 verified error!
        """
        nonlocal scalar, changed
        if start_idx + 1 >= n:
            return start_idx, False
        first = ops_in[start_idx]
        if first.cond is not None:
            return start_idx, False
        fk = first.kind
        if fk == "CX":
            targ = first.other
            nxt = ops_in[start_idx + 1]
            if nxt.cond is not None or (
                nxt.wire != targ and nxt.other != targ and not (nxt.kind == "Z" and nxt.wire == first.wire)
            ):
                return start_idx, False
        elif fk == "CZ":
            # Pick the wire whose partner's Z-class is non-zero; check both endpoints
            nxt = ops_in[start_idx + 1]
            if nxt.cond is not None:
                return start_idx, False
            targ = ""
            for t_cand, c_cand in ((first.other, first.wire), (first.wire, first.other)):
                if tracker.get_z(c_cand)[0] == 0:
                    continue
                if nxt.kind == "CX":
                    if nxt.other == t_cand:
                        targ = t_cand
                        break
                elif (
                    nxt.wire == t_cand
                    or nxt.other == t_cand
                    or (nxt.kind == "Z" and nxt.wire == c_cand)
                ):
                    targ = t_cand
                    break
            if not targ:
                return start_idx, False
        elif fk in ("Z", "X", "H") and first.phase.is_const():
            targ = first.wire
            nxt = ops_in[start_idx + 1]
            if nxt.cond is not None or (nxt.wire != targ and nxt.other != targ):
                return start_idx, False
        else:
            return start_idx, False

        # Scan contiguous ops touching `targ` (uncond const 1Q on targ, uncond CX(*, targ),
        # uncond CZ(*, targ)) plus commuting const Z on controls in the same Z-class!
        end_idx = start_idx
        shared_cid = -1
        rep_ctrl = ""
        rep_par = 0
        twoq_count = 0
        block_ops: List[LMOp] = []
        ctrl_z_ops: List[LMOp] = []
        ctrl_seen: Set[str] = set()

        while end_idx < n:
            op = ops_in[end_idx]
            if op.cond is not None:
                break
            k = op.kind
            if k in ("Z", "X", "H") and op.wire == targ and op.phase.is_const():
                block_ops.append(op)
                end_idx += 1
            elif k == "CX" and op.other == targ:
                cw = op.wire
                cid, cpar = tracker.get_z(cw)
                if cid == 0:
                    break
                if shared_cid == -1:
                    shared_cid = cid
                    rep_ctrl = cw
                    rep_par = cpar
                elif cid != shared_cid:
                    break
                ctrl_seen.add(cw)
                twoq_count += 1
                block_ops.append(op)
                end_idx += 1
            elif k == "CZ" and (op.wire == targ or op.other == targ):
                cw = op.other if op.wire == targ else op.wire
                cid, cpar = tracker.get_z(cw)
                if cid == 0:
                    break
                if shared_cid == -1:
                    shared_cid = cid
                    rep_ctrl = cw
                    rep_par = cpar
                elif cid != shared_cid:
                    break
                ctrl_seen.add(cw)
                twoq_count += 1
                block_ops.append(op)
                end_idx += 1
            elif k == "Z" and op.phase.is_const() and op.wire in ctrl_seen:
                ctrl_z_ops.append(op)
                end_idx += 1
            else:
                break

        if twoq_count < 2 or shared_cid <= 0:
            return start_idx, False

        # Check if `targ` immediately follows a pure const PZ/PX prep in out_ops
        prep_pos = -1
        prep_op_orig: Optional[LMOp] = None
        for back in range(len(out_ops) - 1, max(-1, len(out_ops) - 16), -1):
            bo = out_ops[back]
            if bo.wire == targ or bo.other == targ:
                if bo.kind in ("PZ", "PX") and bo.wire == targ and bo.phase.is_const():
                    prep_pos = back
                    prep_op_orig = bo
                break

        # Evaluate exact 2x2 matrices V0 (for x_rep = 0) and V1 (for x_rep = 1)
        m_id = (1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j)
        m_x = (0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 0.0j)
        m_z = (1.0 + 0.0j, 0.0j, 0.0j, -1.0 + 0.0j)
        v0 = m_id
        v1 = m_id
        for op in block_ops:
            k = op.kind
            if k in ("Z", "X", "H"):
                gm = _op_mat2(op)
                v0 = _mm2(gm, v0)
                v1 = _mm2(gm, v1)
            elif k == "CX":
                _, cpar = tracker.get_z(op.wire)
                eff_par = cpar ^ rep_par  # value of op.wire when x_rep == 0
                if eff_par == 0:
                    v1 = _mm2(m_x, v1)
                else:
                    v0 = _mm2(m_x, v0)
            elif k == "CZ":
                cw = op.other if op.wire == targ else op.wire
                _, cpar = tracker.get_z(cw)
                eff_par = cpar ^ rep_par
                if eff_par == 0:
                    v1 = _mm2(m_z, v1)
                else:
                    v0 = _mm2(m_z, v0)

        new_prep: Optional[LMOp] = None
        synth_ops: Optional[List[LMOp]] = None
        synth_gp = Fraction(0)

        if prep_pos >= 0 and prep_op_orig is not None:
            pvec = _prep_vec2(prep_op_orig)
            psi0 = _mv2(v0, pvec)
            psi1 = _mv2(v1, pvec)
            ov = psi0[0].conjugate() * psi1[0] + psi0[1].conjugate() * psi1[1]
            ov_abs = abs(ov)

            if ov_abs > 1.0 - 1e-11:
                # 0-CNOT product state: |psi1> = e^{i*phi} |psi0>
                res = _prep_state_ops(targ, psi0)
                if res is not None:
                    np_op, post_1q, g0 = res
                    phi = _snap_pi(cmath.phase(ov))
                    # Verify psi1 == exp(i*pi*phi) * psi0
                    phc = _exp_ipi(phi)
                    if max(abs(phc * psi0[0] - psi1[0]), abs(phc * psi0[1] - psi1[1])) < 1e-11:
                        new_prep = np_op
                        synth_ops = list(post_1q)
                        if phi != 0:
                            synth_ops.append(LMOp(kind="Z", wire=rep_ctrl, phase=AffinePhase(phi)))
                        synth_gp = g0
            elif ov_abs < 1e-11:
                # Orthogonal states: U = [psi0, psi1] is exact unitary -> 1 CNOT!
                # Fast path for computational basis |0>, |1> (GHZ_n optimal: 1 CX, 0 1Q!)
                if abs(psi0[0]) > 1.0 - 1e-11 and abs(psi1[1]) > 1.0 - 1e-11:
                    g0 = _snap_pi(cmath.phase(psi0[0]))
                    g1 = _snap_pi(cmath.phase(psi1[1]))
                    diff_g = (g1 - g0) % 2
                    gp0 = _exp_ipi(g0)
                    gp1 = _exp_ipi(g1)
                    if abs(gp0 - psi0[0]) < 1e-11 and abs(gp1 - psi1[1]) < 1e-11:
                        new_prep = LMOp(kind="PZ", wire=targ, phase=_ZERO_PHASE)
                        synth_ops = [LMOp(kind="CX", wire=rep_ctrl, other=targ)]
                        if diff_g != 0:
                            synth_ops.append(LMOp(kind="Z", wire=rep_ctrl, phase=AffinePhase(diff_g)))
                        synth_gp = g0
                elif abs(psi0[1]) > 1.0 - 1e-11 and abs(psi1[0]) > 1.0 - 1e-11:
                    g0 = _snap_pi(cmath.phase(psi0[1]))
                    g1 = _snap_pi(cmath.phase(psi1[0]))
                    diff_g = (g1 - g0) % 2
                    gp0 = _exp_ipi(g0)
                    gp1 = _exp_ipi(g1)
                    if abs(gp0 - psi0[1]) < 1e-11 and abs(gp1 - psi1[0]) < 1e-11:
                        new_prep = LMOp(kind="PZ", wire=targ, phase=AffinePhase(_ONE))
                        synth_ops = [LMOp(kind="CX", wire=rep_ctrl, other=targ)]
                        if diff_g != 0:
                            synth_ops.append(LMOp(kind="Z", wire=rep_ctrl, phase=AffinePhase(diff_g)))
                        synth_gp = g0
                if synth_ops is None:
                    u_mat = (psi0[0], psi1[0], psi0[1], psi1[1])
                    eu = _best_euler_1q_ops(targ, u_mat)
                    if eu is not None:
                        u_ops, g0 = eu
                        new_prep = LMOp(kind="PZ", wire=targ, phase=_ZERO_PHASE)
                        synth_ops = [LMOp(kind="CX", wire=rep_ctrl, other=targ)] + u_ops
                        synth_gp = g0
            else:
                # General non-orthogonal states (0 < |<psi0|psi1>| < 1) -> EXACT 1-CNOT isometry!
                # PX(targ, beta) with cos(pi*beta) = |<psi0|psi1>| satisfies <u0|X u0> = r, so a
                # unique 1Q unitary B maps (u0, X u0) -> (psi0, e^{-i*pi*delta} psi1) in 1 CX!
                r_ov = min(1.0, max(0.0, ov_abs))
                delta = _snap_pi(cmath.phase(ov))
                d_inv = _exp_ipi((-delta) % 2)
                phi1 = (d_inv * psi1[0], d_inv * psi1[1])
                beta = _snap_pi(math.acos(r_ov))
                if beta != 0 and beta != _HALF:
                    cand_prep = LMOp(kind="PX", wire=targ, phase=AffinePhase(beta))
                    u0 = _prep_vec2(cand_prep)
                    u1 = (u0[1], u0[0])
                    sp = math.sqrt(2.0 * (1.0 + r_ov))
                    sm = math.sqrt(2.0 * (1.0 - r_ov))
                    if sp > 1e-12 and sm > 1e-12:
                        ep = ((u0[0] + u1[0]) / sp, (u0[1] + u1[1]) / sp)
                        em = ((u0[0] - u1[0]) / sm, (u0[1] - u1[1]) / sm)
                        fp = ((psi0[0] + phi1[0]) / sp, (psi0[1] + phi1[1]) / sp)
                        fm = ((psi0[0] - phi1[0]) / sm, (psi0[1] - phi1[1]) / sm)
                        b_mat = (
                            fp[0] * ep[0].conjugate() + fm[0] * em[0].conjugate(),
                            fp[0] * ep[1].conjugate() + fm[0] * em[1].conjugate(),
                            fp[1] * ep[0].conjugate() + fm[1] * em[0].conjugate(),
                            fp[1] * ep[1].conjugate() + fm[1] * em[1].conjugate(),
                        )
                        eu = _best_euler_1q_ops(targ, b_mat)
                        if eu is not None:
                            b_ops, g_b = eu
                            # Strictly verify exact reproduction of BOTH psi0 and psi1 (< 1e-11)
                            rec0 = u0
                            rec1 = u1
                            for bop in b_ops:
                                bm = _op_mat2(bop)
                                rec0 = _mv2(bm, rec0)
                                rec1 = _mv2(bm, rec1)
                            gp0 = _exp_ipi(g_b)
                            gp1 = _exp_ipi((g_b + delta) % 2)
                            err0 = max(abs(gp0 * rec0[0] - psi0[0]), abs(gp0 * rec0[1] - psi0[1]))
                            err1 = max(abs(gp1 * rec1[0] - psi1[0]), abs(gp1 * rec1[1] - psi1[1]))
                            if err0 < 1e-11 and err1 < 1e-11:
                                new_prep = cand_prep
                                synth_ops = [LMOp(kind="CX", wire=rep_ctrl, other=targ)] + list(b_ops)
                                if delta != 0:
                                    synth_ops.append(
                                        LMOp(kind="Z", wire=rep_ctrl, phase=AffinePhase(delta))
                                    )
                                synth_gp = g_b
        else:
            # General unknown input wire `targ`: check V0^dag V1 == e^{i*phi} * {I, X, Z}
            v0d = (v0[0].conjugate(), v0[2].conjugate(), v0[1].conjugate(), v0[3].conjugate())
            m = _mm2(v0d, v1)
            # Check M = e^{i*phi} I
            if abs(m[1]) < 1e-11 and abs(m[2]) < 1e-11 and abs(m[0] - m[3]) < 1e-11:
                phi = _snap_pi(cmath.phase(m[0]))
                eu = _euler_zxz_ops(targ, v0)
                if eu is not None and abs(_exp_ipi(phi) - m[0]) < 1e-11:
                    u_ops, g0 = eu
                    synth_ops = list(u_ops)
                    if phi != 0:
                        synth_ops.append(LMOp(kind="Z", wire=rep_ctrl, phase=AffinePhase(phi)))
                    synth_gp = g0
            # Check M = e^{i*phi} X  => V1 = e^{i*phi} V0 X => CX(rep, targ); V0; Z(rep, phi)
            elif abs(m[0]) < 1e-11 and abs(m[3]) < 1e-11 and abs(m[1] - m[2]) < 1e-11:
                phi = _snap_pi(cmath.phase(m[1]))
                eu = _euler_zxz_ops(targ, v0)
                if eu is not None and abs(_exp_ipi(phi) - m[1]) < 1e-11:
                    u_ops, g0 = eu
                    synth_ops = [LMOp(kind="CX", wire=rep_ctrl, other=targ)] + list(u_ops)
                    if phi != 0:
                        synth_ops.append(LMOp(kind="Z", wire=rep_ctrl, phase=AffinePhase(phi)))
                    synth_gp = g0
            # Check M = e^{i*phi} Z => CZ(rep, targ); V0; Z(rep, phi)
            elif abs(m[1]) < 1e-11 and abs(m[2]) < 1e-11 and abs(m[0] + m[3]) < 1e-11:
                phi = _snap_pi(cmath.phase(m[0]))
                eu = _euler_zxz_ops(targ, v0)
                if eu is not None and abs(_exp_ipi(phi) - m[0]) < 1e-11:
                    u_ops, g0 = eu
                    synth_ops = [LMOp(kind="CZ", wire=rep_ctrl, other=targ)] + list(u_ops)
                    if phi != 0:
                        synth_ops.append(LMOp(kind="Z", wire=rep_ctrl, phase=AffinePhase(phi)))
                    synth_gp = g0

        if synth_ops is None:
            return start_idx, False

        new_2q = sum(1 for sop in synth_ops if sop.kind in ("CX", "CZ"))
        if new_2q >= twoq_count:
            return start_idx, False

        # Accept collapse! Update prep, emit control Zs + synth_ops, update tracker!
        if prep_pos >= 0 and new_prep is not None:
            out_ops[prep_pos] = new_prep
            if new_prep.kind == "PZ" and new_prep.phase.offset in (0, 1):
                tracker.set_const_z(targ, int(new_prep.phase.offset))
            else:
                tracker.detach(targ)
                tracker.x_val[targ] = (
                    int(new_prep.phase.offset)
                    if (new_prep.kind == "PX" and new_prep.phase.offset in (0, 1))
                    else None
                )

        for cz_op in ctrl_z_ops:
            out_ops.append(cz_op)
            if cz_op.phase.offset == 1 and tracker.x_val.get(cz_op.wire) is not None:
                tracker.x_val[cz_op.wire] ^= 1
            elif cz_op.phase.offset != 0:
                tracker.x_val[cz_op.wire] = None

        for sop in synth_ops:
            out_ops.append(sop)
            if sop.kind == "CX":
                c, t = sop.wire, sop.other
                tcid, tpar = tracker.get_z(t)
                ccid, cpar = tracker.get_z(c)
                if tcid == 0:
                    tracker.copy_z_class(c, t, tpar)
                elif ccid == tcid:
                    tracker.set_const_z(t, cpar ^ tpar)
                else:
                    tracker.detach(t)
                tracker.x_val[c] = None
                tracker.x_val[t] = None
            elif sop.kind == "CZ":
                tracker.x_val[sop.wire] = None
                tracker.x_val[sop.other] = None
            elif sop.kind == "Z":
                if sop.phase.offset == 1 and tracker.x_val.get(sop.wire) is not None:
                    tracker.x_val[sop.wire] ^= 1
                else:
                    tracker.x_val[sop.wire] = None
            elif sop.kind == "X":
                if sop.phase.offset == 1:
                    tracker.flip_z_parity(sop.wire)
                else:
                    tracker.detach(sop.wire)
                    tracker.x_val[sop.wire] = None
            elif sop.kind == "H":
                tracker.detach(sop.wire)
                tracker.x_val[sop.wire] = None

        if synth_gp != 0:
            scalar = scalar.add_phase(synth_gp)
        changed = True
        _record(trace, "single_zclass_ctrl1q_collapse", target=targ, old_2q=twoq_count, new_2q=new_2q)
        return end_idx, True

    def _try_single_target_mux(start_idx: int) -> Tuple[int, bool]:
        """Try optimizing a maximal single-target {CX(*, t), Z(t, a), X(t, 1)} block starting at start_idx.

        Also absorbs an immediately preceding `PX(t, alpha)` from `out_ops` (if `t` had no
        intervening ops) so initial Z-phase on `|+>` fuses with parity `{t}` inside the block,
        emits single-bit control parities directly onto control wires (0 CNOTs!), and uses
        the `CX(c, |+>) = I` shift symmetry on `PX(t, 0)`!
        Returns `(next_idx, did_optimize)`.
        """
        nonlocal scalar, changed, mux_skip_until
        first = ops_in[start_idx]
        if _is_uncond_cx(first):
            targ = first.other
        elif _is_const_z(first) or _is_const_x1(first):
            # Look ahead to see if next op on same wire is CX(*, w)
            w0 = first.wire
            pw = pos_in_wire[(start_idx, w0)]
            if pw + 1 >= len(wire_ops[w0]):
                return start_idx, False
            nxt_op = ops_in[wire_ops[w0][pw + 1]]
            if not (_is_uncond_cx(nxt_op) and nxt_op.other == w0):
                return start_idx, False
            targ = w0
        else:
            return start_idx, False

        # Scan contiguous ops that belong ONLY to target `targ` (CX(*, targ), const Z(targ, *), X(targ, 1))
        # or const Z on controls that commute past everything in the block.
        end_idx = start_idx
        last_targ_idx = start_idx
        cx_count = 0
        z_targ_count = 0
        x1_targ_count = 0
        ctrl_wires: List[str] = []
        ctrl_seen: Set[str] = set()
        ctrl_z_ops: List[LMOp] = []
        targ_ops: List[LMOp] = []

        while end_idx < n:
            op = ops_in[end_idx]
            if _is_uncond_cx(op) and op.other == targ:
                cx_count += 1
                if op.wire not in ctrl_seen:
                    ctrl_seen.add(op.wire)
                    ctrl_wires.append(op.wire)
                targ_ops.append(op)
                last_targ_idx = end_idx
                end_idx += 1
            elif _is_const_z(op) and op.wire == targ:
                z_targ_count += 1
                targ_ops.append(op)
                last_targ_idx = end_idx
                end_idx += 1
            elif _is_const_x1(op) and op.wire == targ:
                x1_targ_count += 1
                targ_ops.append(op)
                last_targ_idx = end_idx
                end_idx += 1
            elif _is_const_z(op) and op.wire in ctrl_seen:
                # Z on a control wire commutes with all CX(*, targ), Z(targ, *), X(targ, 1)
                ctrl_z_ops.append(op)
                end_idx += 1
            else:
                break

        if cx_count < 2 and not (cx_count == 1 and (z_targ_count >= 1 or x1_targ_count >= 1)):
            if last_targ_idx + 1 > mux_skip_until:
                mux_skip_until = last_targ_idx + 1
            return start_idx, False

        # Check if the immediately preceding emitted op on `targ` is PX(targ, alpha) (const)
        # or PZ(targ, 1) with no other ops on `targ` since!
        absorbed_px_pos = -1
        init_px_phase = Fraction(0)
        absorbed_pz1_pos = -1
        for back in range(len(out_ops) - 1, max(-1, len(out_ops) - 16), -1):
            bo = out_ops[back]
            if bo.wire == targ or bo.other == targ:
                if bo.kind == "PX" and bo.wire == targ and bo.phase.is_const():
                    absorbed_px_pos = back
                    init_px_phase = bo.phase.offset
                elif bo.kind == "PZ" and bo.wire == targ and bo.phase.is_const() and bo.phase.offset == 1:
                    absorbed_pz1_pos = back
                break

        # O(1) exact fast-skip for irreducible 1-CX (CX;Z / Z;CX) and 2-CX RZZ (CX;Z;CX)
        # when no prep is absorbed and control/target have distinct nonzero Z-classes.
        if (
            absorbed_px_pos < 0
            and absorbed_pz1_pos < 0
            and x1_targ_count == 0
            and z_targ_count == 1
            and len(ctrl_wires) == 1
            and (
                cx_count == 1
                or (
                    cx_count == 2
                    and targ_ops[0].kind == "CX"
                    and targ_ops[1].kind == "Z"
                    and targ_ops[2].kind == "CX"
                )
            )
        ):
            c_cid, _ = tracker.get_z(ctrl_wires[0])
            t_cid, _ = tracker.get_z(targ)
            if c_cid != 0 and t_cid != 0 and c_cid != t_cid:
                if last_targ_idx + 1 > mux_skip_until:
                    mux_skip_until = last_targ_idx + 1
                return start_idx, False

        # Build Z-class bitmasks for all wires involved (targ + ctrl_wires)
        cid_to_bit: Dict[int, int] = {}
        bit_to_rep_ctrl: Dict[int, str] = {}
        bit_to_rep_par: Dict[int, int] = {}
        next_bit = 0

        def _wire_mask_const(w: str) -> Tuple[int, int]:
            nonlocal next_bit
            cid, par = tracker.get_z(w)
            if cid == 0:
                return 0, par
            b = cid_to_bit.get(cid)
            if b is None:
                b = next_bit
                cid_to_bit[cid] = b
                next_bit += 1
            return (1 << b), par

        # Assign bits to control wires first and record canonical representative control wire per bit
        ctrl_mask: Dict[str, int] = {}
        ctrl_const: Dict[str, int] = {}
        for cw in ctrl_wires:
            cm, cc = _wire_mask_const(cw)
            ctrl_mask[cw] = cm
            ctrl_const[cw] = cc
            if cm != 0:
                b_idx = cm.bit_length() - 1
                if b_idx not in bit_to_rep_ctrl:
                    bit_to_rep_ctrl[b_idx] = cw
                    bit_to_rep_par[b_idx] = cc

        init_t_mask, init_t_const = _wire_mask_const(targ)
        cur_mask = init_t_mask
        cur_const = init_t_const

        poly: Dict[int, Fraction] = {}
        extra_scalar = Fraction(0)

        def _add_phase(m: int, cbit: int, ang: Fraction) -> None:
            nonlocal extra_scalar
            a = ang if (0 <= ang < 2) else (ang % 2)
            if a == 0:
                return
            if m == 0:
                if cbit == 1:
                    s_new = extra_scalar + a
                    extra_scalar = s_new - 2 if s_new >= 2 else s_new
                return
            if cbit == 1:
                s_new = extra_scalar + a
                extra_scalar = s_new - 2 if s_new >= 2 else s_new
                a = 2 - a
            prev = poly.get(m)
            if prev is None:
                poly[m] = a
            else:
                nv = prev + a
                if nv >= 2:
                    nv -= 2
                if nv == 0:
                    del poly[m]
                else:
                    poly[m] = nv

        if absorbed_px_pos >= 0 and init_px_phase != 0:
            _add_phase(cur_mask, cur_const, init_px_phase)

        for op in targ_ops:
            if op.kind == "CX":
                cur_mask ^= ctrl_mask[op.wire]
                cur_const ^= ctrl_const[op.wire]
            elif op.kind == "X":
                cur_const ^= 1
            else:
                _add_phase(cur_mask, cur_const, op.phase.offset)

        final_mask = cur_mask
        final_const = cur_const

        # Synthesize minimal CNOT + Z sequence for (poly, final_mask, final_const)
        synth_ops: List[LMOp] = []
        direct_ctrl_z_ops: List[LMOp] = []
        synth_scalar = extra_scalar
        s_mask = init_t_mask
        s_const = init_t_const
        remaining = dict(poly)

        # 1. Direct control-wire emission: any single-bit control parity m == (1 << b_c)
        #    (with m != init_t_mask) can be applied directly on control wire rep[b_c] with 0 CNOTs!
        for m in list(remaining.keys()):
            if m != init_t_mask and (m & (m - 1)) == 0:
                b_idx = m.bit_length() - 1
                if b_idx in bit_to_rep_ctrl:
                    ang = remaining.pop(m) % 2
                    cw = bit_to_rep_ctrl[b_idx]
                    cpar = bit_to_rep_par[b_idx]
                    if cpar == 0:
                        direct_ctrl_z_ops.append(LMOp(kind="Z", wire=cw, phase=AffinePhase(ang)))
                    else:
                        synth_scalar = (synth_scalar + ang) % 2
                        direct_ctrl_z_ops.append(LMOp(kind="Z", wire=cw, phase=AffinePhase((-ang) % 2)))

        # 2. If `targ` started in PX(targ, 0) = |+>, CX(c, |+>) = I and X(1)|+> = |+> give a
        #    FREE coordinate shift x_t -> x_t ^ delta (and optional x_t -> x_t ^ 1)!
        if absorbed_px_pos >= 0 and init_t_mask != 0 and init_t_const == 0:
            all_have_t = all((m & init_t_mask) != 0 for m in remaining) and (final_mask & init_t_mask) != 0
            if all_have_t and init_t_mask not in remaining:
                if remaining:
                    # Pick parity m0 in remaining farthest from final_mask (or any) to start at 0 CNOTs
                    m0 = min(remaining.keys(), key=lambda m: (_popcount(m ^ init_t_mask), -_popcount(m ^ final_mask)))
                    delta = m0 ^ init_t_mask
                    remaining = {(m ^ delta): ang for m, ang in remaining.items()}
                    final_mask = final_mask ^ delta
                elif final_mask != init_t_mask:
                    # No remaining parities, final_mask differs -> free shift absorbs all CXs!
                    final_mask = init_t_mask
            if all_have_t and final_const == 1:
                # Prepend free X(targ, 1) on |+>_targ: x_t -> x_t ^ 1 flips final_const to 0
                # and negates every remaining parity phase (adding its phase to scalar)!
                new_rem: Dict[int, Fraction] = {}
                for m, ang in remaining.items():
                    synth_scalar = (synth_scalar + ang) % 2
                    new_rem[m] = (-ang) % 2
                remaining = new_rem
                final_const = 0

        # If PZ(targ, 1) was absorbed and final_const == 0 (i.e. we can start from PZ(targ, 0)!),
        # check if we can switch start from PZ(1) to PZ(0) when s_mask == 0 and remaining is empty
        collapsed_pz1_to_pz0 = False
        if absorbed_pz1_pos >= 0 and init_t_mask == 0 and not remaining and final_const == 0:
            # Start from PZ(0) instead of PZ(1) -> saves trailing X(1)!
            s_const = 0
            collapsed_pz1_to_pz0 = True

        def _emit_z_here(m: int) -> None:
            nonlocal synth_scalar
            ang = remaining.pop(m, None)
            if ang is None or ang == 0:
                return
            if s_const == 0:
                synth_ops.append(LMOp(kind="Z", wire=targ, phase=AffinePhase(ang)))
            else:
                s_new = synth_scalar + ang
                synth_scalar = s_new - 2 if s_new >= 2 else s_new
                synth_ops.append(LMOp(kind="Z", wire=targ, phase=AffinePhase(2 - ang)))

        def _move_to_mask(target_m: int) -> None:
            nonlocal s_mask, s_const
            diff = s_mask ^ target_m
            while diff:
                lsb = diff & -diff
                b_idx = lsb.bit_length() - 1
                cw = bit_to_rep_ctrl[b_idx]
                synth_ops.append(LMOp(kind="CX", wire=cw, other=targ))
                s_mask ^= lsb
                s_const ^= bit_to_rep_par[b_idx]
                diff ^= lsb

        # Emit parity at initial mask first (costs 0 CNOTs!)
        if s_mask in remaining:
            _emit_z_here(s_mask)

        # Visit remaining parities in nearest-Hamming-neighbor order (O(K^2) for K<=64, O(K log K) else)
        if len(remaining) <= 64:
            while remaining:
                best_m = -1
                best_key = (1 << 30, 1 << 30)
                for cand in remaining:
                    d_cur = _popcount(s_mask ^ cand)
                    d_fin = -_popcount(final_mask ^ cand)
                    key = (d_cur, d_fin)
                    if key < best_key:
                        best_key = key
                        best_m = cand
                _move_to_mask(best_m)
                _emit_z_here(best_m)
        else:
            ordered = sorted(remaining.keys(), key=lambda x: x ^ (x >> 1))
            for cand in ordered:
                if cand in remaining:
                    _move_to_mask(cand)
                    _emit_z_here(cand)

        _move_to_mask(final_mask)
        if s_const != final_const:
            synth_ops.append(LMOp(kind="X", wire=targ, phase=AffinePhase(_ONE)))

        # Compare synthesized cost vs original block cost
        orig_cx = cx_count
        orig_nc = sum(
            1 for op in targ_ops if op.kind == "Z" and op.phase.offset.denominator > 2
        )
        if absorbed_px_pos >= 0 and init_px_phase.denominator > 2:
            orig_nc += 1
        orig_tot = len(targ_ops) + (1 if (absorbed_px_pos >= 0 and init_px_phase != 0) else 0)

        new_cx = sum(1 for op in synth_ops if op.kind == "CX")
        new_nc = sum(
            1 for op in synth_ops if op.kind == "Z" and op.phase.offset.denominator > 2
        ) + sum(
            1 for op in direct_ctrl_z_ops if op.phase.offset.denominator > 2
        )
        new_tot = len(synth_ops) + len(direct_ctrl_z_ops)

        # Also check if absorbing PX(targ, init_px_phase) collapses with a trailing X(targ, +-1/2)
        # right after end_idx! (Crucial for GHZ_n & Sparse4 to collapse in ONE forward sweep!)
        trailing_x_collapsed = False
        collapsed_px_to_pz0 = False
        next_after_end = end_idx
        if (
            absorbed_px_pos >= 0
            and len(synth_ops) >= 1
            and synth_ops[0].kind == "Z"
            and synth_ops[0].phase.offset in (_HALF, _THREE_HALVES)
            and all(op.kind == "CX" and op.other == targ for op in synth_ops[1:])
        ):
            if end_idx < n:
                nx = ops_in[end_idx]
                if nx.kind == "X" and nx.wire == targ and nx.cond is None and nx.phase.is_const():
                    z0 = synth_ops[0].phase.offset
                    if z0 == _HALF:
                        x_lead = _THREE_HALVES
                        sc_add = _QUARTER
                    else:
                        x_lead = _HALF
                        sc_add = _SEVEN_QUARTERS
                    x_comb = (x_lead + nx.phase.offset) % 2
                    collapsed_px_to_pz0 = True
                    trailing_x_collapsed = True
                    synth_scalar = (synth_scalar + sc_add) % 2
                    new_body = list(synth_ops[1:])
                    if x_comb != 0:
                        new_body.append(LMOp(kind="X", wire=targ, phase=AffinePhase(x_comb)))
                    synth_ops = new_body
                    next_after_end = end_idx + 1
                    new_tot = len(synth_ops) + len(direct_ctrl_z_ops)
                    new_nc = sum(
                        1 for op in synth_ops
                        if op.kind in ("Z", "X") and (op.phase.offset * 2).denominator != 1
                    ) + sum(
                        1 for op in direct_ctrl_z_ops if (op.phase.offset * 2).denominator != 1
                    )

        if not trailing_x_collapsed and not collapsed_pz1_to_pz0 and (new_cx, new_nc, new_tot) >= (orig_cx, orig_nc, orig_tot):
            if (last_targ_idx - start_idx) > 48 and last_targ_idx + 1 > mux_skip_until:
                mux_skip_until = last_targ_idx + 1
            return start_idx, False

        # Accept optimization!
        if absorbed_px_pos >= 0:
            if collapsed_px_to_pz0:
                out_ops[absorbed_px_pos] = LMOp(kind="PZ", wire=targ, phase=_ZERO_PHASE)
                tracker.set_const_z(targ, 0)
            else:
                out_ops[absorbed_px_pos] = LMOp(kind="PX", wire=targ, phase=_ZERO_PHASE)
                tracker.detach(targ)
                tracker.x_val[targ] = 0
        elif collapsed_pz1_to_pz0 and absorbed_pz1_pos >= 0:
            out_ops[absorbed_pz1_pos] = LMOp(kind="PZ", wire=targ, phase=_ZERO_PHASE)
            tracker.set_const_z(targ, 0)

        # Emit saved + direct control Z ops (all commute with the target block!)
        for cz_op in ctrl_z_ops + direct_ctrl_z_ops:
            out_ops.append(cz_op)
            if cz_op.phase.offset == 1 and tracker.x_val.get(cz_op.wire) is not None:
                tracker.x_val[cz_op.wire] ^= 1
            elif cz_op.phase.offset != 0:
                tracker.x_val[cz_op.wire] = None

        # Emit synthesized target ops and update tracker cleanly!
        for sop in synth_ops:
            out_ops.append(sop)
            if sop.kind == "CX":
                c, t = sop.wire, sop.other
                tcid, tpar = tracker.get_z(t)
                ccid, cpar = tracker.get_z(c)
                if tcid == 0:
                    tracker.copy_z_class(c, t, tpar)
                elif ccid == tcid:
                    tracker.set_const_z(t, cpar ^ tpar)
                else:
                    tracker.detach(t)
                tracker.x_val[c] = None
                tracker.x_val[t] = None
            elif sop.kind == "Z":
                if sop.phase.offset == 1 and tracker.x_val.get(targ) is not None:
                    tracker.x_val[targ] ^= 1
                else:
                    tracker.x_val[targ] = None
            elif sop.kind == "X":
                if sop.phase.offset == 1:
                    tracker.flip_z_parity(targ)
                else:
                    tracker.detach(targ)

        if synth_scalar != 0:
            scalar = scalar.add_phase(synth_scalar)
        changed = True
        _record(
            trace,
            "mux_phase_poly_synth",
            target=targ,
            old_cx=orig_cx,
            new_cx=new_cx,
            old_nc=orig_nc,
            new_nc=new_nc,
        )
        return next_after_end, True

    def _try_general_diag_fusion(start_idx: int) -> Tuple[int, bool]:
        """O(|block|) identical-parity Z phase-gadget fusion inside general {CX, Z} blocks."""
        nonlocal scalar, changed, diag_fusion_skip_until
        end_idx = start_idx
        z_count = 0
        cx_count = 0
        block_wires: Set[str] = set()
        while end_idx < n:
            op = ops_in[end_idx]
            if _is_uncond_cx(op):
                cx_count += 1
                block_wires.add(op.wire)
                block_wires.add(op.other)
                end_idx += 1
            elif _is_const_z(op):
                z_count += 1
                block_wires.add(op.wire)
                end_idx += 1
            else:
                break

        if cx_count == 0 or z_count < 2:
            if end_idx > diag_fusion_skip_until:
                diag_fusion_skip_until = end_idx
            return start_idx, False

        # Assign compact bitmasks only for Z-classes touched in this block
        cid_to_bit: Dict[int, int] = {}
        next_bit = 0
        w_mask: Dict[str, int] = {}
        w_const: Dict[str, int] = {}
        for w in block_wires:
            cid, par = tracker.get_z(w)
            if cid == 0:
                w_mask[w] = 0
                w_const[w] = par
            else:
                b = cid_to_bit.get(cid)
                if b is None:
                    b = next_bit
                    cid_to_bit[cid] = b
                    next_bit += 1
                w_mask[w] = 1 << b
                w_const[w] = par

        init_mask = dict(w_mask)
        init_const = dict(w_const)

        # Simulate and record first occurrence of each non-zero parity
        # first_occ[mask] = (rel_idx, wire, cbit_at_first)
        first_occ: Dict[int, Tuple[int, str, int]] = {}
        merged_phase: Dict[int, Fraction] = {}
        delete_rel: Set[int] = set()
        extra_sc = Fraction(0)
        did_fuse = False

        for rel in range(end_idx - start_idx):
            op = ops_in[start_idx + rel]
            if op.kind == "CX":
                w_mask[op.other] ^= w_mask[op.wire]
                w_const[op.other] ^= w_const[op.wire]
            else:
                w = op.wire
                m = w_mask[w]
                cb = w_const[w]
                ang = op.phase.offset % 2
                if m == 0:
                    if cb == 1:
                        extra_sc = (extra_sc + ang) % 2
                    delete_rel.add(rel)
                    did_fuse = True
                else:
                    if m not in first_occ:
                        first_occ[m] = (rel, w, cb)
                        merged_phase[m] = ang
                    else:
                        f_rel, _, f_cb = first_occ[m]
                        if cb == f_cb:
                            merged_phase[m] = (merged_phase[m] + ang) % 2
                        else:
                            # e^{i*pi*ang*(1 ^ P)} = e^{i*pi*ang} e^{i*pi*(-ang)*P}
                            extra_sc = (extra_sc + ang) % 2
                            merged_phase[m] = (merged_phase[m] - ang) % 2
                        delete_rel.add(rel)
                        did_fuse = True

        if not did_fuse:
            if end_idx > diag_fusion_skip_until:
                diag_fusion_skip_until = end_idx
            return start_idx, False

        # Check if ALL Z phases vanished AND the linear map is identity!
        rem_nonzero = {m: p for m, p in merged_phase.items() if p != 0}
        if not rem_nonzero and w_mask == init_mask:
            # Entire block collapsed to at most X(w, 1) where const flipped!
            for w in sorted(block_wires):
                if w_const[w] != init_const[w]:
                    out_ops.append(LMOp(kind="X", wire=w, phase=AffinePhase(_ONE)))
                    tracker.flip_z_parity(w)
            if extra_sc != 0:
                scalar = scalar.add_phase(extra_sc)
            changed = True
            _record(trace, "phase_gadget_block_vanish", cx=cx_count, z=z_count)
            return end_idx, True

        # Otherwise emit block with fused Z phases and update tracker
        first_rel_to_phase: Dict[int, Fraction] = {}
        for m, (f_rel, _, _) in first_occ.items():
            first_rel_to_phase[f_rel] = merged_phase[m]

        for rel in range(end_idx - start_idx):
            if rel in delete_rel:
                continue
            op = ops_in[start_idx + rel]
            if op.kind == "Z":
                new_ang = first_rel_to_phase.get(rel, op.phase.offset) % 2
                if new_ang == 0:
                    continue
                emitted = LMOp(kind="Z", wire=op.wire, phase=AffinePhase(new_ang))
                out_ops.append(emitted)
                if new_ang == 1 and tracker.x_val.get(op.wire) is not None:
                    tracker.x_val[op.wire] ^= 1
                else:
                    tracker.x_val[op.wire] = None
            else:
                out_ops.append(op)
                c, t = op.wire, op.other
                tcid, tpar = tracker.get_z(t)
                ccid, cpar = tracker.get_z(c)
                if tcid == 0:
                    tracker.copy_z_class(c, t, tpar)
                elif ccid == tcid:
                    tracker.set_const_z(t, cpar ^ tpar)
                else:
                    tracker.detach(t)
                tracker.x_val[c] = None
                tracker.x_val[t] = None

        if extra_sc != 0:
            scalar = scalar.add_phase(extra_sc)
        changed = True
        _record(trace, "phase_gadget_parity_fuse", fused=len(delete_rel))
        return end_idx, True

    while i < n:
        op = ops_in[i]
        kind = op.kind

        # Try 1-Z-class controlled-1Q collapse, single-target multiplexer, and general diagonal fusion
        if op.cond is None and (kind in ("CX", "CZ") or (kind in ("Z", "X", "H") and op.phase.is_const())):
            nxt_i, ok = _try_single_zclass_ctrl1q(i)
            if ok:
                diag_fusion_skip_until = 0
                mux_skip_until = 0
                i = nxt_i
                continue
        if _is_uncond_cx(op) or _is_const_z(op) or _is_const_x1(op):
            if i >= mux_skip_until:
                nxt_i, ok = _try_single_target_mux(i)
                if ok:
                    diag_fusion_skip_until = 0
                    mux_skip_until = 0
                    i = nxt_i
                    continue
            if i >= diag_fusion_skip_until and (_is_uncond_cx(op) or _is_const_z(op)):
                nxt_i, ok = _try_general_diag_fusion(i)
                if ok:
                    diag_fusion_skip_until = 0
                    mux_skip_until = 0
                    i = nxt_i
                    continue

        w = op.wire

        if kind == "PZ":
            if op.phase.is_const() and op.phase.offset in (0, 1):
                tracker.set_const_z(w, int(op.phase.offset))
            else:
                tracker.add_fresh_unknown(w)
            out_ops.append(op)
            i += 1
            continue

        if kind == "PX":
            tracker.add_fresh_unknown(w)
            if op.phase.is_const() and op.phase.offset in (0, 1):
                tracker.x_val[w] = int(op.phase.offset)
            out_ops.append(op)
            i += 1
            continue

        if kind == "Z":
            cid, par = tracker.get_z(w)
            if cid == 0:
                # Z_w = (-1)^par is deterministic!
                if par == 0:
                    # Z(a)|0> = |0> (even with cond or phase bits!)
                    changed = True
                    _record(trace, "stab_drop_z_on_0", wire=w)
                    i += 1
                    continue
                if op.cond is None and op.phase.is_const():
                    scalar = scalar.add_phase(op.phase.offset)
                    changed = True
                    _record(trace, "stab_drop_z_on_1", wire=w)
                    i += 1
                    continue
            # Check Z-copy uncomputation slide: CX(a, |0>_w); Z(w, theta); CX(a, w) -> Z(a, theta)
            # If w shares Z-class with a live wire `a` AND next op on `w` is CX(a, w)!
            if cid != 0 and op.cond is None and op.phase.is_const():
                pw = pos_in_wire[(i, w)]
                if pw + 1 < len(wire_ops[w]):
                    nxt = ops_in[wire_ops[w][pw + 1]]
                    if nxt.kind == "CX" and nxt.other == w and nxt.cond is None:
                        a = nxt.wire
                        if a in tracker.z_class:
                            acid, apar = tracker.get_z(a)
                            if acid == cid:
                                # Slide Z(w, theta) onto a!
                                if apar == par:
                                    out_ops.append(LMOp(kind="Z", wire=a, phase=op.phase))
                                else:
                                    scalar = scalar.add_phase(op.phase.offset)
                                    out_ops.append(LMOp(kind="Z", wire=a, phase=op.phase.negate()))
                                if op.phase.offset == 1 and tracker.x_val.get(a) is not None:
                                    tracker.x_val[a] ^= 1
                                else:
                                    tracker.x_val[a] = None
                                changed = True
                                _record(trace, "z_copy_slide_uncompute", src=w, dst=a)
                                i += 1
                                continue
            out_ops.append(op)
            if op.cond is None and op.phase.is_const() and op.phase.offset == 1 and tracker.x_val.get(w) is not None:
                tracker.x_val[w] ^= 1
            else:
                tracker.x_val[w] = None
            i += 1
            continue

        if kind == "X":
            xv = tracker.x_val.get(w)
            if xv == 0:
                changed = True
                _record(trace, "stab_drop_x_on_plus", wire=w)
                i += 1
                continue
            if xv == 1 and op.cond is None and op.phase.is_const():
                scalar = scalar.add_phase(op.phase.offset)
                changed = True
                _record(trace, "stab_drop_x_on_minus", wire=w)
                i += 1
                continue
            out_ops.append(op)
            if op.cond is None and op.phase.is_const() and op.phase.offset == 1:
                tracker.flip_z_parity(w)
            else:
                tracker.detach(w)
            i += 1
            continue

        if kind == "H":
            out_ops.append(op)
            if op.cond is None:
                cid, par = tracker.get_z(w)
                xv = tracker.x_val.get(w)
                if cid == 0:
                    tracker.detach(w)
                    tracker.x_val[w] = par
                elif xv is not None:
                    tracker.set_const_z(w, xv)
                else:
                    tracker.detach(w)
                    tracker.x_val[w] = None
            else:
                tracker.detach(w)
                tracker.x_val[w] = None
            i += 1
            continue

        if kind == "CX":
            c, t = op.wire, op.other
            if op.cond is None:
                ccid, cpar = tracker.get_z(c)
                if ccid == 0:
                    if cpar == 0:
                        changed = True
                        _record(trace, "stab_drop_cx_ctrl_0", ctrl=c, targ=t)
                        i += 1
                        continue
                    else:
                        out_ops.append(LMOp(kind="X", wire=t, phase=AffinePhase(_ONE)))
                        tracker.flip_z_parity(t)
                        changed = True
                        _record(trace, "stab_cx_ctrl_1_to_x", ctrl=c, targ=t)
                        i += 1
                        continue
                tx = tracker.x_val.get(t)
                if tx == 0:
                    changed = True
                    _record(trace, "stab_drop_cx_targ_plus", ctrl=c, targ=t)
                    i += 1
                    continue
                if tx == 1:
                    out_ops.append(LMOp(kind="Z", wire=c, phase=AffinePhase(_ONE)))
                    if tracker.x_val.get(c) is not None:
                        tracker.x_val[c] ^= 1
                    changed = True
                    _record(trace, "stab_cx_targ_minus_to_z", ctrl=c, targ=t)
                    i += 1
                    continue
                # Check CX(b, t) where b is about to be uncomputed by CX(a, b) and Z_b = Z_a!
                pw_c = pos_in_wire[(i, c)]
                if pw_c + 1 < len(wire_ops[c]):
                    nxt_c = ops_in[wire_ops[c][pw_c + 1]]
                    if nxt_c.kind == "CX" and nxt_c.other == c and nxt_c.cond is None:
                        a = nxt_c.wire
                        if a != t and a in tracker.z_class:
                            acid, apar = tracker.get_z(a)
                            if acid == ccid:
                                out_ops.append(LMOp(kind="CX", wire=a, other=t))
                                if apar != cpar:
                                    out_ops.append(LMOp(kind="X", wire=t, phase=AffinePhase(_ONE)))
                                tcid, tpar = tracker.get_z(t)
                                if tcid == 0:
                                    tracker.copy_z_class(a, t, tpar ^ (apar ^ cpar))
                                elif tcid == acid:
                                    tracker.set_const_z(t, cpar ^ tpar)
                                else:
                                    tracker.detach(t)
                                tracker.x_val[a] = None
                                tracker.x_val[t] = None
                                changed = True
                                _record(trace, "z_copy_cx_ctrl_slide", old_ctrl=c, new_ctrl=a, targ=t)
                                i += 1
                                continue

                out_ops.append(op)
                tcid, tpar = tracker.get_z(t)
                if tcid == 0:
                    tracker.copy_z_class(c, t, tpar)
                elif ccid == tcid:
                    tracker.set_const_z(t, cpar ^ tpar)
                else:
                    tracker.detach(t)
                tracker.x_val[c] = None
                tracker.x_val[t] = None
            else:
                ccid, cpar = tracker.get_z(c)
                if ccid == 0 and cpar == 0:
                    changed = True
                    _record(trace, "stab_drop_cond_cx_ctrl_0", ctrl=c, targ=t)
                    i += 1
                    continue
                out_ops.append(op)
                tracker.detach(t)
                tracker.x_val[c] = None
                tracker.x_val[t] = None
            i += 1
            continue

        if kind == "CZ":
            a, b = op.wire, op.other
            acid, apar = tracker.get_z(a)
            bcid, bpar = tracker.get_z(b)
            if op.cond is None:
                if (acid == 0 and apar == 0) or (bcid == 0 and bpar == 0):
                    changed = True
                    _record(trace, "stab_drop_cz_0", a=a, b=b)
                    i += 1
                    continue
                if acid == 0 and apar == 1:
                    out_ops.append(LMOp(kind="Z", wire=b, phase=AffinePhase(_ONE)))
                    if tracker.x_val.get(b) is not None:
                        tracker.x_val[b] ^= 1
                    changed = True
                    _record(trace, "stab_cz_1_to_z", a=a, b=b)
                    i += 1
                    continue
                if bcid == 0 and bpar == 1:
                    out_ops.append(LMOp(kind="Z", wire=a, phase=AffinePhase(_ONE)))
                    if tracker.x_val.get(a) is not None:
                        tracker.x_val[a] ^= 1
                    changed = True
                    _record(trace, "stab_cz_1_to_z", a=b, b=a)
                    i += 1
                    continue
                if acid == bcid:
                    if apar != bpar:
                        # x_a * (1 - x_a) == 0 always -> CZ = I!
                        changed = True
                        _record(trace, "stab_drop_cz_anticorr", a=a, b=b)
                        i += 1
                        continue
                    else:
                        # x_a * x_a == x_a -> CZ = Z(a, 1)!
                        out_ops.append(LMOp(kind="Z", wire=a, phase=AffinePhase(_ONE)))
                        if tracker.x_val.get(a) is not None:
                            tracker.x_val[a] ^= 1
                        changed = True
                        _record(trace, "stab_cz_corr_to_z", a=a, b=b)
                        i += 1
                        continue
            else:
                if (acid == 0 and apar == 0) or (bcid == 0 and bpar == 0):
                    changed = True
                    _record(trace, "stab_drop_cond_cz_0", a=a, b=b)
                    i += 1
                    continue
            out_ops.append(op)
            tracker.x_val[a] = None
            tracker.x_val[b] = None
            i += 1
            continue

        # Closing ops
        if kind in ("MZ", "MX", "POST_Z", "POST_X", "DISCARD"):
            tracker.remove_wire(w)
            out_ops.append(op)
            i += 1
            continue

        out_ops.append(op)
        i += 1

    return out_ops, scalar, changed


# ---------------------------------------------------------------------------
# Exact Support-Quotient Multiplexer Reduction & Sparse StatePrep Tree (F1)
# ---------------------------------------------------------------------------

def _mux_path_order(
    parities: Sequence[int],
    *,
    free_start: bool,
    end_mask: int = 0,
) -> Tuple[int, int, List[int]]:
    """Compute a low-CNOT visitation order for a single-target phase-polynomial parity set.

    Returns `(cx_cost, start_mask, ordered_parities)`.
    When `free_start=True` (target starts in `PX(0) = |+>`), we may start at any parity in
    `parities` for 0 CNOTs; when `free_start=False`, we start at mask `0`. Always ends at `end_mask`.
    """
    ps = set(parities)
    if not ps:
        return (0 if free_start else _popcount(end_mask)), (end_mask if free_start else 0), []
    if free_start and ps == {end_mask}:
        return 0, end_mask, [end_mask]

    if free_start:
        # Try starting from each parity (capped to keep O(m^2) tiny for m <= 64)
        starts = list(ps) if len(ps) <= 64 else sorted(ps)[:32]
    else:
        starts = [0]

    best_cx = 1 << 30
    best_start = 0
    best_order: List[int] = []

    for st in starts:
        rem = set(ps)
        order: List[int] = []
        if st in rem:
            rem.remove(st)
            order.append(st)
        cur = st
        cx = 0
        while rem:
            # Visit non-end_mask parities before end_mask so we naturally land near end_mask
            if len(rem) > 1 and end_mask in rem:
                best_q = -1
                best_k = (1 << 30, 1 << 30)
                for q in rem:
                    if q == end_mask:
                        continue
                    key = (_popcount(cur ^ q), -_popcount(q ^ end_mask))
                    if key < best_k:
                        best_k = key
                        best_q = q
                nxt = best_q
            else:
                best_q = -1
                best_k = (1 << 30, 1 << 30)
                for q in rem:
                    key = (_popcount(cur ^ q), -_popcount(q ^ end_mask))
                    if key < best_k:
                        best_k = key
                        best_q = q
                nxt = best_q
            cx += _popcount(cur ^ nxt)
            cur = nxt
            rem.remove(nxt)
            order.append(nxt)
        cx += _popcount(cur ^ end_mask)
        if cx < best_cx:
            best_cx = cx
            best_start = st
            best_order = order

    return best_cx, best_start, best_order


def _diag_bucket_cx_cost(k: int, parities: Sequence[int]) -> int:
    """Exact CNOT cost of bucketed Gray-order diagonal phase-polynomial synthesis on k qubits."""
    total_cx = 0
    for b_hi in range(k):
        hi_bit = 1 << b_hi
        sub = [p ^ hi_bit for p in parities if (p >> b_hi) == 1 and p != hi_bit]
        if not sub:
            continue
        cx_b, _, _ = _mux_path_order(sub, free_start=False, end_mask=0)
        total_cx += cx_b
    return total_cx


def _try_gf2_affine(xs: Sequence[int], bits_y: Sequence[int], k: int) -> Optional[Tuple[int, int]]:
    """Find minimum-weight `(mask, c0)` over GF(2) such that `(popcount(x & mask) ^ c0) & 1 == y`
    for all `(x, y)` in `(xs, bits_y)`, or None if not affine."""
    if k > 9 or not xs:
        return None
    # Iterate in order of increasing Hamming weight so first hit is exact minimum CNOT!
    for mask in sorted(range(1 << k), key=lambda m: (_popcount(m), m)):
        c0 = (_popcount(xs[0] & mask) ^ bits_y[0]) & 1
        ok = True
        for x, y in zip(xs, bits_y):
            if ((_popcount(x & mask) ^ c0) & 1) != y:
                ok = False
                break
        if ok:
            return mask, c0
    return None


def _solve_walsh_on_support(
    k: int,
    xs: Sequence[int],
    ys: Sequence[float],
    *,
    mod: float = 4.0,
    free_start: bool = True,
    end_mask: int = 0,
    is_diag: bool = False,
    tol: float = 1e-11,
) -> Optional[Dict[int, float]]:
    """Find minimal-CNOT Walsh representation `sum_{p} w_p (-1)^{popcount(x & p)} == ys[i] (mod mod)`
    over reachable support `xs` (`k <= 9`, `len(xs) <= 128`)."""
    m = len(xs)
    if m == 0:
        return {}
    if k > 9 or m > 128:
        return None

    import numpy as np

    half_mod = 0.5 * mod
    y_norm = [((y + half_mod) % mod) - half_mod for y in ys]
    cands: List[Dict[int, float]] = []

    # 1. Constant check (0 CX)
    y0 = y_norm[0]
    if all(abs(((y - y0 + half_mod) % mod) - half_mod) < tol for y in y_norm):
        cands.append({0: y0} if abs(y0) > tol else {})

    # 2. 2-valued single-parity check over GF(2) (<= k CX, at most 2 terms!)
    vals: List[float] = []
    labels: List[int] = []
    for y in y_norm:
        found = -1
        for vi, v in enumerate(vals):
            if abs(((y - v + half_mod) % mod) - half_mod) < tol:
                found = vi
                break
        if found == -1:
            found = len(vals)
            vals.append(y)
            if len(vals) > 2:
                break
        labels.append(found)

    if len(vals) == 2:
        aff = _try_gf2_affine(xs, labels, k)
        if aff is not None:
            best_p, c0 = aff
            if best_p != 0:
                # label 0 has par == c0, label 1 has par == 1 - c0
                v_even = vals[0] if c0 == 0 else vals[1]
                v_odd = vals[1] if c0 == 0 else vals[0]
                for sh in (0.0, mod, -mod):
                    w0 = 0.5 * (v_even + v_odd + sh)
                    wp = 0.5 * (v_even - v_odd - sh)
                    d: Dict[int, float] = {}
                    if abs(w0) > tol:
                        d[0] = w0
                    if abs(wp) > tol:
                        d[best_p] = wp
                    cands.append(d)

    # Precompute Walsh matrix rows for xs over 0..(2^k - 1) if we need linear solves
    if not cands:
        n_par = 1 << k
        # Fast vectorized Walsh matrix W_all[i, p] = (-1)^{popcount(xs[i] & p)}
        W_all = np.empty((m, n_par), dtype=np.float64)
        for i_x, xv in enumerate(xs):
            row = W_all[i_x]
            row[0] = 1.0
            step = 1
            for bit_pos in range(k):
                sgn = -1.0 if ((xv >> bit_pos) & 1) else 1.0
                row[step : 2 * step] = sgn * row[:step]
                step <<= 1

        y_vec = np.array(y_norm, dtype=np.float64)

        def _solve_from_order(order_list: Sequence[int]) -> Optional[Dict[int, float]]:
            R = W_all.copy()
            Q = np.empty((m, m), dtype=np.float64)
            r = 0
            chosen: List[int] = []
            for p in order_list:
                v = R[:, p]
                nrm2 = float(np.dot(v, v))
                if nrm2 > 1e-20:
                    if r > 0:
                        v = v - Q[:r].T @ (Q[:r] @ v)
                        nrm2 = float(np.dot(v, v))
                    if nrm2 > 1e-20:
                        q = v / math.sqrt(nrm2)
                        Q[r] = q
                        r += 1
                        chosen.append(p)
                        if r == m:
                            break
                        R -= np.outer(q, q @ R)
            if len(chosen) < m:
                return None
            W_sub = W_all[:, chosen]
            try:
                w = np.linalg.solve(W_sub, y_vec)
            except np.linalg.LinAlgError:
                return None
            if float(np.max(np.abs(W_sub @ w - y_vec))) > 1e-9:
                return None
            return {p: float(val) for p, val in zip(chosen, w) if abs(val) > 1e-12}

        # 3. Gray-code ordered basis
        gray_ord = [idx ^ (idx >> 1) for idx in range(n_par)]
        sol_g = _solve_from_order(gray_ord)
        if sol_g is not None:
            cands.append(sol_g)

        # 4. Weight-sorted basis (prefers low-weight parities, 0-CX weight-1 terms for diag!)
        wt_ord = sorted(range(n_par), key=lambda p: (_popcount(p), p ^ (p >> 1)))
        sol_w = _solve_from_order(wt_ord)
        if sol_w is not None:
            cands.append(sol_w)

        # 5. Hamming-greedy independent basis (picks closest independent parity to current set)
        if m <= 64 and n_par <= 256:
            R_h = W_all.copy()
            Q_h = np.empty((m, m), dtype=np.float64)
            chosen_h: List[int] = [0]
            used_h: Set[int] = {0}
            q0 = R_h[:, 0] / float(np.linalg.norm(R_h[:, 0]))
            Q_h[0] = q0
            r_h = 1
            R_h -= np.outer(q0, q0 @ R_h)
            col_n2 = np.sum(R_h * R_h, axis=0)
            pop_tab = [_popcount(p) for p in range(n_par)]
            min_dist = list(pop_tab)
            while r_h < m:
                best_p = -1
                best_key = (1 << 30, 1 << 30)
                for p in range(1, n_par):
                    if p in used_h or col_n2[p] <= 1e-20:
                        continue
                    key = (min_dist[p], pop_tab[p])
                    if key < best_key:
                        best_key = key
                        best_p = p
                        if key[0] == 1 and key[1] <= 2:
                            break
                if best_p == -1:
                    break
                v = R_h[:, best_p]
                v = v - Q_h[:r_h].T @ (Q_h[:r_h] @ v)
                nrm2 = float(np.dot(v, v))
                if nrm2 <= 1e-20:
                    col_n2[best_p] = 0.0
                    continue
                q = v / math.sqrt(nrm2)
                Q_h[r_h] = q
                r_h += 1
                chosen_h.append(best_p)
                used_h.add(best_p)
                if r_h < m:
                    proj = q @ R_h
                    R_h -= np.outer(q, proj)
                    col_n2 = np.sum(R_h * R_h, axis=0)
                    for p in range(1, n_par):
                        if p not in used_h:
                            d_p = pop_tab[p ^ best_p]
                            if d_p < min_dist[p]:
                                min_dist[p] = d_p
            if len(chosen_h) == m:
                W_sub = W_all[:, chosen_h]
                try:
                    w = np.linalg.solve(W_sub, y_vec)
                    if float(np.max(np.abs(W_sub @ w - y_vec))) <= 1e-9:
                        cands.append({p: float(val) for p, val in zip(chosen_h, w) if abs(val) > 1e-12})
                except np.linalg.LinAlgError:
                    pass

    if not cands:
        return None

    def _score_cand(d: Dict[int, float]) -> Tuple[int, int, int]:
        if is_diag:
            cx = _diag_bucket_cx_cost(k, list(d.keys()))
            nc = sum(
                1 for p, val in d.items()
                if p != 0 and abs(((-2.0 * val) * 2.0) - round((-2.0 * val) * 2.0)) > 1e-9
            )
            return (cx, nc, len(d))
        cx, _, _ = _mux_path_order(list(d.keys()), free_start=free_start, end_mask=end_mask)
        nc = sum(1 for val in d.values() if abs((val * 2.0) - round(val * 2.0)) > 1e-9)
        return (cx, nc, len(d))

    return min(cands, key=_score_cand)


def _synth_mry_from_walsh(
    ctrl_wires: Sequence[str],
    targ: str,
    w_dict: Dict[int, float],
    *,
    emit_prep: bool = True,
) -> List[LMOp]:
    """Synthesize ZX_perp + hybrid `mry` on `|0>_targ` (or `|+>_targ` if `emit_prep=False`) implementing
    `cos(pi*A(x)/2)|0> + sin(pi*A(x)/2)|1>` (up to constant global phase) where `A(x) = sum_p w_p (-1)^{p.x}`."""
    # Snap coefficients
    snapped: Dict[int, Fraction] = {}
    for p, val in w_dict.items():
        fr = _snap_pi(val * math.pi)
        if fr != 0:
            snapped[p] = fr

    if not snapped:
        return [LMOp(kind="PZ", wire=targ, phase=_ZERO_PHASE)] if emit_prep else [LMOp(kind="X", wire=targ, phase=AffinePhase(_THREE_HALVES))]

    if set(snapped.keys()) == {0} and emit_prep:
        ang_rad = 0.5 * math.pi * float(w_dict[0])
        pr = _prep_state_ops(targ, (complex(math.cos(ang_rad)), complex(math.sin(ang_rad))))
        if pr is not None:
            return [pr[0]] + pr[1]

    # Add Z(3/2) at parity 0 (always visited at end_mask=0 before trailing X(3/2)!)
    a0 = (snapped.pop(0, Fraction(0)) + _THREE_HALVES) % 2
    nonzero = dict(snapped)

    ops_out: List[LMOp] = []
    if emit_prep:
        ops_out.append(LMOp(kind="PX", wire=targ, phase=_ZERO_PHASE))

    if not nonzero:
        if a0 != 0:
            ops_out.append(LMOp(kind="Z", wire=targ, phase=AffinePhase(a0)))
        ops_out.append(LMOp(kind="X", wire=targ, phase=AffinePhase(_THREE_HALVES)))
        return ops_out

    # Free initial shift on |+>_targ: start at best_start (0 CX!) and end at 0!
    _, start_m, ordered = _mux_path_order(list(nonzero.keys()), free_start=True, end_mask=0)
    cur = start_m

    def _move(dst: int) -> None:
        nonlocal cur
        diff = cur ^ dst
        while diff:
            lsb = diff & -diff
            b_idx = lsb.bit_length() - 1
            ops_out.append(LMOp(kind="CX", wire=ctrl_wires[b_idx], other=targ))
            cur ^= lsb
            diff ^= lsb

    for p in ordered:
        _move(p)
        ang = nonzero[p]
        if ang != 0:
            ops_out.append(LMOp(kind="Z", wire=targ, phase=AffinePhase(ang)))
    _move(0)
    if a0 != 0:
        ops_out.append(LMOp(kind="Z", wire=targ, phase=AffinePhase(a0)))
    ops_out.append(LMOp(kind="X", wire=targ, phase=AffinePhase(_THREE_HALVES)))
    return ops_out


def _synth_mrz_from_walsh(
    ctrl_wires: Sequence[str],
    targ: str,
    w_dict: Dict[int, float],
) -> Tuple[List[LMOp], Dict[int, Fraction]]:
    """Synthesize ZX_perp + hybrid `mrz` on `targ` starting and ending at parity 0.
    Applies relative phase `e^{+i*pi*beta(x)}` on `|1>` vs `|0>`, with `-beta/2` on `|0>` and `+beta/2` on `|1>`.
    Returns `(ops, snapped_poly)`."""
    snapped: Dict[int, Fraction] = {}
    for p, val in w_dict.items():
        fr = _snap_pi(val * math.pi)
        if fr != 0:
            snapped[p] = fr
    if not snapped:
        return [], {}

    ops_out: List[LMOp] = []
    if 0 in snapped:
        ops_out.append(LMOp(kind="Z", wire=targ, phase=AffinePhase(snapped[0])))
    rem_keys = [p for p in snapped if p != 0]
    if rem_keys:
        _, _, ordered = _mux_path_order(rem_keys, free_start=False, end_mask=0)
        cur = 0
        for p in ordered:
            diff = cur ^ p
            while diff:
                lsb = diff & -diff
                b_idx = lsb.bit_length() - 1
                ops_out.append(LMOp(kind="CX", wire=ctrl_wires[b_idx], other=targ))
                cur ^= lsb
                diff ^= lsb
            ops_out.append(LMOp(kind="Z", wire=targ, phase=AffinePhase(snapped[p])))
        diff = cur
        while diff:
            lsb = diff & -diff
            b_idx = lsb.bit_length() - 1
            ops_out.append(LMOp(kind="CX", wire=ctrl_wires[b_idx], other=targ))
            diff ^= lsb
    return ops_out, snapped


def _synth_diag_from_walsh(
    wires: Sequence[str],
    w_dict: Dict[int, float],
) -> List[LMOp]:
    """Synthesize computational-basis-preserving diagonal phase polynomial `e^{i*pi*sum_p w_p (-1)^{p.x}}`
    on `wires` using exact bucketed Gray-order synthesis."""
    k = len(wires)
    # Z(m, ang) adds ang*(m.x) = (ang/2)(1 - (-1)^{m.x}) -> set ang = (-2 * w_m) % 2!
    par_ang: Dict[int, Fraction] = {}
    for p, val in w_dict.items():
        if p == 0:
            continue
        ang = _snap_pi((-2.0 * val) * math.pi)
        if ang != 0:
            par_ang[p] = ang
    if not par_ang:
        return []

    ops_out: List[LMOp] = []
    # Weight-1 terms first (0 CX!)
    for p in list(par_ang.keys()):
        if (p & (p - 1)) == 0:
            b_idx = p.bit_length() - 1
            ops_out.append(LMOp(kind="Z", wire=wires[b_idx], phase=AffinePhase(par_ang.pop(p))))

    # Bucket remaining weight >= 2 parities by highest set bit b_hi
    for b_hi in range(k):
        hi_bit = 1 << b_hi
        sub: Dict[int, Fraction] = {}
        for p, ang in par_ang.items():
            if (p >> b_hi) == 1:
                sub[p ^ hi_bit] = ang
        if not sub:
            continue
        targ_w = wires[b_hi]
        _, _, ordered = _mux_path_order(list(sub.keys()), free_start=False, end_mask=0)
        cur = 0
        for s in ordered:
            diff = cur ^ s
            while diff:
                lsb = diff & -diff
                c_idx = lsb.bit_length() - 1
                ops_out.append(LMOp(kind="CX", wire=wires[c_idx], other=targ_w))
                cur ^= lsb
                diff ^= lsb
            ops_out.append(LMOp(kind="Z", wire=targ_w, phase=AffinePhase(sub[s])))
        diff = cur
        while diff:
            lsb = diff & -diff
            c_idx = lsb.bit_length() - 1
            ops_out.append(LMOp(kind="CX", wire=wires[c_idx], other=targ_w))
            diff ^= lsb
    return ops_out


def _sim_sparse_op(
    state: Dict[int, complex],
    op: LMOp,
    wire_to_bit: Dict[str, int],
    max_supp: int = 128,
) -> Optional[Dict[int, complex]]:
    """Apply a single unconditional constant pure LMOp to sparse state dict; return None if > max_supp."""
    k = op.kind
    if k in ("PZ", "PX"):
        b_pos = wire_to_bit[op.wire]
        bit = 1 << b_pos
        v0, v1 = _prep_vec2(op)
        ns: Dict[int, complex] = {}
        if abs(v0) > 1e-14:
            for b, amp in state.items():
                nb = b & ~bit
                ns[nb] = ns.get(nb, 0.0j) + v0 * amp
        if abs(v1) > 1e-14:
            for b, amp in state.items():
                nb = b | bit
                ns[nb] = ns.get(nb, 0.0j) + v1 * amp
        res = {b: a for b, a in ns.items() if abs(a) > 1e-14}
        return res if len(res) <= max_supp else None

    if k == "Z":
        c = _exp_ipi(op.phase.offset)
        if c == 1.0 + 0.0j:
            return state
        bit = 1 << wire_to_bit[op.wire]
        return {b: (amp * c if (b & bit) else amp) for b, amp in state.items()}

    if k in ("X", "H"):
        bit = 1 << wire_to_bit[op.wire]
        if k == "X" and op.phase.offset == 1:
            return {b ^ bit: amp for b, amp in state.items()}
        m00, m01, m10, m11 = _op_mat2(op)
        ns = {}
        for b, amp in state.items():
            if b & bit:
                b0, b1 = b ^ bit, b
                ns[b0] = ns.get(b0, 0.0j) + m01 * amp
                ns[b1] = ns.get(b1, 0.0j) + m11 * amp
            else:
                b0, b1 = b, b | bit
                ns[b0] = ns.get(b0, 0.0j) + m00 * amp
                ns[b1] = ns.get(b1, 0.0j) + m10 * amp
        res = {b: a for b, a in ns.items() if abs(a) > 1e-14}
        return res if len(res) <= max_supp else None

    if k == "CX":
        cb = 1 << wire_to_bit[op.wire]
        tb = 1 << wire_to_bit[op.other]
        return {(b ^ tb) if (b & cb) else b: amp for b, amp in state.items()}

    if k == "CZ":
        ab = 1 << wire_to_bit[op.wire]
        bb = 1 << wire_to_bit[op.other]
        return {b: (-amp if ((b & ab) and (b & bb)) else amp) for b, amp in state.items()}

    return None


def _align_and_verify_sparse_state(
    state_new: Dict[int, complex],
    state_old: Dict[int, complex],
    tol: float = 1e-11,
) -> Optional[Fraction]:
    """Find exact global phase `g_fix` (Fraction mod 2) so `||e^{i*pi*g_fix} state_new - state_old||_2 < tol`."""
    all_keys = set(state_new.keys()) | set(state_old.keys())
    if not all_keys:
        return Fraction(0)
    ov = 0.0j
    for b in all_keys:
        a_n = state_new.get(b, 0.0j)
        a_o = state_old.get(b, 0.0j)
        ov += a_n.conjugate() * a_o
    if abs(ov) < 1e-12:
        return None
    g_fix = _snap_pi(cmath.phase(ov))
    gp = _exp_ipi(g_fix)
    err2 = 0.0
    for b in all_keys:
        diff = gp * state_new.get(b, 0.0j) - state_old.get(b, 0.0j)
        err2 += diff.real * diff.real + diff.imag * diff.imag
    if math.sqrt(err2) >= tol:
        return None
    return g_fix


def _block_cost_key(ops_seq: Sequence[LMOp]) -> Tuple[int, int, int]:
    twoq = 0
    nc = 0
    tot_q = 0
    for op in ops_seq:
        k = op.kind
        if k in ("CX", "CZ"):
            twoq += 1
            tot_q += 1
        elif k in ("Z", "X", "H"):
            tot_q += 1
            if k in ("Z", "X") and not op.phase.is_clifford():
                nc += 1
        elif k in ("PZ", "PX"):
            if not op.phase.is_clifford():
                nc += 1
    return (twoq, nc, tot_q)


def _try_sparse_stateprep_tree(
    wires: Sequence[str],
    state_orig: Dict[int, complex],
    wire_to_bit: Dict[str, int],
    orig_cost: Tuple[int, int, int],
) -> Optional[Tuple[List[LMOp], Fraction]]:
    """Mode D2: Exact sparse `|0>`-rooted State-Prep tree on `k <= 10` wires (`len(state_orig) <= 64`)."""
    k = len(wires)
    if k < 2 or k > 10 or len(state_orig) > 64 or not state_orig:
        return None

    # Normalize global phase relative to max-magnitude entry
    max_b = max(state_orig, key=lambda b: abs(state_orig[b]))
    g0 = cmath.phase(state_orig[max_b])
    g0_inv = cmath.exp(-1j * g0)
    amps_aligned = {b: val * g0_inv for b, val in state_orig.items()}
    max_im = max(abs(val.imag) for val in amps_aligned.values())
    is_real = max_im < 1e-11

    # Candidate qubit orderings: MSB->LSB, LSB->MSB, and greedy min-support
    ord_msb = list(range(k - 1, -1, -1))
    ord_lsb = list(range(k))
    rem_q = list(range(k))
    ord_greedy: List[int] = []
    cur_m = 0
    supp_keys = list(amps_aligned.keys())
    while rem_q:
        best_q = min(rem_q, key=lambda q: len({b & (cur_m | (1 << q)) for b in supp_keys}))
        ord_greedy.append(best_q)
        rem_q.remove(best_q)
        cur_m |= 1 << best_q

    orderings: List[List[int]] = []
    for o in (ord_lsb, ord_msb, ord_greedy):
        if o not in orderings:
            orderings.append(o)

    best_res: Optional[Tuple[Tuple[int, int, int], List[LMOp], Fraction]] = None

    for order in orderings:
        # Remap basis bits to stage order 0..k-1
        amps_ord: Dict[int, complex] = {}
        for b, val in amps_aligned.items():
            nb = 0
            for pos, ob in enumerate(order):
                if (b >> ob) & 1:
                    nb |= 1 << pos
            amps_ord[nb] = val

        cand_ops: List[LMOp] = []
        ok_ord = True

        for j in range(k):
            targ_w = wires[order[j]]
            ctrl_ws = [wires[order[c]] for c in range(j)]
            p_mask = (1 << j) - 1
            p_norms: Dict[int, List[Any]] = {}
            for nb, val in amps_ord.items():
                p = nb & p_mask
                bj = (nb >> j) & 1
                rec = p_norms.get(p)
                if rec is None:
                    rec = [0.0, 0.0, 0.0j, 0.0j]
                    p_norms[p] = rec
                rec[bj] += val.real * val.real + val.imag * val.imag
                if j == k - 1:
                    rec[2 + bj] = val

            xs = sorted(p_norms.keys())

            if j == 0:
                n0 = math.sqrt(p_norms[0][0])
                n1 = math.sqrt(p_norms[0][1])
                pr = _prep_state_ops(targ_w, (complex(n0), complex(n1)))
                if pr is None:
                    ok_ord = False
                    break
                cand_ops.append(pr[0])
                cand_ops.extend(pr[1])
                continue

            if j < k - 1:
                thetas = [2.0 * math.atan2(math.sqrt(p_norms[p][1]), math.sqrt(p_norms[p][0])) / math.pi for p in xs]
                # Check GF(2) affine boolean shortcut
                if all(min(abs(t), abs(t - 1.0)) < 1e-11 for t in thetas):
                    bits_y = [1 if abs(t - 1.0) < 1e-11 else 0 for t in thetas]
                    aff = _try_gf2_affine(xs, bits_y, j)
                    if aff is not None:
                        mask, c0 = aff
                        cand_ops.append(LMOp(kind="PZ", wire=targ_w, phase=AffinePhase(Fraction(c0))))
                        m_tmp = mask
                        while m_tmp:
                            lsb = m_tmp & -m_tmp
                            cand_ops.append(LMOp(kind="CX", wire=ctrl_ws[lsb.bit_length() - 1], other=targ_w))
                            m_tmp ^= lsb
                        continue
                w_dict = _solve_walsh_on_support(j, xs, thetas, mod=4.0, free_start=True, end_mask=0)
                if w_dict is None:
                    ok_ord = False
                    break
                cand_ops.extend(_synth_mry_from_walsh(ctrl_ws, targ_w, w_dict, emit_prep=True))
                continue

            # Final stage j == k - 1
            if is_real:
                thetas = [2.0 * math.atan2(p_norms[p][3].real, p_norms[p][2].real) / math.pi for p in xs]
                # Check GF(2) affine boolean shortcut (all positive |0> or |1>)
                if all(min(abs(t), abs(t - 1.0)) < 1e-11 for t in thetas):
                    bits_y = [1 if abs(t - 1.0) < 1e-11 else 0 for t in thetas]
                    aff = _try_gf2_affine(xs, bits_y, j)
                    if aff is not None:
                        mask, c0 = aff
                        cand_ops.append(LMOp(kind="PZ", wire=targ_w, phase=AffinePhase(Fraction(c0))))
                        m_tmp = mask
                        while m_tmp:
                            lsb = m_tmp & -m_tmp
                            cand_ops.append(LMOp(kind="CX", wire=ctrl_ws[lsb.bit_length() - 1], other=targ_w))
                            m_tmp ^= lsb
                        continue
                w_dict = _solve_walsh_on_support(j, xs, thetas, mod=4.0, free_start=True, end_mask=0)
                if w_dict is None:
                    ok_ord = False
                    break
                cand_ops.extend(_synth_mry_from_walsh(ctrl_ws, targ_w, w_dict, emit_prep=True))
            else:
                # Complex statevector: positive mry + mrz (only on active both-nonzero prefixes) + diag on controls!
                thetas = [2.0 * math.atan2(math.sqrt(p_norms[p][1]), math.sqrt(p_norms[p][0])) / math.pi for p in xs]
                w_ry = _solve_walsh_on_support(j, xs, thetas, mod=4.0, free_start=True, end_mask=0)
                if w_ry is None:
                    ok_ord = False
                    break
                cand_ops.extend(_synth_mry_from_walsh(ctrl_ws, targ_w, w_ry, emit_prep=True))

                both_xs = [p for p in xs if abs(p_norms[p][2]) > 1e-13 and abs(p_norms[p][3]) > 1e-13]
                snapped_mrz: Dict[int, Fraction] = {}
                if both_xs:
                    betas = [
                        (cmath.phase(p_norms[p][3]) - cmath.phase(p_norms[p][2])) / math.pi
                        for p in both_xs
                    ]
                    w_rz = _solve_walsh_on_support(j, both_xs, betas, mod=2.0, free_start=False, end_mask=0)
                    if w_rz is None:
                        ok_ord = False
                        break
                    mrz_ops, snapped_mrz = _synth_mrz_from_walsh(ctrl_ws, targ_w, w_rz)
                    cand_ops.extend(mrz_ops)

                # Compute exact residual control phase gamma_p compensating mrz's +-beta_actual/2 shift!
                gammas: List[float] = []
                for p in xs:
                    beta_act = 0.0
                    for pm, ang_f in snapped_mrz.items():
                        val_f = float(ang_f)
                        beta_act += val_f if (_popcount(p & pm) & 1) == 0 else -val_f
                    v0, v1 = p_norms[p][2], p_norms[p][3]
                    if abs(v0) > 1e-13:
                        gammas.append((cmath.phase(v0) / math.pi + 0.5 * beta_act) % 2.0)
                    else:
                        gammas.append((cmath.phase(v1) / math.pi - 0.5 * beta_act) % 2.0)

                w_diag = _solve_walsh_on_support(j, xs, gammas, mod=2.0, is_diag=True)
                if w_diag is None:
                    ok_ord = False
                    break
                cand_ops.extend(_synth_diag_from_walsh(ctrl_ws, w_diag))

        if not ok_ord:
            continue

        cand_cost = _block_cost_key(cand_ops)
        if cand_cost >= orig_cost:
            continue

        # Mandatory end-to-end exact sparse simulation verification (< 1e-11)!
        sim_st: Optional[Dict[int, complex]] = {0: 1.0 + 0.0j}
        for cop in cand_ops:
            sim_st = _sim_sparse_op(sim_st, cop, wire_to_bit, max_supp=1024)
            if sim_st is None:
                break
        if sim_st is None:
            continue
        g_fix = _align_and_verify_sparse_state(sim_st, state_orig, tol=1e-11)
        if g_fix is None:
            continue
        if best_res is None or cand_cost < best_res[0]:
            best_res = (cand_cost, cand_ops, g_fix)

    if best_res is None:
        return None
    return best_res[1], best_res[2]


def _factor_unentangled_wire(
    state: Dict[int, complex],
    tbit: int,
) -> Optional[Tuple[Tuple[complex, complex], Dict[int, complex]]]:
    """If wire `tbit` is in a pure unentangled 1Q state `|p_t>` in `state`, return `((p0, p1), state_rest)`."""
    pairs: Dict[int, List[complex]] = {}
    for b, amp in state.items():
        x_rest = b & ~tbit
        rec = pairs.get(x_rest)
        if rec is None:
            rec = [0.0j, 0.0j]
            pairs[x_rest] = rec
        if b & tbit:
            rec[1] = amp
        else:
            rec[0] = amp
    if not pairs:
        return None
    max_x = max(pairs, key=lambda x: abs(pairs[x][0]) ** 2 + abs(pairs[x][1]) ** 2)
    a0_m, a1_m = pairs[max_x]
    nrm = math.sqrt(a0_m.real ** 2 + a0_m.imag ** 2 + a1_m.real ** 2 + a1_m.imag ** 2)
    if nrm < 1e-14:
        return None
    p0, p1 = a0_m / nrm, a1_m / nrm
    state_rest: Dict[int, complex] = {}
    for x_rest, (a0, a1) in pairs.items():
        if abs(a0 * p1 - a1 * p0) > 1e-12:
            return None
        c_rest = p0.conjugate() * a0 + p1.conjugate() * a1
        if abs(c_rest) > 1e-14:
            state_rest[x_rest] = c_rest
    return (p0, p1), state_rest


def _support_quotient_stateprep_pass(
    circ: LinearMapCircuit,
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """Exact Support-Quotient Multiplexer Reduction & Sparse `|0>`-Rooted State-Prep Tree.

    Strictly bounded to `<= 10` pure `|0>`-rooted wires and sparse support `<= 128` (O(1) early-exit
    on large/1,024q circuits!). Combines:
      - Mode D2: Exact sparse state-prep tree resynthesis for closed `<= 10`q prefixes (`|supp| <= 64`)
        with GF(2) affine shortcuts, 2-valued single-parity collapse, and Gray/Hamming-greedy Walsh bases.
      - Mode D1: Exact per-block support-quotient reduction on any sparse single-target multiplexer
        with an unentangled target wire (plus exact weighted-residual diagonal phase correction).
    Every rewrite is verified on the exact sparse state to `||state_new - state_old||_2 < 1e-11`.
    """
    n = len(ops_in)
    if n < 6 or len(circ.inputs) > 0:
        return list(ops_in), scalar, False

    # Scan maximal pure constant prefix on <= 10 wires
    wires: List[str] = []
    wire_to_bit: Dict[str, int] = {}
    prefix_end = 0
    prefix_cx = 0
    while prefix_end < n:
        op = ops_in[prefix_end]
        k = op.kind
        if op.cond is not None or not op.phase.is_const():
            break
        if k in ("PZ", "PX"):
            if op.wire in wire_to_bit:
                break
            if len(wires) >= 10:
                return list(ops_in), scalar, False
            wire_to_bit[op.wire] = len(wires)
            wires.append(op.wire)
        elif k in ("Z", "X", "H"):
            if op.wire not in wire_to_bit:
                break
        elif k in ("CX", "CZ"):
            if op.wire not in wire_to_bit or op.other not in wire_to_bit:
                break
            prefix_cx += 1
        else:
            break
        prefix_end += 1

    if prefix_cx < 4 or len(wires) < 2:
        return list(ops_in), scalar, False

    prefix_ops = ops_in[:prefix_end]
    tail_ops = list(ops_in[prefix_end:])

    # Simulate exact sparse prefix state (k <= 10 => at most 1024 states, fast O(1)!)
    state_end: Optional[Dict[int, complex]] = {0: 1.0 + 0.0j}
    for op in prefix_ops:
        state_end = _sim_sparse_op(state_end, op, wire_to_bit, max_supp=1024)
        if state_end is None:
            break

    # Mode D2: Whole sparse state-prep prefix tree (when pruned |supp| <= 64 with tail < 1e-12)
    if state_end is not None:
        tail2 = sum(a.real ** 2 + a.imag ** 2 for a in state_end.values() if abs(a) <= 1e-13)
        state_clean = (
            {b: a for b, a in state_end.items() if abs(a) > 1e-13}
            if math.sqrt(tail2) < 1e-12
            else state_end
        )
        if 0 < len(state_clean) <= 64:
            orig_cost = _block_cost_key(prefix_ops)
            res_d2 = _try_sparse_stateprep_tree(wires, state_clean, wire_to_bit, orig_cost)
            if res_d2 is not None:
                new_prefix, g_fix = res_d2
                # Strictly verify against unpruned state_end (< 1e-11)!
                sim_chk: Optional[Dict[int, complex]] = {0: 1.0 + 0.0j}
                for cop in new_prefix:
                    sim_chk = _sim_sparse_op(sim_chk, cop, wire_to_bit, max_supp=1024)
                    if sim_chk is None:
                        break
                if sim_chk is not None:
                    g_fix_exact = _align_and_verify_sparse_state(sim_chk, state_end, tol=1e-11)
                    if g_fix_exact is not None:
                        new_scalar = scalar.add_phase(g_fix_exact) if g_fix_exact != 0 else scalar
                        _record(
                            trace,
                            "support_quotient_stateprep_tree",
                            qubits=len(wires),
                            supp=len(state_clean),
                            old_2q=orig_cost[0],
                            new_2q=_block_cost_key(new_prefix)[0],
                            old_nc=orig_cost[1],
                            new_nc=_block_cost_key(new_prefix)[1],
                        )
                        return new_prefix + tail_ops, new_scalar, True

    # Mode D1: Per-block support-quotient reduction on sparse single-target multiplexers!
    out_ops: List[LMOp] = []
    cur_state: Optional[Dict[int, complex]] = {0: 1.0 + 0.0j}
    changed = False
    i = 0
    m_pre = len(prefix_ops)

    while i < m_pre:
        if cur_state is None:
            out_ops.extend(prefix_ops[i:])
            break

        op = prefix_ops[i]
        # Detect contiguous single-target multiplexer block starting at CX(*, targ) with >= 3 CXs
        if op.kind == "CX":
            targ = op.other
            j = i
            cx_n = 0
            ctrls_set: Set[str] = set()
            while j < m_pre:
                oj = prefix_ops[j]
                if oj.kind == "CX" and oj.other == targ:
                    cx_n += 1
                    ctrls_set.add(oj.wire)
                    j += 1
                elif oj.kind == "CZ" and (oj.wire == targ or oj.other == targ):
                    cx_n += 1
                    ctrls_set.add(oj.other if oj.wire == targ else oj.wire)
                    j += 1
                elif oj.kind in ("Z", "X", "H") and oj.wire == targ:
                    j += 1
                else:
                    break

            if cx_n >= 4 and 2 <= len(ctrls_set) <= 9:
                block_ops = prefix_ops[i:j]
                tbit = 1 << wire_to_bit[targ]
                fact = _factor_unentangled_wire(cur_state, tbit)
                if fact is not None:
                    (p0, p1), state_rest = fact
                    ctrl_ws = sorted(ctrls_set, key=lambda w: wire_to_bit[w])
                    k_c = len(ctrl_ws)
                    # Project state_rest onto ctrl_ws (prune float64 dust <= 1e-13 if tail < 1e-12)
                    x_weight2_all: Dict[int, float] = {}
                    for b_rest, amp in state_rest.items():
                        xv = 0
                        for ci, cw in enumerate(ctrl_ws):
                            if b_rest & (1 << wire_to_bit[cw]):
                                xv |= 1 << ci
                        x_weight2_all[xv] = x_weight2_all.get(xv, 0.0) + (amp.real ** 2 + amp.imag ** 2)

                    dust_tail2 = sum(w2 for w2 in x_weight2_all.values() if w2 <= 1e-26)
                    if math.sqrt(dust_tail2) < 1e-12:
                        x_weight2 = {xv: w2 for xv, w2 in x_weight2_all.items() if w2 > 1e-26}
                    else:
                        x_weight2 = x_weight2_all

                    xs = sorted(x_weight2.keys())
                    if 0 < len(xs) < (1 << k_c) and len(xs) <= 128:
                        # Compute exact target state after block for each x in xs
                        vs_x: Dict[int, Tuple[complex, complex]] = {}
                        c_to_idx = {cw: ci for ci, cw in enumerate(ctrl_ws)}
                        for xv in xs:
                            v = (p0, p1)
                            for bop in block_ops:
                                bk = bop.kind
                                if bk == "CX":
                                    if (xv >> c_to_idx[bop.wire]) & 1:
                                        v = (v[1], v[0])
                                elif bk == "CZ":
                                    cw = bop.other if bop.wire == targ else bop.wire
                                    if (xv >> c_to_idx[cw]) & 1:
                                        v = (v[0], -v[1])
                                else:
                                    v = _mv2(_op_mat2(bop), v)
                            vs_x[xv] = v

                        # Compute exact reference state after block
                        state_after_orig: Optional[Dict[int, complex]] = cur_state
                        for bop in block_ops:
                            state_after_orig = _sim_sparse_op(state_after_orig, bop, wire_to_bit, max_supp=1024)
                            if state_after_orig is None:
                                break

                        if state_after_orig is not None:
                            orig_b_cost = _block_cost_key(block_ops)
                            # Reference global phase from heaviest reachable x
                            x_heavy = max(xs, key=lambda xv: x_weight2[xv])
                            vh = vs_x[x_heavy]
                            g_ref = cmath.phase(vh[0] if abs(vh[0]) >= abs(vh[1]) else vh[1])
                            g_ref_inv = cmath.exp(-1j * g_ref)

                            # Build 1Q gate mapping |p_t> -> |+>_t (and |p_t> -> |0>_t)
                            u_to_0 = (p0.conjugate(), p1.conjugate(), -p1, p0)
                            u_to_plus = _mm2(_MAT2_H, u_to_0)
                            eu_plus = _best_euler_1q_ops(targ, u_to_plus)

                            if eu_plus is not None:
                                prep_to_plus_ops = eu_plus[0]
                                # Try signed real mry (fitting real parts after e^{-i g_ref})
                                thetas = []
                                for xv in xs:
                                    v0_a = vs_x[xv][0] * g_ref_inv
                                    v1_a = vs_x[xv][1] * g_ref_inv
                                    r0_s = v0_a.real
                                    r1_s = v1_a.real
                                    # If purely imaginary or near-zero real, fall back to magnitude sign
                                    if abs(r0_s) < 1e-12 and abs(r1_s) < 1e-12:
                                        r0_s, r1_s = abs(v0_a), abs(v1_a)
                                    thetas.append(2.0 * math.atan2(r1_s, r0_s) / math.pi)

                                w_mry = _solve_walsh_on_support(k_c, xs, thetas, mod=4.0, free_start=True, end_mask=0)
                                if w_mry is not None:
                                    cand_ops = list(prep_to_plus_ops) + _synth_mry_from_walsh(
                                        ctrl_ws, targ, w_mry, emit_prep=False
                                    )
                                    # Simulate candidate mry on cur_state
                                    st_cand: Optional[Dict[int, complex]] = cur_state
                                    for cop in cand_ops:
                                        st_cand = _sim_sparse_op(st_cand, cop, wire_to_bit, max_supp=1024)
                                        if st_cand is None:
                                            break
                                    if st_cand is not None:
                                        g_fix = _align_and_verify_sparse_state(st_cand, state_after_orig, tol=1e-11)
                                        if g_fix is None and _block_cost_key(cand_ops)[0] < orig_b_cost[0]:
                                            all_k = set(st_cand.keys()) | set(state_after_orig.keys())
                                            ov_c = sum(st_cand.get(b, 0j).conjugate() * state_after_orig.get(b, 0j) for b in all_k)
                                            if abs(ov_c) > 1e-12:
                                                gp_c = ov_c / abs(ov_c)
                                                err_cur = math.sqrt(
                                                    sum(
                                                        abs(gp_c * st_cand.get(b, 0j) - state_after_orig.get(b, 0j)) ** 2
                                                        for b in all_k
                                                    )
                                                )
                                                # Per-x weighted error
                                                x_err2: Dict[int, float] = {}
                                                for b in all_k:
                                                    xv = 0
                                                    for ci, cw in enumerate(ctrl_ws):
                                                        if b & (1 << wire_to_bit[cw]):
                                                            xv |= 1 << ci
                                                    d_c = gp_c * st_cand.get(b, 0j) - state_after_orig.get(b, 0j)
                                                    x_err2[xv] = x_err2.get(xv, 0.0) + (d_c.real ** 2 + d_c.imag ** 2)

                                                # Stage 1: Small-angle perpendicular mrx (`H; mrz; H`) on targ for sparse active states
                                                active_xs = [
                                                    xv for xv in xs
                                                    if x_weight2[xv] > 1e-10 or x_err2.get(xv, 0.0) > 1e-24
                                                ]
                                                if 1 <= len(active_xs) <= 32 and _block_cost_key(cand_ops)[0] + len(active_xs) <= orig_b_cost[0] + 4:
                                                    eps_map: Dict[int, float] = {}
                                                    perp_w_map: Dict[int, float] = {}
                                                    for xv in active_xs:
                                                        v = (p0, p1)
                                                        for cop in cand_ops:
                                                            ck = cop.kind
                                                            if ck == "CX":
                                                                if (xv >> c_to_idx[cop.wire]) & 1:
                                                                    v = (v[1], v[0])
                                                            elif ck == "CZ":
                                                                cw = cop.other if cop.wire == targ else cop.wire
                                                                if (xv >> c_to_idx[cw]) & 1:
                                                                    v = (v[0], -v[1])
                                                            else:
                                                                v = _mv2(_op_mat2(cop), v)
                                                        vc0, vc1 = v[0] * gp_c, v[1] * gp_c
                                                        vo0, vo1 = vs_x[xv][0], vs_x[xv][1]
                                                        ov_x = vc0.conjugate() * vo0 + vc1.conjugate() * vo1
                                                        if abs(ov_x) <= 1e-12:
                                                            eps_map[xv] = 0.0
                                                            perp_w_map[xv] = 0.0
                                                            continue
                                                        gp_x = ov_x / abs(ov_x)
                                                        d0, d1 = vo0 - gp_x * vc0, vo1 - gp_x * vc1
                                                        perp_w_map[xv] = math.sqrt(x_weight2[xv] * (abs(d0) ** 2 + abs(d1) ** 2))
                                                        tx0, tx1 = -0.5j * gp_x * vc1, -0.5j * gp_x * vc0
                                                        dot_tc = (gp_x * vc0).conjugate() * tx0 + (gp_x * vc1).conjugate() * tx1
                                                        txp0 = tx0 - dot_tc * (gp_x * vc0)
                                                        txp1 = tx1 - dot_tc * (gp_x * vc1)
                                                        n2 = abs(txp0) ** 2 + abs(txp1) ** 2
                                                        if n2 > 0.025:
                                                            eps_map[xv] = (txp0.conjugate() * d0 + txp1.conjugate() * d1).real / n2
                                                        else:
                                                            eps_map[xv] = 0.0

                                                    max_abs_eps = max((abs(v) for v in eps_map.values()), default=0.0)
                                                    max_perp = max(perp_w_map.values(), default=0.0)
                                                    if max_perp > 1e-12 and 0.0 < max_abs_eps < 0.05:
                                                        mrx_xs = sorted(
                                                            xv for xv in active_xs
                                                            if math.sqrt(x_weight2[xv]) * max_abs_eps > 1e-12 or perp_w_map[xv] > 1e-12
                                                        )
                                                        if 1 <= len(mrx_xs) <= 32:
                                                            w_mrx = _solve_walsh_on_support(
                                                                k_c,
                                                                mrx_xs,
                                                                [eps_map[xv] / math.pi for xv in mrx_xs],
                                                                mod=2.0,
                                                                is_diag=False,
                                                            )
                                                            if w_mrx is not None:
                                                                mrz_part, _ = _synth_mrz_from_walsh(ctrl_ws, targ, w_mrx)
                                                                if mrz_part:
                                                                    mrx_ops = [LMOp(kind="H", wire=targ)] + mrz_part + [LMOp(kind="H", wire=targ)]
                                                                    cand_mrx = cand_ops + mrx_ops
                                                                    if _block_cost_key(cand_mrx)[0] < orig_b_cost[0]:
                                                                        st_mrx: Optional[Dict[int, complex]] = st_cand
                                                                        for mop in mrx_ops:
                                                                            st_mrx = _sim_sparse_op(st_mrx, mop, wire_to_bit, max_supp=1024)
                                                                            if st_mrx is None:
                                                                                break
                                                                        if st_mrx is not None:
                                                                            ak2 = set(st_mrx.keys()) | set(state_after_orig.keys())
                                                                            ov2 = sum(st_mrx.get(b, 0j).conjugate() * state_after_orig.get(b, 0j) for b in ak2)
                                                                            if abs(ov2) > 1e-12:
                                                                                gp2 = ov2 / abs(ov2)
                                                                                err_mrx = math.sqrt(
                                                                                    sum(
                                                                                        abs(gp2 * st_mrx.get(b, 0j) - state_after_orig.get(b, 0j)) ** 2
                                                                                        for b in ak2
                                                                                    )
                                                                                )
                                                                                if err_mrx < err_cur:
                                                                                    cand_ops = cand_mrx
                                                                                    st_cand = st_mrx
                                                                                    err_cur = err_mrx
                                                                                    g_fix = _align_and_verify_sparse_state(st_cand, state_after_orig, tol=1e-11)

                                                # Stage 2: Exact protected weighted-residual diagonal phase correction on C
                                                if g_fix is None and _block_cost_key(cand_ops)[0] < orig_b_cost[0]:
                                                    all_k = set(st_cand.keys()) | set(state_after_orig.keys())
                                                    ov_c = sum(st_cand.get(b, 0j).conjugate() * state_after_orig.get(b, 0j) for b in all_k)
                                                    if abs(ov_c) > 1e-12:
                                                        gp_c = ov_c / abs(ov_c)
                                                        x_ov: Dict[int, complex] = {}
                                                        x_err2 = {}
                                                        for b in all_k:
                                                            xv = 0
                                                            for ci, cw in enumerate(ctrl_ws):
                                                                if b & (1 << wire_to_bit[cw]):
                                                                    xv |= 1 << ci
                                                            a_c = gp_c * st_cand.get(b, 0j)
                                                            a_o = state_after_orig.get(b, 0j)
                                                            x_ov[xv] = x_ov.get(xv, 0j) + a_c.conjugate() * a_o
                                                            d_c = a_c - a_o
                                                            x_err2[xv] = x_err2.get(xv, 0.0) + (d_c.real ** 2 + d_c.imag ** 2)
                                                        ph_map = {
                                                            xv: cmath.phase(ov_v)
                                                            for xv, ov_v in x_ov.items()
                                                            if abs(ov_v) > 1e-14
                                                        }
                                                        max_abs_ph = max(
                                                            (abs(ph_map[xv]) for xv in xs if xv in ph_map and x_err2.get(xv, 0.0) > 1e-24),
                                                            default=0.0,
                                                        )
                                                        if max_abs_ph > 1e-14:
                                                            err_xs = sorted(
                                                                xv for xv in xs
                                                                if xv in ph_map
                                                                and (
                                                                    math.sqrt(x_err2.get(xv, 0.0)) > 1e-12
                                                                    or math.sqrt(x_weight2[xv]) * max_abs_ph > 1e-12
                                                                )
                                                            )
                                                            if 1 <= len(err_xs) <= 32 and len(err_xs) < orig_b_cost[0]:
                                                                err_phs = [ph_map[xv] / math.pi for xv in err_xs]
                                                                w_fix = _solve_walsh_on_support(k_c, err_xs, err_phs, mod=2.0, is_diag=True)
                                                                if w_fix is not None:
                                                                    fix_ops = _synth_diag_from_walsh(ctrl_ws, w_fix)
                                                                    cand_ops2 = cand_ops + fix_ops
                                                                    if _block_cost_key(cand_ops2) < orig_b_cost:
                                                                        st_cand2: Optional[Dict[int, complex]] = st_cand
                                                                        for fop in fix_ops:
                                                                            st_cand2 = _sim_sparse_op(st_cand2, fop, wire_to_bit, max_supp=1024)
                                                                            if st_cand2 is None:
                                                                                break
                                                                        if st_cand2 is not None:
                                                                            g_fix2 = _align_and_verify_sparse_state(st_cand2, state_after_orig, tol=1e-11)
                                                                            if g_fix2 is not None:
                                                                                cand_ops = cand_ops2
                                                                                st_cand = st_cand2
                                                                                g_fix = g_fix2

                                        if g_fix is not None and _block_cost_key(cand_ops) < orig_b_cost:
                                            out_ops.extend(cand_ops)
                                            if g_fix != 0:
                                                scalar = scalar.add_phase(g_fix)
                                            cur_state = state_after_orig
                                            changed = True
                                            _record(
                                                trace,
                                                "support_quotient_mux_collapse",
                                                target=targ,
                                                ctrls=k_c,
                                                supp=len(xs),
                                                old_2q=orig_b_cost[0],
                                                new_2q=_block_cost_key(cand_ops)[0],
                                                old_nc=orig_b_cost[1],
                                                new_nc=_block_cost_key(cand_ops)[1],
                                            )
                                            i = j
                                            continue

                # Could not optimize block: emit original block and advance state
                for bop in block_ops:
                    out_ops.append(bop)
                    if cur_state is not None:
                        cur_state = _sim_sparse_op(cur_state, bop, wire_to_bit, max_supp=1024)
                i = j
                continue

        out_ops.append(op)
        cur_state = _sim_sparse_op(cur_state, op, wire_to_bit, max_supp=1024)
        i += 1

    if not changed:
        return list(ops_in), scalar, False
    return out_ops + tail_ops, scalar, True


def pass_boundary_copy_and_stateprep(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """G1: Bidirectional boundary COPY, Euler Ry-canonical flip, stabilizer cone,
    and non-unitary phase-gadget fusion/synthesis in a tight fixed-point loop with G0."""
    any_changed = False
    cur, ch0 = pass_seed_norm(circ, trace)
    if ch0:
        any_changed = True

    ops = list(cur.ops)
    scalar = cur.scalar

    for _ in range(12):
        round_changed = False

        ops, scalar, ch = _boundary_forward_pass(ops, scalar, trace)
        if ch:
            round_changed = True

        ops, scalar, ch = _boundary_backward_pass(ops, scalar, trace)
        if ch:
            round_changed = True

        ops, ch = _bell_gadget_color_change_pass(ops, trace)
        if ch:
            round_changed = True
            ops, scalar, _ = _seed_norm_single_sweep(ops, scalar, trace)

        ops, scalar, ch = _ry_canonical_euler_flip_pass(ops, scalar, trace)
        if ch:
            round_changed = True
            ops, scalar, _ = _seed_norm_single_sweep(ops, scalar, trace)
            ops, scalar, _ = _boundary_forward_pass(ops, scalar, trace)

        ops, scalar, ch = _general_xzx_mux_align_pass(ops, scalar, trace)
        if ch:
            round_changed = True
            ops, scalar, _ = _seed_norm_single_sweep(ops, scalar, trace)
            ops, scalar, _ = _boundary_forward_pass(ops, scalar, trace)

        ops, scalar, ch = _stabilizer_and_phase_poly_pass(cur, ops, scalar, trace)
        if ch:
            round_changed = True

        if round_changed:
            any_changed = True
            for _ in range(8):
                ops, scalar, chs = _seed_norm_single_sweep(ops, scalar, trace)
                if not chs:
                    break
        else:
            break

    # Run bounded O(1)/sparse-support Support-Quotient StatePrep & Multiplexer pass once after local convergence
    ops, scalar, ch_sq = _support_quotient_stateprep_pass(cur, ops, scalar, trace)
    if ch_sq:
        any_changed = True
        for _ in range(4):
            r_ch = False
            ops, scalar, c1 = _boundary_forward_pass(ops, scalar, trace)
            if c1:
                r_ch = True
            ops, scalar, c2 = _seed_norm_single_sweep(ops, scalar, trace)
            if c2:
                r_ch = True
            ops, scalar, c3 = _stabilizer_and_phase_poly_pass(cur, ops, scalar, trace)
            if c3:
                r_ch = True
            if not r_ch:
                break

    if not any_changed:
        return circ, False
    return _rebuild(cur, ops, scalar=scalar), True


# ---------------------------------------------------------------------------
# G2: Exact ZX_ground Pruning & Deferred-to-Eager Measurement Commutation
# ---------------------------------------------------------------------------

def _ground_prune_sweep(
    circ: LinearMapCircuit,
    ops_in: Sequence[LMOp],
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], bool]:
    """O(|ops|) dead-bit -> DISCARD, H/Z/X into MZ/MX, backward DISCARD cone, and Z/X-dephasing."""
    changed = False
    ops: List[Optional[LMOp]] = list(ops_in)
    n = len(ops)
    if n == 0:
        return [], False

    # 1. Dead private measurement -> DISCARD
    used_bits = _used_raw_bits(ops_in, circ.classical_outputs, circ.classical_map)
    for i, op in enumerate(ops):
        if op is not None and op.kind in ("MZ", "MX") and op.other not in used_bits:
            ops[i] = LMOp(kind="DISCARD", wire=op.wire)
            changed = True
            _record(trace, "dead_meas_to_discard", bit=op.other, wire=op.wire)

    # 2. Backward causal-cone pruning into DISCARD + H/Z/X absorption into MZ/MX
    discard_idx: Dict[str, int] = {}
    meas_idx: Dict[str, int] = {}
    for i in range(n - 1, -1, -1):
        op = ops[i]
        if op is None:
            continue
        kind = op.kind
        w = op.wire

        if kind == "DISCARD":
            discard_idx[w] = i
            meas_idx.pop(w, None)
            continue

        if kind in ("MZ", "MX"):
            meas_idx[w] = i
            discard_idx.pop(w, None)
            continue

        if kind in ("Z", "X", "H"):
            if w in discard_idx:
                ops[i] = None
                changed = True
                _record(trace, "discard_1q", kind=kind, wire=w)
                continue
            midx = meas_idx.get(w)
            if midx is not None:
                mop = ops[midx]
                assert mop is not None
                if kind == "H" and op.cond is None:
                    new_mk = "MX" if mop.kind == "MZ" else "MZ"
                    ops[midx] = LMOp(kind=new_mk, wire=w, other=mop.other)
                    ops[i] = None
                    changed = True
                    _record(trace, "h_into_meas", old=mop.kind, new=new_mk, wire=w)
                    continue
                if kind == "Z" and mop.kind == "MZ":
                    # <m| Z(a) = e^{i*pi*a*m} <m| (per-branch global phase cancels in Choi!)
                    ops[i] = None
                    changed = True
                    _record(trace, "drop_z_before_mz", wire=w)
                    continue
                if kind == "X" and mop.kind == "MX":
                    ops[i] = None
                    changed = True
                    _record(trace, "drop_x_before_mx", wire=w)
                    continue
                meas_idx.pop(w, None)
            continue

        if kind in ("PZ", "PX"):
            didx = discard_idx.pop(w, None)
            if didx is not None:
                ops[i] = None
                ops[didx] = None
                changed = True
                _record(trace, "discard_prep", kind=kind, wire=w)
                continue
            meas_idx.pop(w, None)
            continue

        if kind in ("CX", "CZ"):
            w1, w2 = op.wire, op.other
            if w1 in discard_idx and w2 in discard_idx:
                ops[i] = None
                changed = True
                _record(trace, "discard_2q_both", kind=kind, a=w1, b=w2)
                continue
            discard_idx.pop(w1, None)
            discard_idx.pop(w2, None)
            meas_idx.pop(w1, None)
            meas_idx.pop(w2, None)
            continue

        discard_idx.pop(w, None)
        meas_idx.pop(w, None)

    compact = [op for op in ops if op is not None]
    if not compact:
        return [], changed

    # 3. Exact Z-dephasing & X-dephasing ancilla elimination in O(|ops|)
    # First compute per-op-index wire_z_safe and wire_x_safe in one backward sweep
    m = len(compact)
    wire_z_safe: Dict[str, bool] = {w: False for w in circ.outputs}
    wire_x_safe: Dict[str, bool] = {w: False for w in circ.outputs}
    # z_safe_after[idx] = whether partner wire of op[idx] is Z-safe AFTER op[idx]
    # x_safe_after[idx] = whether partner wire of op[idx] is X-safe AFTER op[idx]
    z_safe_after: List[bool] = [False] * m
    x_safe_after: List[bool] = [False] * m

    for i in range(m - 1, -1, -1):
        op = compact[i]
        kind = op.kind
        w = op.wire
        if kind == "DISCARD":
            wire_z_safe[w] = True
            wire_x_safe[w] = True
        elif kind == "MZ":
            wire_z_safe[w] = True
            wire_x_safe[w] = False
        elif kind == "MX":
            wire_z_safe[w] = False
            wire_x_safe[w] = True
        elif kind == "POST_Z":
            wire_z_safe[w] = op.phase.is_const() and op.phase.offset in (0, 1)
            wire_x_safe[w] = False
        elif kind == "POST_X":
            wire_z_safe[w] = False
            wire_x_safe[w] = op.phase.is_const() and op.phase.offset in (0, 1)
        elif kind == "Z":
            wire_x_safe[w] = False
        elif kind == "X":
            wire_z_safe[w] = False
        elif kind == "H":
            if op.cond is None:
                zs = wire_z_safe.get(w, False)
                xs = wire_x_safe.get(w, False)
                wire_z_safe[w] = xs
                wire_x_safe[w] = zs
            else:
                wire_z_safe[w] = False
                wire_x_safe[w] = False
        elif kind == "CZ":
            u, v = op.wire, op.other
            z_safe_after[i] = wire_z_safe.get(u, False) and wire_z_safe.get(v, False)
            # Also store per-wire: we will check the partner wire specifically below
            # Store bitmask in z_safe_after via separate per-wire check:
            # Actually record (u_z_safe, v_z_safe) lazily:
            z_safe_after[i] = True  # placeholder; handled below with two arrays
            wire_x_safe[u] = False
            wire_x_safe[v] = False
        elif kind == "CX":
            c, t = op.wire, op.other
            z_safe_after[i] = wire_z_safe.get(c, False)
            x_safe_after[i] = wire_x_safe.get(t, False)
            wire_z_safe[t] = False
            wire_x_safe[c] = False
        elif kind in ("PZ", "PX"):
            wire_z_safe.pop(w, None)
            wire_x_safe.pop(w, None)

    # Re-record exact per-wire safety after CZ (needed for PX(a); CZ(c, a); DISCARD(a))
    cz_u_zsafe: Dict[int, bool] = {}
    cz_v_zsafe: Dict[int, bool] = {}
    if any(op.kind == "CZ" for op in compact):
        wz: Dict[str, bool] = {w: False for w in circ.outputs}
        wx: Dict[str, bool] = {w: False for w in circ.outputs}
        for i in range(m - 1, -1, -1):
            op = compact[i]
            k = op.kind
            w = op.wire
            if k == "DISCARD":
                wz[w] = True
                wx[w] = True
            elif k == "MZ":
                wz[w] = True
                wx[w] = False
            elif k == "MX":
                wz[w] = False
                wx[w] = True
            elif k == "POST_Z":
                wz[w] = op.phase.is_const() and op.phase.offset in (0, 1)
                wx[w] = False
            elif k == "POST_X":
                wz[w] = False
                wx[w] = op.phase.is_const() and op.phase.offset in (0, 1)
            elif k == "Z":
                wx[w] = False
            elif k == "X":
                wz[w] = False
            elif k == "H":
                if op.cond is None:
                    wz[w], wx[w] = wx.get(w, False), wz.get(w, False)
                else:
                    wz[w] = wx[w] = False
            elif k == "CZ":
                cz_u_zsafe[i] = wz.get(op.wire, False)
                cz_v_zsafe[i] = wz.get(op.other, False)
                wx[op.wire] = False
                wx[op.other] = False
            elif k == "CX":
                wz[op.other] = False
                wx[op.wire] = False

    # Inspect every internal wire that starts with PZ(0/1) or PX(0/1) and ends with DISCARD
    wire_ops, _ = _build_wire_lists(compact)
    del_indices: Set[int] = set()
    for w, idxs in wire_ops.items():
        if len(idxs) < 3:
            continue
        first_op = compact[idxs[0]]
        last_op = compact[idxs[-1]]
        if last_op.kind != "DISCARD":
            continue
        if not (first_op.kind in ("PZ", "PX") and first_op.phase.is_const() and first_op.phase.offset in (0, 1)):
            continue

        # Check Z-dephasing ancilla:
        #   (A) PZ(w, 0/1); only {CX(c, w) with c Z-safe, X(w, *)}; DISCARD(w)
        #   (B) PX(w, 0/1); only {CZ(c, w) with c Z-safe, Z(w, *)}; DISCARD(w)
        if first_op.kind == "PZ":
            ok = True
            for idx in idxs[1:-1]:
                op = compact[idx]
                if op.kind == "X" and op.wire == w:
                    continue
                if op.kind == "CX" and op.other == w and op.cond is None and z_safe_after[idx]:
                    continue
                ok = False
                break
            if ok:
                del_indices.update(idxs)
                changed = True
                _record(trace, "absorb_z_dephasing_ancilla", ancilla=w, ops=len(idxs))
                continue

        if first_op.kind == "PX":
            # Case (B): Z-dephasing via CZ
            ok_z = True
            for idx in idxs[1:-1]:
                op = compact[idx]
                if op.kind == "Z" and op.wire == w:
                    continue
                if op.kind == "CZ" and op.cond is None:
                    partner_safe = cz_v_zsafe[idx] if op.wire == w else cz_u_zsafe[idx]
                    if partner_safe:
                        continue
                ok_z = False
                break
            if ok_z:
                del_indices.update(idxs)
                changed = True
                _record(trace, "absorb_z_dephasing_cz_ancilla", ancilla=w, ops=len(idxs))
                continue

            # Case (C): X-dephasing via CX(w, t) with t X-safe
            ok_x = True
            for idx in idxs[1:-1]:
                op = compact[idx]
                if op.kind == "Z" and op.wire == w:
                    continue
                if op.kind == "CX" and op.wire == w and op.cond is None and x_safe_after[idx]:
                    continue
                ok_x = False
                break
            if ok_x:
                del_indices.update(idxs)
                changed = True
                _record(trace, "absorb_x_dephasing_ancilla", ancilla=w, ops=len(idxs))
                continue

    if del_indices:
        compact = [op for idx, op in enumerate(compact) if idx not in del_indices]

    return compact, changed


def _check_1wire_clifford_absorb(
    ops: Sequence[Optional[LMOp]],
    wire_ops: Dict[str, List[int]],
    w: str,
    after_pos: int,
    pauli_x: bool,
    pauli_z: bool,
) -> Tuple[bool, Optional[str]]:
    """Check if Pauli (X^px, Z^pz)^b injected on wire `w` immediately after `after_pos`
    is completely absorbed along a 1-wire Clifford tail into DISCARD / MZ / MX.

    Returns `(absorbable, flipped_meas_bit_or_None)`.
    If `absorbable` is True and `flipped_meas_bit_or_None` is None, the Pauli is absorbed
    for FREE (no classical_map change). If `flipped_meas_bit_or_None` is `m2`, it is absorbed
    by substituting `m2 -> m2 XOR b`.
    """
    px, pz = pauli_x, pauli_z
    lst = wire_ops[w]
    n = len(lst)
    p = after_pos + 1
    while p < n:
        idx = lst[p]
        p += 1
        op = ops[idx]
        if op is None:
            continue
        k = op.kind
        if k == "DISCARD":
            return True, None
        if k == "MZ":
            return True, (op.other if px else None)
        if k == "MX":
            return True, (op.other if pz else None)
        if k == "H" and op.cond is None:
            px, pz = pz, px
            continue
        if k == "Z":
            if not px:
                continue
            if op.cond is None and op.phase.is_const():
                off = op.phase.offset
                if off == 1:
                    continue
                if off in (_HALF, _THREE_HALVES):
                    # X; S -> S; Z; X (flips pz ^= px)
                    pz = pz ^ px
                    continue
            return False, None
        if k == "X":
            if not pz:
                continue
            if op.cond is None and op.phase.is_const():
                off = op.phase.offset
                if off == 1:
                    continue
                if off in (_HALF, _THREE_HALVES):
                    px = px ^ pz
                    continue
            return False, None
        if k == "CX":
            # Commutes iff X is not on control and Z is not on target
            if op.wire == w and not px:
                continue
            if op.other == w and not pz:
                continue
            return False, None
        if k == "CZ":
            if not px:
                continue
            return False, None
        return False, None
    return False, None


def _apply_bit_subst_to_ops_and_cmap(
    ops: Sequence[Optional[LMOp]],
    classical_map: Dict[str, AffineBit],
    bit_subst: Dict[str, AffineBit],
) -> Tuple[List[LMOp], Dict[str, AffineBit]]:
    if not bit_subst:
        return [op for op in ops if op is not None], dict(classical_map)
    new_ops: List[LMOp] = []
    for op in ops:
        if op is None:
            continue
        ph = op.phase.substitute(bit_subst) if (op.phase.bits or op.phase.sign_bits) else op.phase
        cond = op.cond.substitute(bit_subst) if (op.cond is not None and op.cond.bits) else op.cond
        if ph is not op.phase or cond is not op.cond:
            new_ops.append(LMOp(kind=op.kind, wire=op.wire, other=op.other, phase=ph, cond=cond))
        else:
            new_ops.append(op)
    new_cmap = {c: ab.substitute(bit_subst) for c, ab in classical_map.items()}
    return new_ops, new_cmap


def _eager_meas_commute_sweep(
    circ: LinearMapCircuit,
    ops_in: Sequence[LMOp],
    classical_map: Dict[str, AffineBit],
    ff_allowed: bool,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], Dict[str, AffineBit], bool]:
    """O(|ops|) deferred-to-eager measurement commutation (CX/CZ before MZ/MX).

    When `ff_allowed=False`, fires ONLY when the spawned Pauli X^b / Z^b is
    immediately absorbed into DISCARD or MZ/MX (classical_map) with ZERO net feedforward!
    """
    n = len(ops_in)
    if n < 2:
        return list(ops_in), dict(classical_map), False

    ops: List[Optional[LMOp]] = list(ops_in)
    wire_ops, pos_in_wire = _build_wire_lists(ops_in)
    repl: Dict[int, List[LMOp]] = {}
    bit_subst: Dict[str, AffineBit] = {}
    changed = False

    def _subst_compose(old_bit: str, flip_bit: str) -> None:
        # Substitute old_bit -> old_bit XOR flip_bit (respecting existing substitutions!)
        rhs = AffineBit(0, frozenset({old_bit, flip_bit}))
        # Compose into existing bit_subst values if any reference old_bit
        single = {old_bit: rhs}
        for k in list(bit_subst.keys()):
            if old_bit in bit_subst[k].bits:
                bit_subst[k] = bit_subst[k].substitute(single)
        if old_bit in bit_subst:
            bit_subst[old_bit] = bit_subst[old_bit] ^ AffineBit(0, frozenset({flip_bit}))
        else:
            bit_subst[old_bit] = rhs

    # Track wires/ops already rewritten in this sweep to avoid conflicting edits on same tail
    touched_tails: Set[str] = set()

    for i in range(n):
        op = ops[i]
        if op is None or op.cond is not None:
            continue
        kind = op.kind
        if kind not in ("CX", "CZ"):
            continue

        if kind == "CX":
            c, t = op.wire, op.other
            # Candidate A: CX(c, t) immediately before MZ(c, b) -> MZ(c, b); X(t)^b
            nxt_c_idx, _ = _next_active_on_wire(ops, wire_ops, c, pos_in_wire[(i, c)])
            if nxt_c_idx >= 0:
                mc = ops[nxt_c_idx]
                if mc is not None and mc.kind == "MZ":
                    b = mc.other
                    if ff_allowed:
                        ops[nxt_c_idx] = None
                        repl[i] = [
                            mc,
                            LMOp(kind="X", wire=t, phase=AffinePhase(Fraction(0), frozenset({b}))),
                        ]
                        ops[i] = None
                        changed = True
                        _record(trace, "eager_cx_mz", ctrl=c, targ=t, bit=b)
                        continue
                    elif t not in touched_tails:
                        ok, flip_m = _check_1wire_clifford_absorb(
                            ops, wire_ops, t, pos_in_wire[(i, t)], pauli_x=True, pauli_z=False
                        )
                        if ok:
                            ops[nxt_c_idx] = None
                            repl[i] = [mc]
                            ops[i] = None
                            if flip_m is not None:
                                _subst_compose(flip_m, b)
                            touched_tails.add(t)
                            changed = True
                            _record(trace, "eager_cx_mz_noff_absorb", ctrl=c, targ=t, bit=b, flip=flip_m)
                            continue

            # Candidate B: CX(c, t) immediately before MX(t, b) -> MX(t, b); Z(c)^b
            nxt_t_idx, _ = _next_active_on_wire(ops, wire_ops, t, pos_in_wire[(i, t)])
            if nxt_t_idx >= 0:
                mt = ops[nxt_t_idx]
                if mt is not None and mt.kind == "MX":
                    b = mt.other
                    if ff_allowed:
                        ops[nxt_t_idx] = None
                        repl[i] = [
                            mt,
                            LMOp(kind="Z", wire=c, phase=AffinePhase(Fraction(0), frozenset({b}))),
                        ]
                        ops[i] = None
                        changed = True
                        _record(trace, "eager_cx_mx", ctrl=c, targ=t, bit=b)
                        continue
                    elif c not in touched_tails:
                        ok, flip_m = _check_1wire_clifford_absorb(
                            ops, wire_ops, c, pos_in_wire[(i, c)], pauli_x=False, pauli_z=True
                        )
                        if ok:
                            ops[nxt_t_idx] = None
                            repl[i] = [mt]
                            ops[i] = None
                            if flip_m is not None:
                                _subst_compose(flip_m, b)
                            touched_tails.add(c)
                            changed = True
                            _record(trace, "eager_cx_mx_noff_absorb", ctrl=c, targ=t, bit=b, flip=flip_m)
                            continue

            # Candidate C (when ff_allowed): Phase-gadget sandwich CX(c,t); Z(t,p); CX(c,t)
            # immediately before MZ(c, m) OR MZ(t, m) -> MZ(m_w, m); Z(p_w, (-1)^m * p)!
            # Automatically synthesizes Griffiths-Niu semiclassical QFT (eliminating all CP CNOTs)!
            if ff_allowed and nxt_c_idx >= 0 and nxt_t_idx >= 0:
                zt = ops[nxt_t_idx]
                if (
                    zt is not None
                    and zt.kind == "Z"
                    and zt.cond is None
                    and zt.phase.is_const()
                    and not zt.phase.is_zero()
                ):
                    nxt_t2_idx, nxt_t2_pos = _next_active_on_wire(
                        ops, wire_ops, t, pos_in_wire[(nxt_t_idx, t)]
                    )
                    if nxt_t2_idx == nxt_c_idx:
                        cx2 = ops[nxt_c_idx]
                        if (
                            cx2 is not None
                            and cx2.kind == "CX"
                            and cx2.wire == c
                            and cx2.other == t
                            and cx2.cond is None
                        ):
                            m_idx = -1
                            m_op: Optional[LMOp] = None
                            p_w = ""
                            mc_after, _ = _next_active_on_wire(ops, wire_ops, c, pos_in_wire[(nxt_c_idx, c)])
                            if mc_after >= 0 and ops[mc_after] is not None and ops[mc_after].kind == "MZ":
                                m_idx = mc_after
                                m_op = ops[mc_after]
                                p_w = t
                            else:
                                mt_after, _ = _next_active_on_wire(ops, wire_ops, t, nxt_t2_pos)
                                if mt_after >= 0 and ops[mt_after] is not None and ops[mt_after].kind == "MZ":
                                    m_idx = mt_after
                                    m_op = ops[mt_after]
                                    p_w = c
                            if m_idx >= 0 and m_op is not None:
                                m_bit = m_op.other
                                ops[i] = None
                                ops[nxt_t_idx] = None
                                ops[nxt_c_idx] = None
                                ops[m_idx] = None
                                repl[i] = [
                                    m_op,
                                    LMOp(
                                        kind="Z",
                                        wire=p_w,
                                        phase=AffinePhase(offset=zt.phase.offset, sign_bits=frozenset({m_bit})),
                                    ),
                                ]
                                changed = True
                                _record(trace, "eager_phase_gadget_mz", meas=m_op.wire, partner=p_w, bit=m_bit)
                                continue
            continue

        if kind == "CZ":
            a, b_w = op.wire, op.other
            for m_wire, p_wire in ((a, b_w), (b_w, a)):
                nxt_m_idx, _ = _next_active_on_wire(ops, wire_ops, m_wire, pos_in_wire[(i, m_wire)])
                if nxt_m_idx >= 0:
                    mm = ops[nxt_m_idx]
                    if mm is not None and mm.kind == "MZ":
                        bit = mm.other
                        if ff_allowed:
                            ops[nxt_m_idx] = None
                            repl[i] = [
                                mm,
                                LMOp(kind="Z", wire=p_wire, phase=AffinePhase(Fraction(0), frozenset({bit}))),
                            ]
                            ops[i] = None
                            changed = True
                            _record(trace, "eager_cz_mz", meas=m_wire, partner=p_wire, bit=bit)
                            break
                        elif p_wire not in touched_tails:
                            ok, flip_m = _check_1wire_clifford_absorb(
                                ops, wire_ops, p_wire, pos_in_wire[(i, p_wire)], pauli_x=False, pauli_z=True
                            )
                            if ok:
                                ops[nxt_m_idx] = None
                                repl[i] = [mm]
                                ops[i] = None
                                if flip_m is not None:
                                    _subst_compose(flip_m, bit)
                                touched_tails.add(p_wire)
                                changed = True
                                _record(
                                    trace,
                                    "eager_cz_mz_noff_absorb",
                                    meas=m_wire,
                                    partner=p_wire,
                                    bit=bit,
                                    flip=flip_m,
                                )
                                break

    if not changed:
        return list(ops_in), dict(classical_map), False

    out_ops: List[Optional[LMOp]] = []
    for idx in range(n):
        if idx in repl:
            out_ops.extend(repl[idx])
        elif ops[idx] is not None:
            out_ops.append(ops[idx])

    final_ops, new_cmap = _apply_bit_subst_to_ops_and_cmap(out_ops, classical_map, bit_subst)
    return final_ops, new_cmap, True


def pass_ground_and_eager_meas(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    allow_feedforward: Optional[bool] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """G2: Exact ZX_ground pruning, Z/X-dephasing elimination, and eager measurement commutation."""
    any_changed = False
    cur = circ

    if any(op.kind in ("RESET_Z", "RESET_X") for op in cur.ops):
        cur = lower_resets(cur)
        any_changed = True
        _record(trace, "lower_resets")

    if allow_feedforward is None:
        orig_ff = compute_stats(cur)["feedforward_ops"]
        ff_allowed = (orig_ff > 0) or (cur.regime == "dynamic_unitary")
    else:
        ff_allowed = bool(allow_feedforward)

    ops = list(cur.ops)
    cmap = dict(cur.classical_map)
    scalar = cur.scalar

    for _ in range(10):
        round_changed = False
        tmp_circ = _rebuild(cur, ops, scalar=scalar, classical_map=cmap)
        ops, ch_g = _ground_prune_sweep(tmp_circ, ops, trace)
        if ch_g:
            round_changed = True

        tmp_circ = _rebuild(cur, ops, scalar=scalar, classical_map=cmap)
        ops, cmap, ch_e = _eager_meas_commute_sweep(tmp_circ, ops, cmap, ff_allowed, trace)
        if ch_e:
            round_changed = True

        if round_changed:
            any_changed = True
            ops, scalar, _ = _seed_norm_single_sweep(ops, scalar, trace)
        else:
            break

    if not any_changed:
        return circ, False
    return _rebuild(cur, ops, scalar=scalar, classical_map=cmap), True


# ---------------------------------------------------------------------------
# G3: Global O(|ops|) XOR-DAG Pauli-Frame Tracking & Classical-Map Absorption
# ---------------------------------------------------------------------------

def _pauli_frame_forward_sweep(
    circ: LinearMapCircuit,
    *,
    track_const_paulis: bool,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Single O(|ops|) forward Clifford Pauli-frame sweep with exact scalar & bit substitution.

    Canonical per-wire frame invariant: pending Pauli at frontier of wire `w` is
        circuit order:  X(w, x_frame[w]); Z(w, z_frame[w])
        matrix order:   Z^{z_frame[w]} X^{x_frame[w]}
    """
    ops_in = circ.ops
    if not ops_in:
        return circ, False

    x_frame: Dict[str, AffineBit] = {w: _ZERO_BIT for w in circ.inputs}
    z_frame: Dict[str, AffineBit] = {w: _ZERO_BIT for w in circ.inputs}
    # untouched_prep[w] = (out_idx, kind) if w was JUST allocated by PZ(0)/PX(0) and untouched since
    untouched_prep: Dict[str, Tuple[int, str]] = {}
    bit_subst: Dict[str, AffineBit] = {}
    bit_def_idx: Dict[str, int] = {}
    out_ops: List[LMOp] = []
    scalar = circ.scalar
    changed = False

    def _flush_wire(w: str) -> None:
        xf = x_frame.get(w, _ZERO_BIT)
        zf = z_frame.get(w, _ZERO_BIT)
        up = untouched_prep.pop(w, None)
        if up is not None:
            pidx, pkind = up
            if (
                pkind == "PZ"
                and zf.is_zero()
                and all(bit_def_idx.get(b, -1) < pidx for b in xf.bits)
            ):
                if not xf.is_zero():
                    out_ops[pidx] = LMOp(
                        kind="PZ",
                        wire=w,
                        phase=AffinePhase(offset=Fraction(xf.const), bits=xf.bits),
                    )
                    x_frame[w] = _ZERO_BIT
                return
            if (
                pkind == "PX"
                and xf.is_zero()
                and all(bit_def_idx.get(b, -1) < pidx for b in zf.bits)
            ):
                if not zf.is_zero():
                    out_ops[pidx] = LMOp(
                        kind="PX",
                        wire=w,
                        phase=AffinePhase(offset=Fraction(zf.const), bits=zf.bits),
                    )
                    z_frame[w] = _ZERO_BIT
                return
        if not xf.is_zero():
            out_ops.append(
                LMOp(kind="X", wire=w, phase=AffinePhase(offset=Fraction(xf.const), bits=xf.bits))
            )
            x_frame[w] = _ZERO_BIT
        if not zf.is_zero():
            out_ops.append(
                LMOp(kind="Z", wire=w, phase=AffinePhase(offset=Fraction(zf.const), bits=zf.bits))
            )
            z_frame[w] = _ZERO_BIT

    def _flush_x_only(w: str) -> None:
        xf = x_frame.get(w, _ZERO_BIT)
        if xf.is_zero():
            return
        untouched_prep.pop(w, None)
        # Pending is X(xf); Z(zf). Emitting X(xf) BEFORE a Z gate keeps Z(zf) commuting past it!
        out_ops.append(
            LMOp(kind="X", wire=w, phase=AffinePhase(offset=Fraction(xf.const), bits=xf.bits))
        )
        x_frame[w] = _ZERO_BIT

    def _flush_z_only(w: str) -> None:
        nonlocal scalar
        zf = z_frame.get(w, _ZERO_BIT)
        if zf.is_zero():
            return
        untouched_prep.pop(w, None)
        xf = x_frame.get(w, _ZERO_BIT)
        # Pending is X(xf); Z(zf) = (-1)^{xf * zf} Z(zf); X(xf).
        if xf.is_one() and zf.is_one():
            scalar = scalar.add_phase(_ONE)
        out_ops.append(
            LMOp(kind="Z", wire=w, phase=AffinePhase(offset=Fraction(zf.const), bits=zf.bits))
        )
        z_frame[w] = _ZERO_BIT

    def _should_absorb_pauli(ph: AffinePhase) -> bool:
        if not ph.is_pauli_only():
            return False
        if ph.bits:
            return True
        return track_const_paulis

    for op in ops_in:
        kind = op.kind
        w = op.wire

        # Apply accumulated bit substitutions to phase & cond
        ph = op.phase.substitute(bit_subst) if (bit_subst and (op.phase.bits or op.phase.sign_bits)) else op.phase
        cond = op.cond.substitute(bit_subst) if (bit_subst and op.cond is not None and op.cond.bits) else op.cond
        if ph != op.phase or cond != op.cond:
            changed = True

        if cond is not None:
            if cond.is_zero():
                changed = True
                _record(trace, "pf_drop_false_cond", kind=kind, wire=w)
                continue
            if cond.is_one():
                cond = None
                changed = True
            elif kind in ("Z", "X") and ph.is_const() and ph.offset == 1:
                ph = AffinePhase(offset=Fraction(cond.const), bits=cond.bits)
                cond = None
                changed = True

        # --- State Preparations ---
        if kind == "PZ":
            if _should_absorb_pauli(ph) and not ph.is_zero():
                out_idx = len(out_ops)
                out_ops.append(LMOp(kind="PZ", wire=w, phase=_ZERO_PHASE))
                x_frame[w] = AffineBit(int(ph.offset), ph.bits)
                z_frame[w] = _ZERO_BIT
                untouched_prep[w] = (out_idx, "PZ")
            else:
                out_idx = len(out_ops)
                out_ops.append(LMOp(kind="PZ", wire=w, phase=ph))
                x_frame[w] = _ZERO_BIT
                z_frame[w] = _ZERO_BIT
                if ph.is_zero():
                    untouched_prep[w] = (out_idx, "PZ")
            continue

        if kind == "PX":
            if _should_absorb_pauli(ph) and not ph.is_zero():
                out_idx = len(out_ops)
                out_ops.append(LMOp(kind="PX", wire=w, phase=_ZERO_PHASE))
                x_frame[w] = _ZERO_BIT
                z_frame[w] = AffineBit(int(ph.offset), ph.bits)
                untouched_prep[w] = (out_idx, "PX")
            else:
                out_idx = len(out_ops)
                out_ops.append(LMOp(kind="PX", wire=w, phase=ph))
                x_frame[w] = _ZERO_BIT
                z_frame[w] = _ZERO_BIT
                if ph.is_zero():
                    untouched_prep[w] = (out_idx, "PX")
            continue

        # --- Measurements ---
        if kind == "MZ":
            untouched_prep.pop(w, None)
            xf = x_frame.pop(w, _ZERO_BIT)
            zf = z_frame.pop(w, _ZERO_BIT)
            if not zf.is_zero():
                changed = True
                _record(trace, "pf_absorb_z_into_mz", wire=w, bit=op.other)
            if not xf.is_zero():
                bit_subst[op.other] = AffineBit(0, frozenset({op.other})) ^ xf
                changed = True
                _record(trace, "pf_absorb_x_into_mz", wire=w, bit=op.other)
            bit_def_idx[op.other] = len(out_ops)
            out_ops.append(op)
            continue

        if kind == "MX":
            untouched_prep.pop(w, None)
            xf = x_frame.pop(w, _ZERO_BIT)
            zf = z_frame.pop(w, _ZERO_BIT)
            if not xf.is_zero():
                changed = True
                _record(trace, "pf_absorb_x_into_mx", wire=w, bit=op.other)
            if not zf.is_zero():
                bit_subst[op.other] = AffineBit(0, frozenset({op.other})) ^ zf
                changed = True
                _record(trace, "pf_absorb_z_into_mx", wire=w, bit=op.other)
            bit_def_idx[op.other] = len(out_ops)
            out_ops.append(op)
            continue

        # --- Discard / Ground ---
        if kind == "DISCARD":
            untouched_prep.pop(w, None)
            xf = x_frame.pop(w, _ZERO_BIT)
            zf = z_frame.pop(w, _ZERO_BIT)
            if not xf.is_zero() or not zf.is_zero():
                changed = True
                _record(trace, "pf_absorb_into_discard", wire=w)
            out_ops.append(op)
            continue

        # --- Post-Selection ---
        if kind == "POST_Z":
            untouched_prep.pop(w, None)
            xf = x_frame.get(w, _ZERO_BIT)
            zf = z_frame.get(w, _ZERO_BIT)
            if xf.is_zero() and zf.is_zero():
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_Z", wire=w, phase=ph))
            elif xf.is_const() and zf.is_const() and ph.is_const():
                # Exact constant absorption: <0| X(ph) Z^{zf} X^{xf}
                p_off = ph.offset
                if zf.const == 1:
                    if p_off == 0:
                        pass
                    elif p_off == 1:
                        scalar = scalar.add_phase(_ONE)
                    else:
                        scalar = scalar.add_phase(p_off)
                        p_off = (-p_off) % 2
                if xf.const == 1:
                    p_off = (p_off + 1) % 2
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_Z", wire=w, phase=AffinePhase(p_off)))
                changed = True
                _record(trace, "pf_absorb_into_postz", wire=w)
            elif ph.is_const() and ph.offset in (0, 1):
                # CPTP branch with POST_Z(0/1): zf gives branch phase (-1)^{m*zf}, xf flips POST_Z
                new_ph = ph + AffinePhase(offset=Fraction(xf.const), bits=xf.bits)
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_Z", wire=w, phase=new_ph))
                changed = True
                _record(trace, "pf_absorb_into_postz_pauli", wire=w)
            else:
                _flush_wire(w)
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_Z", wire=w, phase=ph))
            continue

        if kind == "POST_X":
            untouched_prep.pop(w, None)
            xf = x_frame.get(w, _ZERO_BIT)
            zf = z_frame.get(w, _ZERO_BIT)
            if xf.is_zero() and zf.is_zero():
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_X", wire=w, phase=ph))
            elif xf.is_const() and zf.is_const() and ph.is_const():
                # <+| Z(ph) Z^{zf} X^{xf} = <+| Z(ph + zf) X^{xf}
                p_off = (ph.offset + zf.const) % 2
                if xf.const == 1:
                    if p_off == 0:
                        pass
                    elif p_off == 1:
                        scalar = scalar.add_phase(_ONE)
                    else:
                        scalar = scalar.add_phase(p_off)
                        p_off = (-p_off) % 2
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_X", wire=w, phase=AffinePhase(p_off)))
                changed = True
                _record(trace, "pf_absorb_into_postx", wire=w)
            elif ph.is_const() and ph.offset in (0, 1):
                new_ph = ph + AffinePhase(offset=Fraction(zf.const), bits=zf.bits)
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_X", wire=w, phase=new_ph))
                changed = True
                _record(trace, "pf_absorb_into_postx_pauli", wire=w)
            else:
                _flush_wire(w)
                x_frame.pop(w, None)
                z_frame.pop(w, None)
                out_ops.append(LMOp(kind="POST_X", wire=w, phase=ph))
            continue

        # --- Conditional non-Pauli gates ---
        if cond is not None:
            if kind == "Z":
                if not x_frame[w].is_zero():
                    _flush_x_only(w)
                untouched_prep.pop(w, None)
                out_ops.append(LMOp(kind="Z", wire=w, phase=ph, cond=cond))
            elif kind == "X":
                if not z_frame[w].is_zero():
                    _flush_z_only(w)
                untouched_prep.pop(w, None)
                out_ops.append(LMOp(kind="X", wire=w, phase=ph, cond=cond))
            elif kind == "CX":
                c, t = op.wire, op.other
                if not x_frame[c].is_zero():
                    _flush_x_only(c)
                if not z_frame[t].is_zero():
                    _flush_z_only(t)
                untouched_prep.pop(c, None)
                untouched_prep.pop(t, None)
                out_ops.append(LMOp(kind="CX", wire=c, other=t, cond=cond))
            elif kind == "CZ":
                a, b = op.wire, op.other
                if not x_frame[a].is_zero():
                    _flush_x_only(a)
                if not x_frame[b].is_zero():
                    _flush_x_only(b)
                untouched_prep.pop(a, None)
                untouched_prep.pop(b, None)
                out_ops.append(LMOp(kind="CZ", wire=a, other=b, cond=cond))
            else:
                _flush_wire(w)
                out_ops.append(LMOp(kind=kind, wire=w, other=op.other, phase=ph, cond=cond))
            continue

        # --- Unconditional Z(w, ph) ---
        if kind == "Z":
            if ph.is_zero():
                changed = True
                continue
            if _should_absorb_pauli(ph):
                pbit = AffineBit(int(ph.offset), ph.bits)
                z_frame[w] = z_frame[w] ^ pbit
                changed = True
                continue
            # Split Z(offset + XOR(bits)) = Z(offset); Z(XOR(bits)) so Pauli bits enter z_frame!
            extra_z_bits: Optional[AffineBit] = None
            base_ph = ph
            if ph.bits and not ph.sign_bits:
                extra_z_bits = AffineBit(0, ph.bits)
                base_ph = AffinePhase(ph.offset)
                changed = True
            # Clifford S / Sdg: X(xf); Z(zf); Z(p) = e^{i*pi*(p+1)*xf} Z(p); X(xf); Z(zf ^ xf)
            if base_ph.is_const() and base_ph.offset in (_HALF, _THREE_HALVES):
                untouched_prep.pop(w, None)
                xf = x_frame[w]
                if not xf.is_zero():
                    if xf.is_one():
                        scalar = scalar.add_phase(base_ph.offset + _ONE)
                    z_frame[w] = z_frame[w] ^ xf
                    changed = True
                    _record(trace, "pf_commute_s", wire=w)
                out_ops.append(LMOp(kind="Z", wire=w, phase=base_ph))
                if extra_z_bits is not None:
                    z_frame[w] = z_frame[w] ^ extra_z_bits
                continue
            # Non-Clifford Z(w, base_ph):
            untouched_prep.pop(w, None)
            xf = x_frame[w]
            if xf.is_zero():
                out_ops.append(LMOp(kind="Z", wire=w, phase=base_ph))
            elif xf.is_one() and base_ph.is_const():
                # X(1); Z(a) = e^{i*pi*a} Z(-a); X(1)
                scalar = scalar.add_phase(base_ph.offset)
                out_ops.append(LMOp(kind="Z", wire=w, phase=base_ph.negate()))
                changed = True
            else:
                _flush_x_only(w)
                out_ops.append(LMOp(kind="Z", wire=w, phase=base_ph))
            if extra_z_bits is not None:
                z_frame[w] = z_frame[w] ^ extra_z_bits
            continue

        # --- Unconditional X(w, ph) ---
        if kind == "X":
            if ph.is_zero():
                changed = True
                continue
            if _should_absorb_pauli(ph):
                pbit = AffineBit(int(ph.offset), ph.bits)
                zf = z_frame[w]
                if zf.is_one() and pbit.is_one():
                    scalar = scalar.add_phase(_ONE)
                x_frame[w] = x_frame[w] ^ pbit
                changed = True
                continue
            # Split X(offset + XOR(bits)) = X(offset); X(XOR(bits)) so Pauli bits enter x_frame!
            extra_x_bits: Optional[AffineBit] = None
            base_ph = ph
            if ph.bits and not ph.sign_bits:
                extra_x_bits = AffineBit(0, ph.bits)
                base_ph = AffinePhase(ph.offset)
                changed = True
            # Clifford SX / SXdg: X(xf); Z(zf); X(p) = e^{i*pi*p*zf} X(p); X(xf ^ zf); Z(zf)
            if base_ph.is_const() and base_ph.offset in (_HALF, _THREE_HALVES):
                untouched_prep.pop(w, None)
                zf = z_frame[w]
                if not zf.is_zero():
                    if zf.is_one():
                        scalar = scalar.add_phase(base_ph.offset)
                    x_frame[w] = x_frame[w] ^ zf
                    changed = True
                    _record(trace, "pf_commute_sx", wire=w)
                out_ops.append(LMOp(kind="X", wire=w, phase=base_ph))
                if extra_x_bits is not None:
                    x_frame[w] = x_frame[w] ^ extra_x_bits
                continue
            # Non-Clifford X(w, base_ph):
            untouched_prep.pop(w, None)
            zf = z_frame[w]
            if zf.is_zero():
                out_ops.append(LMOp(kind="X", wire=w, phase=base_ph))
            elif zf.is_one() and base_ph.is_const():
                scalar = scalar.add_phase(base_ph.offset)
                out_ops.append(LMOp(kind="X", wire=w, phase=base_ph.negate()))
                changed = True
            else:
                _flush_z_only(w)
                out_ops.append(LMOp(kind="X", wire=w, phase=base_ph))
            if extra_x_bits is not None:
                x_frame[w] = x_frame[w] ^ extra_x_bits
            continue

        # --- Unconditional H(w) ---
        if kind == "H":
            untouched_prep.pop(w, None)
            xf = x_frame[w]
            zf = z_frame[w]
            if xf.is_one() and zf.is_one():
                scalar = scalar.add_phase(_ONE)
            if not xf.is_zero() or not zf.is_zero():
                changed = True
            x_frame[w], z_frame[w] = zf, xf
            out_ops.append(op)
            continue

        # --- Unconditional CX(c, t) ---
        if kind == "CX":
            c, t = op.wire, op.other
            untouched_prep.pop(c, None)
            untouched_prep.pop(t, None)
            xc = x_frame[c]
            zt = z_frame[t]
            if not zt.is_zero():
                z_frame[c] = z_frame[c] ^ zt
                changed = True
            if not xc.is_zero():
                x_frame[t] = x_frame[t] ^ xc
                changed = True
            out_ops.append(op)
            continue

        # --- Unconditional CZ(a, b) ---
        if kind == "CZ":
            a, b = op.wire, op.other
            untouched_prep.pop(a, None)
            untouched_prep.pop(b, None)
            xa = x_frame[a]
            xb = x_frame[b]
            if xa.is_one() and xb.is_one():
                scalar = scalar.add_phase(_ONE)
            if not xb.is_zero():
                z_frame[a] = z_frame[a] ^ xb
                changed = True
            if not xa.is_zero():
                z_frame[b] = z_frame[b] ^ xa
                changed = True
            out_ops.append(op)
            continue

        # Fallback (e.g. RESET_* if called directly without lower_resets)
        _flush_wire(w)
        out_ops.append(op)

    # Flush remaining open output wires in deterministic output order
    for w in circ.outputs:
        _flush_wire(w)

    new_cmap = (
        {c: ab.substitute(bit_subst) for c, ab in circ.classical_map.items()}
        if bit_subst
        else dict(circ.classical_map)
    )
    if new_cmap != circ.classical_map:
        changed = True

    if not changed:
        return circ, False
    return _rebuild(circ, out_ops, scalar=scalar, classical_map=new_cmap), True


def pass_global_pauli_frame(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """G3: Global O(|ops|) Pauli-frame propagation, classical_map absorption, and ground cleanup.

    Evaluates both dynamic-only and full (const+dynamic) Pauli-frame modes and keeps the
    strictly best improvement (preventing stray constant Pauli splitting on open outputs),
    followed by dead-measurement -> DISCARD and G2 ground cleanup.
    """
    cur = circ
    any_changed = False
    if any(op.kind in ("RESET_Z", "RESET_X") for op in cur.ops):
        cur = lower_resets(cur)
        any_changed = True
        _record(trace, "lower_resets")

    base_stats = compute_stats(cur)
    base_cost = _cost_tuple(base_stats)
    base_ff = int(base_stats["feedforward_ops"])
    allow_ff = (base_ff > 0) or (cur.regime == "dynamic_unitary")

    best_circ = cur
    best_cost = base_cost
    best_trace: List[Dict[str, Any]] = []

    modes = (True,) if (int(base_stats["meas_count"]) == 0 and base_ff == 0) else (True, False)
    for track_const in modes:
        local_trace: List[Dict[str, Any]] = []
        cand, ch = _pauli_frame_forward_sweep(cur, track_const_paulis=track_const, trace=local_trace)
        if not ch:
            continue
        cand, _ = pass_seed_norm(cand, local_trace)
        cand, _ = pass_ground_and_eager_meas(cand, local_trace, allow_feedforward=allow_ff)
        cand, _ = pass_seed_norm(cand, local_trace)
        c_stats = compute_stats(cand)
        # Never introduce feedforward when input had zero feedforward (unless dynamic_unitary)
        if not allow_ff and c_stats["feedforward_ops"] > 0:
            continue
        c_cost = _cost_tuple(c_stats)
        if c_cost < best_cost or (c_cost == best_cost and len(cand.ops) < len(best_circ.ops)):
            best_circ = cand
            best_cost = c_cost
            best_trace = local_trace

    if best_circ is cur:
        # Still run dead-bit + ground cleanup if resets were lowered
        if any_changed:
            cur, _ = pass_ground_and_eager_meas(cur, trace, allow_feedforward=allow_ff)
            return cur, True
        return circ, False

    if trace is not None:
        trace.extend(best_trace)
    return best_circ, True


# ---------------------------------------------------------------------------
# Cumulative Generation Wrappers: G0, 1, 2, 3
# ---------------------------------------------------------------------------

def run_linear_map_g0(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, List[Dict[str, Any]]]:
    """Run G0 (seed normalization)."""
    tr: List[Dict[str, Any]] = [] if trace is None else trace
    out, _ = pass_seed_norm(circ, tr)
    return out, tr


def run_linear_map_g1(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, List[Dict[str, Any]]]:
    """Run cumulative G0 + G1 (boundary COPY, Ry-canonical StatePrep, phase-gadget fusion)."""
    tr: List[Dict[str, Any]] = [] if trace is None else trace
    out, _ = pass_seed_norm(circ, tr)
    out, _ = pass_boundary_copy_and_stateprep(out, tr)
    return out, tr


def run_linear_map_g2(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    allow_feedforward: Optional[bool] = None,
) -> Tuple[LinearMapCircuit, List[Dict[str, Any]]]:
    """Run cumulative G0..2 (+ exact ZX_ground pruning & eager measurement commutation)."""
    tr: List[Dict[str, Any]] = [] if trace is None else trace
    if allow_feedforward is None:
        orig_ff = compute_stats(circ)["feedforward_ops"]
        ff_flag = (orig_ff > 0) or (circ.regime == "dynamic_unitary")
    else:
        ff_flag = bool(allow_feedforward)

    out, _ = pass_seed_norm(circ, tr)
    for _ in range(4):
        ch_any = False
        out, ch1 = pass_boundary_copy_and_stateprep(out, tr)
        if ch1:
            ch_any = True
        out, ch2 = pass_ground_and_eager_meas(out, tr, allow_feedforward=ff_flag)
        if ch2:
            ch_any = True
        if not ch_any:
            break
    return out, tr


def run_linear_map_g3(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    allow_feedforward: Optional[bool] = None,
) -> Tuple[LinearMapCircuit, List[Dict[str, Any]]]:
    """Run cumulative G0..3 (+ global Pauli-frame tracking & no-FF speculative Clifford absorption)."""
    tr: List[Dict[str, Any]] = [] if trace is None else trace
    if allow_feedforward is None:
        orig_ff = compute_stats(circ)["feedforward_ops"]
        ff_flag = (orig_ff > 0) or (circ.regime == "dynamic_unitary")
    else:
        ff_flag = bool(allow_feedforward)

    out, _ = pass_seed_norm(circ, tr)
    for _ in range(4):
        ch_any = False
        out, ch1 = pass_boundary_copy_and_stateprep(out, tr)
        if ch1:
            ch_any = True
        out, ch2 = pass_ground_and_eager_meas(out, tr, allow_feedforward=ff_flag)
        if ch2:
            ch_any = True
        out, ch3 = pass_global_pauli_frame(out, tr)
        if ch3:
            ch_any = True

        # For no-FF circuits, speculatively try eager-meas + global Pauli-frame absorption
        # and accept ONLY if 100% of spawned Paulis absorb into DISCARD/MZ/MX (feedforward_ops == 0)
        # with strictly lower cost!
        if not ff_flag:
            spec_tr: List[Dict[str, Any]] = []
            spec, ch_s1 = pass_ground_and_eager_meas(out, spec_tr, allow_feedforward=True)
            if ch_s1:
                spec, _ = _pauli_frame_forward_sweep(spec, track_const_paulis=True, trace=spec_tr)
                spec, _ = pass_seed_norm(spec, spec_tr)
                spec, _ = pass_ground_and_eager_meas(spec, spec_tr, allow_feedforward=False)
                spec, _ = pass_boundary_copy_and_stateprep(spec, spec_tr)
                st_spec = compute_stats(spec)
                st_cur = compute_stats(out)
                if st_spec["feedforward_ops"] == 0 and _cost_tuple(st_spec) < _cost_tuple(st_cur):
                    out = spec
                    tr.extend(spec_tr)
                    ch_any = True

        if not ch_any:
            break

    return out, tr
