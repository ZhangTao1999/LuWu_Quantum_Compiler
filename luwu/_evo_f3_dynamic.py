"""F3 Dynamic Feedforward, Det-Meas, Rzz Boundary, PX(0) Shift & Commuting WB Passes (LuWu).

Implements 3 100%-general, algebraically exact, O(|ops|) passes for dynamic quantum circuits:

  1. ``pass_det_meas_and_rzz_boundary``:
     - Sub-rule 1A: Deterministic eigenstate-measurement contraction
       (``PZ(w, p); MZ(w, b)`` and ``PX(w, p); MX(w, b)`` with ``p.is_pauli_only()``),
       substituting ``b -> AffineBit(int(p.offset), p.bits)`` globally to fixed point.
     - Sub-rule 1B: Diagonal ``Rzz`` commutation (``CX(c, w); Z(w, beta); CX(c, w)``)
       allowing compatible ``Z(w, alpha)`` gates to commute across ``Rzz`` blocks and fuse.
     - Sub-rule 1C: Boundary ``Rzz`` target-flip & ``PX(0)`` / ``MX`` absorption:
       * Left boundary: ``PX(anc, 0); Rzz(anc, s, theta) -> PX(anc, theta); CX(s, anc)``
         (also handles ``PX(anc, alpha) -> PX(anc, theta); CX(s, anc); Z(anc, alpha)``).
       * Right boundary (feedforward-gated, never introducing FF into ``ff==0`` circuits):
         ``Rzz(anc, s, theta); [Z-diag]; MX(anc, b) -> [Z-diag]; CX(s, anc); Z(anc, theta); MX(anc, b); Z(s, b)``,
         followed by Sub-rule 1B so ``Z(s, b)`` fuses into ``s``'s outer ``Z`` gate.

  2. ``pass_px0_free_shift_and_cond_cz_absorb``:
     - Sub-rule 2A: Full ``PX(t, 0)`` free coordinate-shift 3-CNOT mux (and exact X-dual
       ``PZ(t, 0)`` free coordinate-shift 3-CZ mux), searching all ``delta = m0 ^ init_t_mask``
       over ``m0 in remaining`` (plus ``delta = 0``, for ``len(remaining) <= 32``) with
       depth-aware optimal open Hamiltonian path synthesis, plus companion 1Q Euler fold:
       ``Z(a); H; Z(1/2) -> Z(a + 3/2); X(3/2)`` (+ scalar ``+1/4``) and
       ``Z(a); H; Z(3/2) -> Z(a + 1/2); X(1/2)`` (+ scalar ``+7/4``) across Z-diagonal ops.
     - Sub-rule 2B: Exact conditional-CZ + CX Clifford absorption:
       * ``cond(p): CZ(a, b); CX(a, b) -> cond(p): Z(b, 3/2); CX(a, b); cond(p): Z(b, 1/2); cond(p): Z(a, 3/2)``
       * ``CX(a, b); cond(p): CZ(a, b) -> cond(p): Z(b, 3/2); CX(a, b); cond(p): Z(b, 1/2); cond(p): Z(a, 1/2)``

  3. ``pass_generalized_wb_collapse``:
     - Commuting-generalized WB-1 / WB-2 / WB-3 wire-bend collapse allowing ``g2_idx = b_idxs[k]``
       (``k >= 1``) when prefix ``P = b_idxs[1..k-1]`` is unconditional Z-diagonal (WB-1/3) or
       X-diagonal (WB-2) on ``b`` and ``Cone(P)`` within ``(b_idxs[1], g2_idx)`` does not touch
       ``a`` or define bits consumed on ``a``, executed in O(|ops|) bitmask-accelerated waves,
       paired with ``|0>``-rooted balanced binary CNOT-tree rebalancing.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import itertools
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    lower_resets,
    validate_linear_map_circuit,
)
from .linear_map_passes_core import pass_seed_norm

__all__ = [
    "pass_det_meas_and_rzz_boundary",
    "pass_px0_free_shift_and_cond_cz_absorb",
    "pass_generalized_wb_collapse",
]

_ZERO_PHASE = AffinePhase(Fraction(0))
_ONE_PHASE = AffinePhase(Fraction(1))
_HALF = Fraction(1, 2)
_THREE_HALVES = Fraction(3, 2)
_QUARTER = Fraction(1, 4)
_SEVEN_QUARTERS = Fraction(7, 4)

if hasattr(int, "bit_count"):
    def _popcount(x: int) -> int:
        return x.bit_count()
else:
    def _popcount(x: int) -> int:
        return bin(x).count("1")


# ---------------------------------------------------------------------------
# Shared Internal Helpers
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
    outputs: Optional[Tuple[str, ...]] = None,
    scalar: Optional[LinearMapScalar] = None,
    classical_map: Optional[Dict[str, AffineBit]] = None,
) -> LinearMapCircuit:
    return LinearMapCircuit(
        inputs=circ.inputs,
        ops=tuple(ops),
        outputs=circ.outputs if outputs is None else outputs,
        classical_outputs=circ.classical_outputs,
        classical_map=dict(circ.classical_map) if classical_map is None else dict(classical_map),
        scalar=circ.scalar if scalar is None else scalar,
        regime=circ.regime,
        metadata=dict(circ.metadata),
    )


def _op_wires(op: LMOp) -> Tuple[str, ...]:
    if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X"):
        return (op.wire, op.other)
    return (op.wire,)


def _op_used_bits(op: LMOp) -> Set[str]:
    bits: Set[str] = set()
    if op.phase.bits:
        bits.update(op.phase.bits)
    if op.phase.sign_bits:
        bits.update(op.phase.sign_bits)
    if op.cond is not None and op.cond.bits:
        bits.update(op.cond.bits)
    return bits


def _phase_used_bits(ph: AffinePhase) -> Set[str]:
    if not ph.bits and not ph.sign_bits:
        return set()
    res = set(ph.bits)
    res.update(ph.sign_bits)
    return res


def _is_z_diag_on_wire(op: LMOp, w: str) -> bool:
    """Return True iff ``op`` commutes with ``Z_w``."""
    k = op.kind
    if k == "Z":
        return op.wire == w
    if k == "CZ":
        return op.wire == w or op.other == w
    if k == "CX":
        return op.wire == w  # control only
    return False


def _is_x_diag_on_wire(op: LMOp, w: str) -> bool:
    """Return True iff ``op`` commutes with ``X_w``."""
    k = op.kind
    if k == "X":
        return op.wire == w
    if k == "CX":
        return op.other == w  # target only
    return False


def _build_wire_index(
    ops: Sequence[LMOp],
) -> Tuple[Dict[str, List[int]], Dict[Tuple[int, str], int]]:
    wire_ops: Dict[str, List[int]] = {}
    pos_in_wire: Dict[Tuple[int, str], int] = {}
    for idx, op in enumerate(ops):
        w = op.wire
        lst = wire_ops.get(w)
        if lst is None:
            lst = []
            wire_ops[w] = lst
        pos_in_wire[(idx, w)] = len(lst)
        lst.append(idx)
        if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X"):
            w2 = op.other
            lst2 = wire_ops.get(w2)
            if lst2 is None:
                lst2 = []
                wire_ops[w2] = lst2
            pos_in_wire[(idx, w2)] = len(lst2)
            lst2.append(idx)
    return wire_ops, pos_in_wire


def _build_bit_def_idx(ops: Sequence[LMOp]) -> Dict[str, int]:
    bit_def: Dict[str, int] = {}
    for idx, op in enumerate(ops):
        if op.kind in ("MZ", "MX"):
            bit_def[op.other] = idx
    return bit_def


def _bits_defined_before(bits: Set[str], bit_def: Dict[str, int], limit_idx: int) -> bool:
    for b in bits:
        if bit_def.get(b, 1 << 30) >= limit_idx:
            return False
    return True


def _compute_w2q_timeline(
    circ_inputs: Tuple[str, ...],
    ops: Sequence[LMOp],
) -> Tuple[List[Dict[str, int]], Dict[str, int]]:
    """Compute per-op 2Q-depth snapshots (stored only on wires touched at each op) and final w_2q.

    Returns ``(op_pre_w2q_pair, final_w2q)`` where ``op_pre_w2q_pair[i]`` maps each wire
    touched by ``ops[i]`` to its 2Q depth immediately BEFORE ``ops[i]``, in O(|ops|).
    """
    w_2q: Dict[str, int] = {w: 0 for w in circ_inputs}
    bit_2q: Dict[str, int] = {}
    # Store sparse snapshots: for each op i, dict of wire -> w_2q before op i
    pre_snap: List[Dict[str, int]] = []

    for op in ops:
        k = op.kind
        ph = op.phase
        cond = op.cond
        c_2 = 0
        if ph.bits:
            for b in ph.bits:
                bv = bit_2q.get(b, 0)
                if bv > c_2:
                    c_2 = bv
        if ph.sign_bits:
            for b in ph.sign_bits:
                bv = bit_2q.get(b, 0)
                if bv > c_2:
                    c_2 = bv
        if cond is not None and cond.bits:
            for b in cond.bits:
                bv = bit_2q.get(b, 0)
                if bv > c_2:
                    c_2 = bv

        if k in ("PZ", "PX"):
            pre_snap.append({op.wire: c_2})
            w_2q[op.wire] = c_2
        elif k in ("RESET_Z", "RESET_X"):
            d0 = w_2q.get(op.wire, 0)
            pre_snap.append({op.wire: d0})
            d_end = d0 if d0 >= c_2 else c_2
            w_2q[op.other] = d_end
        elif k in ("MZ", "MX"):
            d0 = w_2q.get(op.wire, 0)
            pre_snap.append({op.wire: d0})
            d_end = d0 if d0 >= c_2 else c_2
            bit_2q[op.other] = d_end
        elif k in ("POST_Z", "POST_X", "DISCARD"):
            pre_snap.append({op.wire: w_2q.get(op.wire, 0)})
        elif k in ("Z", "X", "H"):
            d0 = w_2q.get(op.wire, 0)
            pre_snap.append({op.wire: d0})
            if c_2 > d0:
                w_2q[op.wire] = c_2
        elif k in ("CX", "CZ"):
            da = w_2q.get(op.wire, 0)
            db = w_2q.get(op.other, 0)
            pre_snap.append({op.wire: da, op.other: db})
            d_end = max(da, db, c_2) + 1
            w_2q[op.wire] = d_end
            w_2q[op.other] = d_end
        else:
            pre_snap.append({})

    return pre_snap, w_2q


def _wire_w2q_at_index(
    wire_ops: Dict[str, List[int]],
    pre_snap: Sequence[Dict[str, int]],
    final_w2q: Dict[str, int],
    w: str,
    idx: int,
) -> int:
    """Return 2Q depth of wire ``w`` immediately before op index ``idx`` in O(log |ops|)."""
    lst = wire_ops.get(w)
    if not lst:
        return final_w2q.get(w, 0)
    p = bisect_left(lst, idx)
    if p < len(lst):
        return pre_snap[lst[p]].get(w, 0)
    return final_w2q.get(w, 0)


def _public_raw_bits(circ: LinearMapCircuit) -> Set[str]:
    pub: Set[str] = set()
    for c in circ.classical_outputs:
        ab = circ.classical_map.get(c)
        if ab is not None:
            pub.update(ab.bits)
        else:
            pub.add(c)
    for ab in circ.classical_map.values():
        pub.update(ab.bits)
    return pub


# ===========================================================================
# PASS 1: Deterministic Eigenstate-Measurement Contraction, Diagonal Rzz
#         Commutation for Z-Fusion, and Boundary Rzz Absorption
# ===========================================================================

@dataclass(frozen=True)
class _RzzBlock:
    ctrl: str
    targ: str
    k1: int
    kz: int
    k2: int
    p_targ: int
    uncond: bool


def _find_rzz_blocks(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    pos_in_wire: Dict[Tuple[int, str], int],
) -> Tuple[List[_RzzBlock], Dict[Tuple[str, int], _RzzBlock]]:
    """Identify all 3-op Rzz blocks ``CX(c, w); Z(w, beta); CX(c, w)`` in O(|ops|).

    ``Z(w, beta)`` must be the sole op on ``w`` between the two unconditional CXs,
    and every intervening op on ``c`` between ``k1`` and ``k2`` must be Z-diagonal on ``c``.
    """
    # O(|ops|) prefix sums of non-Z-diagonal ops per wire for O(1) range queries on `c`
    non_z_pref: Dict[str, List[int]] = {}
    for w, lst in wire_ops.items():
        pref = [0] * (len(lst) + 1)
        acc = 0
        for p, idx in enumerate(lst):
            if not _is_z_diag_on_wire(ops[idx], w):
                acc += 1
            pref[p + 1] = acc
        non_z_pref[w] = pref

    blocks: List[_RzzBlock] = []
    by_targ_pos: Dict[Tuple[str, int], _RzzBlock] = {}

    for w, lst in wire_ops.items():
        m = len(lst)
        p = 0
        while p + 2 < m:
            k1 = lst[p]
            kz = lst[p + 1]
            k2 = lst[p + 2]
            o1 = ops[k1]
            oz = ops[kz]
            o2 = ops[k2]
            if (
                o1.kind == "CX"
                and o1.cond is None
                and o1.other == w
                and oz.kind == "Z"
                and oz.wire == w
                and o2.kind == "CX"
                and o2.cond is None
                and o2.wire == o1.wire
                and o2.other == w
            ):
                c = o1.wire
                pc1 = pos_in_wire[(k1, c)]
                pc2 = pos_in_wire[(k2, c)]
                pref_c = non_z_pref[c]
                if pref_c[pc2] == pref_c[pc1 + 1]:
                    blk = _RzzBlock(
                        ctrl=c,
                        targ=w,
                        k1=k1,
                        kz=kz,
                        k2=k2,
                        p_targ=p,
                        uncond=(oz.cond is None),
                    )
                    blocks.append(blk)
                    by_targ_pos[(w, p)] = blk
                    p += 3
                    continue
            p += 1

    return blocks, by_targ_pos


def _all_z_diag_in_range(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    by_targ_pos: Dict[Tuple[str, int], _RzzBlock],
    w: str,
    lo_exclusive: int,
    hi_exclusive: int,
) -> bool:
    """Return True iff every op on ``w`` in ``(lo_exclusive, hi_exclusive)`` is Z-diagonal on ``w``
    (including complete ``Rzz(*, w, *)`` blocks wholly contained inside the interval).
    """
    lst = wire_ops.get(w)
    if not lst:
        return True
    p = bisect_right(lst, lo_exclusive)
    p_end = bisect_left(lst, hi_exclusive)
    while p < p_end:
        blk = by_targ_pos.get((w, p))
        if blk is not None and p + 2 < p_end:
            p += 3
            continue
        if _is_z_diag_on_wire(ops[lst[p]], w):
            p += 1
            continue
        return False
    return True


def _absorb_local_prep_and_meas_h(
    ops_in: Sequence[LMOp],
    scalar: LinearMapScalar,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[List[LMOp], LinearMapScalar, bool]:
    """O(|ops|) local 1Q prep absorption (H/Z/X into PZ/PX) and H+MZ <-> MX / H+MX <-> MZ."""
    ops: List[Optional[LMOp]] = list(ops_in)
    prep_idx: Dict[str, int] = {}
    last_on_wire: Dict[str, int] = {}
    changed = False

    for i, op in enumerate(ops):
        if op is None:
            continue
        k = op.kind
        w = op.wire

        if k in ("PZ", "PX"):
            prep_idx[w] = i
            last_on_wire[w] = i
            continue

        if k == "H" and op.cond is None:
            pidx = prep_idx.get(w)
            if pidx is not None:
                prep = ops[pidx]
                assert prep is not None
                nk = "PX" if prep.kind == "PZ" else "PZ"
                ops[pidx] = LMOp(nk, w, "", prep.phase, None)
                ops[i] = None
                changed = True
                _record(trace, "f3_h_on_prep", wire=w, new_kind=nk)
                continue
            prep_idx.pop(w, None)
            last_on_wire[w] = i
            continue

        if k == "Z":
            pidx = prep_idx.get(w)
            if pidx is not None:
                prep = ops[pidx]
                assert prep is not None
                p_ph = prep.phase
                if op.cond is None:
                    if prep.kind == "PX" and p_ph.can_add(op.phase):
                        ops[pidx] = None
                        ops[i] = LMOp("PX", w, "", p_ph + op.phase, None)
                        prep_idx[w] = i
                        last_on_wire[w] = i
                        changed = True
                        _record(trace, "f3_fuse_z_into_px", wire=w)
                        continue
                    if prep.kind == "PZ":
                        if p_ph.is_const() and p_ph.offset == 0:
                            ops[i] = None
                            changed = True
                            _record(trace, "f3_drop_z_on_pz0", wire=w)
                            continue
                        if p_ph.is_const() and p_ph.offset == 1 and op.phase.is_const():
                            scalar = scalar.add_phase(op.phase.offset)
                            ops[i] = None
                            changed = True
                            _record(trace, "f3_drop_z_on_pz1", wire=w)
                            continue
                        if p_ph.is_pauli_only() and p_ph.bits:
                            ops[i] = None
                            changed = True
                            _record(trace, "f3_drop_z_on_pz_pauli", wire=w)
                            continue
                else:
                    if prep.kind == "PZ" and (
                        (p_ph.is_const() and p_ph.offset == 0)
                        or (p_ph.is_pauli_only() and p_ph.bits)
                    ):
                        ops[i] = None
                        changed = True
                        _record(trace, "f3_drop_cond_z_on_pz", wire=w)
                        continue
                prep_idx.pop(w, None)
            last_on_wire[w] = i
            continue

        if k == "X":
            pidx = prep_idx.get(w)
            if pidx is not None:
                prep = ops[pidx]
                assert prep is not None
                p_ph = prep.phase
                if op.cond is None:
                    if prep.kind == "PZ" and p_ph.can_add(op.phase):
                        ops[pidx] = None
                        ops[i] = LMOp("PZ", w, "", p_ph + op.phase, None)
                        prep_idx[w] = i
                        last_on_wire[w] = i
                        changed = True
                        _record(trace, "f3_fuse_x_into_pz", wire=w)
                        continue
                    if prep.kind == "PX":
                        if p_ph.is_const() and p_ph.offset == 0:
                            ops[i] = None
                            changed = True
                            _record(trace, "f3_drop_x_on_px0", wire=w)
                            continue
                        if p_ph.is_const() and p_ph.offset == 1 and op.phase.is_const():
                            scalar = scalar.add_phase(op.phase.offset)
                            ops[i] = None
                            changed = True
                            _record(trace, "f3_drop_x_on_px1", wire=w)
                            continue
                        if p_ph.is_pauli_only() and p_ph.bits:
                            ops[i] = None
                            changed = True
                            _record(trace, "f3_drop_x_on_px_pauli", wire=w)
                            continue
                else:
                    if prep.kind == "PX" and (
                        (p_ph.is_const() and p_ph.offset == 0)
                        or (p_ph.is_pauli_only() and p_ph.bits)
                    ):
                        ops[i] = None
                        changed = True
                        _record(trace, "f3_drop_cond_x_on_px", wire=w)
                        continue
                prep_idx.pop(w, None)
            last_on_wire[w] = i
            continue

        if k in ("MZ", "MX"):
            prev_i = last_on_wire.get(w)
            if prev_i is not None:
                prev = ops[prev_i]
                if prev is not None and prev.kind == "H" and prev.cond is None:
                    nk = "MX" if k == "MZ" else "MZ"
                    ops[prev_i] = None
                    ops[i] = LMOp(nk, w, op.other, _ZERO_PHASE, None)
                    changed = True
                    _record(trace, "f3_fold_h_into_meas", wire=w, new_kind=nk)
            prep_idx.pop(w, None)
            last_on_wire.pop(w, None)
            continue

        for uw in _op_wires(op):
            prep_idx.pop(uw, None)
            last_on_wire[uw] = i

    if not changed:
        return list(ops_in), scalar, False
    return [op for op in ops if op is not None], scalar, True


def _subrule_1a_det_meas_contract(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-rule 1A: Contract deterministic ``PZ(w, p); MZ(w, b)`` and ``PX(w, p); MX(w, b)``
    with ``p.is_pauli_only()``, substituting ``b -> AffineBit(int(p.offset), p.bits)`` to fixed point.
    """
    cur = circ
    any_changed = False
    ext_in = set(circ.inputs)
    ext_out = set(circ.outputs)

    for _ in range(32):
        # Local seed normalization + H/Z/X prep/meas folding
        cur_sn, ch_sn = pass_seed_norm(cur, trace)
        if ch_sn:
            cur = cur_sn
            any_changed = True

        ops_loc, sc_loc, ch_loc = _absorb_local_prep_and_meas_h(cur.ops, cur.scalar, trace)
        if ch_loc:
            cur = _rebuild(cur, ops_loc, scalar=sc_loc)
            any_changed = True
            cur_sn2, ch_sn2 = pass_seed_norm(cur, trace)
            if ch_sn2:
                cur = cur_sn2

        wire_ops, _ = _build_wire_index(cur.ops)
        # Collect deterministic prep-meas wires in topological order of the measurement op
        candidates: List[Tuple[int, int, str, AffinePhase]] = []
        for w, lst in wire_ops.items():
            if w in ext_in or w in ext_out or len(lst) != 2:
                continue
            i0, i1 = lst[0], lst[1]
            o0, o1 = cur.ops[i0], cur.ops[i1]
            if (
                ((o0.kind == "PZ" and o1.kind == "MZ") or (o0.kind == "PX" and o1.kind == "MX"))
                and o0.cond is None
                and o1.cond is None
                and o0.phase.is_pauli_only()
            ):
                candidates.append((i1, i0, o1.other, o0.phase))

        if not candidates:
            break

        candidates.sort(key=lambda t: t[0])
        subst: Dict[str, AffineBit] = {}
        del_set: Set[int] = set()
        for i1, i0, b_name, p_ph in candidates:
            raw_ab = AffineBit(int(p_ph.offset), p_ph.bits)
            subst[b_name] = raw_ab.substitute(subst) if subst else raw_ab
            del_set.add(i0)
            del_set.add(i1)
            _record(trace, "f3_det_meas_contract", bit=b_name, wire=cur.ops[i0].wire)

        new_ops: List[LMOp] = []
        for idx, op in enumerate(cur.ops):
            if idx in del_set:
                continue
            ph = op.phase.substitute(subst) if (op.phase.bits or op.phase.sign_bits) else op.phase
            cond = op.cond.substitute(subst) if (op.cond is not None and op.cond.bits) else op.cond
            if cond is not None:
                if cond.is_zero():
                    _record(trace, "f3_det_meas_drop_false_cond", kind=op.kind, wire=op.wire)
                    continue
                if cond.is_one():
                    cond = None
            if op.kind in ("Z", "X") and cond is None and ph.is_zero():
                continue
            if ph is not op.phase or cond is not op.cond:
                new_ops.append(LMOp(op.kind, op.wire, op.other, ph, cond))
            else:
                new_ops.append(op)

        new_cmap = {c: ab.substitute(subst) for c, ab in cur.classical_map.items()}
        cur = _rebuild(cur, new_ops, classical_map=new_cmap)
        any_changed = True

    if not any_changed:
        return circ, False
    return cur, True


def _subrule_1b_z_fuse_across_rzz(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-rule 1B: Commute ``Z(w, *)`` across diagonal ``Rzz(c, w, beta)`` blocks and fuse."""
    ops_list = list(circ.ops)
    n = len(ops_list)
    if n < 2:
        return circ, False

    wire_ops, pos_in_wire = _build_wire_index(ops_list)
    rzz_blocks, by_targ_pos = _find_rzz_blocks(ops_list, wire_ops, pos_in_wire)
    if not rzz_blocks:
        return circ, False

    # Also simplify trivial Pauli-Z Rzz: CX(c, w); Z(w, 1); CX(c, w) -> Z(c, 1); Z(w, 1)
    pauli_rzz_changed = False
    repl_pauli: Dict[int, List[LMOp]] = {}
    del_pauli: Set[int] = set()
    for blk in rzz_blocks:
        oz = ops_list[blk.kz]
        if blk.uncond and oz.phase.is_const() and oz.phase.offset == 1:
            del_pauli.add(blk.k1)
            del_pauli.add(blk.kz)
            del_pauli.add(blk.k2)
            repl_pauli[blk.kz] = [
                LMOp("Z", blk.ctrl, "", _ONE_PHASE, None),
                LMOp("Z", blk.targ, "", _ONE_PHASE, None),
            ]
            pauli_rzz_changed = True
            _record(trace, "f3_rzz_pauli_split", ctrl=blk.ctrl, targ=blk.targ)

    if pauli_rzz_changed:
        rebuilt: List[LMOp] = []
        for idx, op in enumerate(ops_list):
            if idx in repl_pauli:
                rebuilt.extend(repl_pauli[idx])
            if idx not in del_pauli:
                rebuilt.append(op)
        ops_list = rebuilt
        wire_ops, pos_in_wire = _build_wire_index(ops_list)
        rzz_blocks, by_targ_pos = _find_rzz_blocks(ops_list, wire_ops, pos_in_wire)

    bit_def = _build_bit_def_idx(ops_list)
    out_ops: List[Optional[LMOp]] = list(ops_list)
    changed = pauli_rzz_changed

    # Single O(|ops|) forward sweep per wire over Z-diagonal segments (skipping Rzz interiors)
    for w, lst in wire_ops.items():
        m = len(lst)
        active_z: List[int] = []
        p = 0
        while p < m:
            blk = by_targ_pos.get((w, p))
            if blk is not None:
                # Complete Rzz(*, w, *) is Z-diagonal on w: skip past all 3 ops keeping active_z
                p += 3
                continue
            idx = lst[p]
            op = out_ops[idx]
            if op is None:
                p += 1
                continue
            if op.kind == "Z":
                merged = False
                for ai, j in enumerate(active_z):
                    prev = out_ops[j]
                    if prev is None:
                        continue
                    if prev.cond == op.cond and prev.phase.can_add(op.phase):
                        new_ph = prev.phase + op.phase
                        changed = True
                        if new_ph.is_zero():
                            out_ops[j] = None
                            out_ops[idx] = None
                            active_z.pop(ai)
                            _record(trace, "f3_rzz_commute_z_cancel", wire=w)
                        else:
                            new_op = LMOp("Z", w, "", new_ph, op.cond)
                            new_bits = _op_used_bits(new_op)
                            # Place at earlier slot j if all bits are defined before j and
                            # op carries no FF; otherwise place at later slot idx to avoid
                            # introducing classical wait latency before intervening 2Q ops.
                            if not new_bits and _bits_defined_before(new_bits, bit_def, j):
                                out_ops[j] = new_op
                                out_ops[idx] = None
                            else:
                                out_ops[j] = None
                                out_ops[idx] = new_op
                                active_z[ai] = idx
                            _record(trace, "f3_rzz_commute_z_fuse", wire=w)
                        merged = True
                        break
                if not merged:
                    active_z.append(idx)
                p += 1
                continue
            if _is_z_diag_on_wire(op, w):
                p += 1
                continue
            active_z.clear()
            p += 1

    if not changed:
        return circ, False

    final_ops = [op for op in out_ops if op is not None]
    # Also sink any FF-carrying Z op that sits BEFORE commuting Z-diagonal 2Q ops
    # in the same Z-diagonal segment to the end of its segment (eliminating classical stalls).
    final_ops, sank = _sink_ff_z_past_zdiag_2q(final_ops)
    if sank:
        _record(trace, "f3_sink_ff_z_past_zdiag")

    return _rebuild(circ, final_ops), True


def _sink_ff_z_past_zdiag_2q(ops: Sequence[LMOp]) -> Tuple[List[LMOp], bool]:
    """Push feedforward-carrying ``Z(w, *)`` ops forward past commuting Z-diagonal 2Q ops on ``w``."""
    n = len(ops)
    if n < 2:
        return list(ops), False
    wire_ops, pos_in_wire = _build_wire_index(ops)
    _, by_targ_pos = _find_rzz_blocks(ops, wire_ops, pos_in_wire)

    move_to: Dict[int, int] = {}
    for w, lst in wire_ops.items():
        m = len(lst)
        p = 0
        while p < m:
            blk = by_targ_pos.get((w, p))
            if blk is not None:
                p += 3
                continue
            idx = lst[p]
            op = ops[idx]
            if op.kind == "Z" and _op_used_bits(op):
                # Walk forward across commuting Z-diagonal ops on w; track last 2Q op passed
                q = p + 1
                last_2q_idx = -1
                while q < m:
                    blk2 = by_targ_pos.get((w, q))
                    if blk2 is not None:
                        last_2q_idx = blk2.k2
                        q += 3
                        continue
                    op2 = ops[lst[q]]
                    if op2.kind in ("CZ", "CX") and _is_z_diag_on_wire(op2, w):
                        last_2q_idx = lst[q]
                        q += 1
                        continue
                    if op2.kind == "Z":
                        q += 1
                        continue
                    break
                if last_2q_idx > idx:
                    move_to[idx] = last_2q_idx
            p += 1

    if not move_to:
        return list(ops), False

    insert_after: Dict[int, List[LMOp]] = {}
    for src, dst in move_to.items():
        insert_after.setdefault(dst, []).append(ops[src])

    out: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx not in move_to:
            out.append(op)
        if idx in insert_after:
            out.extend(insert_after[idx])
    return out, True


def _wire_has_fusible_z_around(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    by_targ_pos: Dict[Tuple[str, int], _RzzBlock],
    w: str,
    anchor_idx: int,
) -> bool:
    """Return True iff ``w`` already has a ``Z(w, *)`` (``cond is None``, no ``sign_bits``)
    in the same Z-diagonal segment containing ``anchor_idx``.
    """
    lst = wire_ops.get(w)
    if not lst:
        return False
    p0 = bisect_left(lst, anchor_idx)
    # Build set of Rzz closing positions on w for backward walk
    end_to_start: Dict[int, int] = {p + 2: p for (ww, p) in by_targ_pos if ww == w}

    # Walk backward from p0 - 1
    p = p0 - 1
    while p >= 0:
        if p in end_to_start:
            p = end_to_start[p] - 1
            continue
        op = ops[lst[p]]
        if op.kind == "Z":
            if op.cond is None and not op.phase.sign_bits:
                return True
            p -= 1
            continue
        if _is_z_diag_on_wire(op, w):
            p -= 1
            continue
        break

    # Walk forward from p0
    m = len(lst)
    p = p0
    while p < m:
        if (w, p) in by_targ_pos:
            p += 3
            continue
        op = ops[lst[p]]
        if op.kind == "Z":
            if op.cond is None and not op.phase.sign_bits:
                return True
            p += 1
            continue
        if _is_z_diag_on_wire(op, w):
            p += 1
            continue
        break

    return False


def _subrule_1c_left_boundary(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    *,
    single_ancilla: bool = True,
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-rule 1C (Left Boundary): ``PX(anc, alpha); Rzz(anc, s, theta) -> PX(anc, theta); CX(s, anc); [Z(anc, alpha)]``.

    Processes ancillas in topological order of ``p_idx``; when ``single_ancilla=True``
    (used for <= 32 eligible ancillas), applies to the earliest eligible ancilla so
    ``w_2q`` stays exact across pipelined IQPE rounds.
    """
    ops = list(circ.ops)
    wire_ops, pos_in_wire = _build_wire_index(ops)
    rzz_blocks, by_targ_pos = _find_rzz_blocks(ops, wire_ops, pos_in_wire)
    uncond_blocks = [b for b in rzz_blocks if b.uncond]
    if not uncond_blocks:
        return circ, False

    ext_in = set(circ.inputs)
    ext_out = set(circ.outputs)
    bit_def = _build_bit_def_idx(ops)
    pre_snap, final_w2q = _compute_w2q_timeline(circ.inputs, ops)

    blocks_by_wire: Dict[str, List[_RzzBlock]] = {}
    for b in uncond_blocks:
        blocks_by_wire.setdefault(b.ctrl, []).append(b)
        blocks_by_wire.setdefault(b.targ, []).append(b)

    # Sort candidate ancillas in topological order of their preparation index
    ordered_ancs = sorted(
        (wire_ops[anc][0], anc) for anc in blocks_by_wire if anc not in ext_in
    )
    use_single = single_ancilla and len(ordered_ancs) <= 32

    chosen: List[Tuple[str, str, int, int, _RzzBlock, AffinePhase]] = []
    used_indices: Set[int] = set()
    used_wires_touched: Set[str] = set()

    for p_idx, anc in ordered_ancs:
        if anc in used_wires_touched:
            continue
        anc_lst = wire_ops[anc]
        if len(anc_lst) < 3:
            continue
        prep = ops[p_idx]
        if prep.kind != "PX" or prep.cond is not None or prep.phase.sign_bits:
            continue
        alpha = prep.phase
        first_after = anc_lst[1]

        best_cand: Optional[Tuple[Tuple[int, int], str, int, _RzzBlock]] = None
        for blk in blocks_by_wire[anc]:
            s = blk.targ if blk.ctrl == anc else blk.ctrl
            if s == anc or (not use_single and s in used_wires_touched):
                continue
            pos_insert = first_after
            s_lst = wire_ops[s]
            if s not in ext_in and s_lst[0] >= pos_insert:
                continue
            if s not in ext_out and s_lst[-1] < pos_insert:
                continue
            if not _all_z_diag_in_range(ops, wire_ops, by_targ_pos, anc, p_idx, blk.k1):
                continue
            if not _all_z_diag_in_range(ops, wire_ops, by_targ_pos, s, pos_insert - 1, blk.k1):
                continue
            theta_ph = ops[blk.kz].phase
            if not _bits_defined_before(_phase_used_bits(theta_ph), bit_def, pos_insert):
                continue
            if not _bits_defined_before(_phase_used_bits(alpha), bit_def, pos_insert):
                continue
            if (
                p_idx in used_indices
                or pos_insert in used_indices
                or blk.k1 in used_indices
                or blk.kz in used_indices
                or blk.k2 in used_indices
            ):
                continue
            d_s = _wire_w2q_at_index(wire_ops, pre_snap, final_w2q, s, pos_insert)
            key = (d_s, blk.k1)
            if best_cand is None or key < best_cand[0]:
                best_cand = (key, s, pos_insert, blk)

        if best_cand is not None:
            _, s, pos_insert, blk = best_cand
            chosen.append((anc, s, p_idx, pos_insert, blk, alpha))
            used_indices.update((p_idx, pos_insert, blk.k1, blk.kz, blk.k2))
            used_wires_touched.add(anc)
            used_wires_touched.add(s)
            if use_single:
                break

    if not chosen:
        return circ, False

    del_set: Set[int] = set()
    insert_before: Dict[int, List[LMOp]] = {}
    for anc, s, p_idx, pos_insert, blk, alpha in chosen:
        theta_ph = ops[blk.kz].phase
        del_set.update((p_idx, blk.k1, blk.kz, blk.k2))
        rep: List[LMOp] = [
            LMOp("PX", anc, "", theta_ph, None),
            LMOp("CX", s, anc, _ZERO_PHASE, None),
        ]
        if not alpha.is_zero():
            rep.append(LMOp("Z", anc, "", alpha, None))
        insert_before.setdefault(pos_insert, []).extend(rep)
        _record(trace, "f3_rzz_left_boundary_absorb", anc=anc, partner=s)

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in insert_before:
            new_ops.extend(insert_before[idx])
        if idx not in del_set:
            new_ops.append(op)

    return _rebuild(circ, new_ops), True


def _subrule_1c_right_boundary(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    *,
    target_anc: Optional[str] = None,
    single_ancilla: bool = True,
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-rule 1C (Right Boundary):
    ``Rzz(anc, s, theta); [Z-diag]; MX(anc, b) -> [Z-diag]; CX(s, anc); Z(anc, theta); MX(anc, b); Z(s, b)``.
    Caller must guard feedforward eligibility!
    """
    ops = list(circ.ops)
    wire_ops, pos_in_wire = _build_wire_index(ops)
    rzz_blocks, by_targ_pos = _find_rzz_blocks(ops, wire_ops, pos_in_wire)
    uncond_blocks = [b for b in rzz_blocks if b.uncond]
    if not uncond_blocks:
        return circ, False

    ext_out = set(circ.outputs)
    pre_snap, final_w2q = _compute_w2q_timeline(circ.inputs, ops)

    blocks_by_wire: Dict[str, List[_RzzBlock]] = {}
    for b in uncond_blocks:
        blocks_by_wire.setdefault(b.ctrl, []).append(b)
        blocks_by_wire.setdefault(b.targ, []).append(b)

    if target_anc is not None:
        ordered_ancs = (
            [(wire_ops[target_anc][-1], target_anc)]
            if target_anc in blocks_by_wire and target_anc not in ext_out
            else []
        )
    else:
        ordered_ancs = sorted(
            (wire_ops[anc][-1], anc) for anc in blocks_by_wire if anc not in ext_out
        )
    use_single = single_ancilla and len(ordered_ancs) <= 32

    chosen: List[Tuple[str, str, int, str, _RzzBlock]] = []
    used_indices: Set[int] = set()
    used_wires_touched: Set[str] = set()

    for m_idx, anc in ordered_ancs:
        if anc in used_wires_touched:
            continue
        m_op = ops[m_idx]
        if m_op.kind != "MX" or m_op.cond is not None:
            continue
        b_bit = m_op.other

        best_cand: Optional[Tuple[Tuple[int, int, int], str, _RzzBlock]] = None
        for blk in blocks_by_wire[anc]:
            s = blk.targ if blk.ctrl == anc else blk.ctrl
            if s == anc or (not use_single and s in used_wires_touched):
                continue
            s_lst = wire_ops[s]
            if s not in ext_out and s_lst[-1] <= m_idx:
                continue
            if not _all_z_diag_in_range(ops, wire_ops, by_targ_pos, anc, blk.k2, m_idx):
                continue
            if not _all_z_diag_in_range(ops, wire_ops, by_targ_pos, s, blk.k2, m_idx):
                continue
            if (
                m_idx in used_indices
                or blk.k1 in used_indices
                or blk.kz in used_indices
                or blk.k2 in used_indices
            ):
                continue
            has_z = _wire_has_fusible_z_around(ops, wire_ops, by_targ_pos, s, m_idx)
            d_s = _wire_w2q_at_index(wire_ops, pre_snap, final_w2q, s, blk.k1)
            key = (0 if has_z else 1, -d_s, -blk.k1)
            if best_cand is None or key < best_cand[0]:
                best_cand = (key, s, blk)

        if best_cand is not None:
            _, s, blk = best_cand
            chosen.append((anc, s, m_idx, b_bit, blk))
            used_indices.update((m_idx, blk.k1, blk.kz, blk.k2))
            used_wires_touched.add(anc)
            used_wires_touched.add(s)
            if use_single:
                break

    if not chosen:
        return circ, False

    del_set: Set[int] = set()
    insert_before: Dict[int, List[LMOp]] = {}
    insert_after: Dict[int, List[LMOp]] = {}
    for anc, s, m_idx, b_bit, blk in chosen:
        theta_ph = ops[blk.kz].phase
        del_set.update((blk.k1, blk.kz, blk.k2))
        pre_rep: List[LMOp] = [LMOp("CX", s, anc, _ZERO_PHASE, None)]
        if not theta_ph.is_zero():
            pre_rep.append(LMOp("Z", anc, "", theta_ph, None))
        insert_before.setdefault(m_idx, []).extend(pre_rep)
        insert_after.setdefault(m_idx, []).append(
            LMOp("Z", s, "", AffinePhase(Fraction(0), frozenset({b_bit})), None)
        )
        _record(trace, "f3_rzz_right_boundary_absorb", anc=anc, partner=s, bit=b_bit)

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in insert_before:
            new_ops.extend(insert_before[idx])
        if idx not in del_set:
            new_ops.append(op)
        if idx in insert_after:
            new_ops.extend(insert_after[idx])

    return _rebuild(circ, new_ops), True


def pass_det_meas_and_rzz_boundary(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    allow_feedforward: bool = True,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass 1: Deterministic eigenstate-measurement contraction (1A), diagonal ``Rzz``
    ``Z``-commutation fusion (1B), and left/right ``Rzz`` boundary absorption (1C).
    """
    cur = circ
    any_changed = False

    if any(op.kind in ("RESET_Z", "RESET_X") for op in cur.ops):
        cur = lower_resets(cur)
        any_changed = True
        _record(trace, "f3_lower_resets")

    init_ff = int(compute_stats(cur)["feedforward_ops"])
    can_ff = bool(allow_feedforward) and (init_ff > 0)

    # Fixed-point loop across 1A, 1B, and 1C
    for _ in range(16):
        round_changed = False

        cur1, ch1 = _subrule_1a_det_meas_contract(cur, trace)
        if ch1:
            cur = cur1
            round_changed = True

        cur2, ch2 = _subrule_1b_z_fuse_across_rzz(cur, trace)
        if ch2:
            cur = cur2
            round_changed = True

        # Left & Right boundary interleaved in topological ancilla order so w_2q stays exact!
        rb_fired = False
        for _step in range(64):
            local_tr: List[Dict[str, Any]] = []
            cur3, ch3 = _subrule_1c_left_boundary(cur, local_tr)
            if ch3:
                cur = cur3
                if trace is not None:
                    trace.extend(local_tr)
                round_changed = True
                # Immediately pair Right Boundary on the same ancilla (keeps pipelined w_2q exact!)
                if can_ff and len(local_tr) == 1:
                    anc_name = local_tr[0].get("detail", {}).get("anc")
                    if anc_name:
                        cur4, ch4 = _subrule_1c_right_boundary(cur, trace, target_anc=anc_name)
                        if ch4:
                            cur = cur4
                            rb_fired = True
                continue
            if can_ff:
                cur4, ch4 = _subrule_1c_right_boundary(cur, trace)
                if ch4:
                    cur = cur4
                    round_changed = True
                    rb_fired = True
                    continue
            break

        if rb_fired:
            cur5, ch5 = _subrule_1b_z_fuse_across_rzz(cur, trace)
            if ch5:
                cur = cur5
            cur6, ch6 = pass_seed_norm(cur, trace)
            if ch6:
                cur = cur6

        if round_changed:
            any_changed = True
        else:
            break

    if not any_changed:
        return circ, False
    return cur, True


# ===========================================================================
# PASS 2: Full PX(0) Free Coordinate-Shift 3-CNOT Mux, Companion 1Q Euler Fold,
#         and Exact Conditional-CZ + CX Clifford Absorption
# ===========================================================================

def _order_diff_bits_by_depth(
    diff: int,
    bit_to_cw: Sequence[str],
    sim_d: Dict[str, int],
) -> List[str]:
    """Order control wires in ``diff`` by ascending current 2Q depth (optimal local D2Q)."""
    cws: List[str] = []
    d = diff
    while d:
        lsb = d & -d
        cws.append(bit_to_cw[lsb.bit_length() - 1])
        d ^= lsb
    if len(cws) > 1:
        cws.sort(key=lambda cw: sim_d[cw])
    return cws


def _simulate_path_cost(
    start_mask: int,
    visit_order: Sequence[int],
    final_mask: int,
    t_wire: str,
    bit_to_cw: Sequence[str],
    base_w2q: Dict[str, int],
) -> Tuple[int, int, int, List[Tuple[str, int]]]:
    """Simulate CNOT/CZ path ``start_mask -> v_0 -> ... -> v_{k-1} -> final_mask``.

    Returns ``(cx_count, max_depth, t_depth, steps)`` where each step is ``(ctrl_wire, new_mask)``
    for each emitted 2Q gate, plus emission positions can be reconstructed from ``visit_order``.
    """
    sim_d = dict(base_w2q)
    sim_d[t_wire] = 0
    cur = start_mask
    cx_count = 0
    steps: List[Tuple[str, int]] = []

    for nxt in visit_order:
        diff = cur ^ nxt
        if diff:
            for cw in _order_diff_bits_by_depth(diff, bit_to_cw, sim_d):
                d = max(sim_d[cw], sim_d[t_wire]) + 1
                sim_d[cw] = d
                sim_d[t_wire] = d
                cur ^= (1 << bit_to_cw.index(cw))
                cx_count += 1
                steps.append((cw, cur))

    diff = cur ^ final_mask
    if diff:
        for cw in _order_diff_bits_by_depth(diff, bit_to_cw, sim_d):
            d = max(sim_d[cw], sim_d[t_wire]) + 1
            sim_d[cw] = d
            sim_d[t_wire] = d
            cur ^= (1 << bit_to_cw.index(cw))
            cx_count += 1
            steps.append((cw, cur))

    max_d = max(sim_d.values()) if sim_d else 0
    return cx_count, max_d, sim_d[t_wire], steps


def _synthesize_best_open_path(
    start_mask: int,
    parities: Dict[int, Fraction],
    final_mask: int,
    t_wire: str,
    bit_to_cw: Sequence[str],
    base_w2q: Dict[str, int],
) -> Tuple[int, int, int, List[int]]:
    """Find optimal ``visit_order`` for ``parities`` (excluding ``start_mask``) from ``start_mask``
    to ``final_mask``, minimizing ``(cx_count, max_depth, t_depth)``.
    """
    nodes = [m for m in parities if m != start_mask]
    k = len(nodes)
    if k == 0:
        cx, md, td, _ = _simulate_path_cost(start_mask, (), final_mask, t_wire, bit_to_cw, base_w2q)
        return cx, md, td, []

    if k <= 5:
        # Exact exhaustive search over <= 120 permutations with exact depth simulation!
        best_key = (1 << 30, 1 << 30, 1 << 30)
        best_order: List[int] = list(nodes)
        for perm in itertools.permutations(nodes):
            # Fast lower-bound pruning on exact CNOT count
            cx_est = _popcount(start_mask ^ perm[0]) + _popcount(perm[-1] ^ final_mask)
            for j in range(k - 1):
                cx_est += _popcount(perm[j] ^ perm[j + 1])
            if cx_est > best_key[0]:
                continue
            cx, md, td, _ = _simulate_path_cost(start_mask, perm, final_mask, t_wire, bit_to_cw, base_w2q)
            key = (cx, md, td)
            if key < best_key:
                best_key = key
                best_order = list(perm)
        return best_key[0], best_key[1], best_key[2], best_order

    if k <= 10:
        # Exact Held-Karp DP minimizing exact CNOT count (with depth tie-breaking via bit weights)
        full = (1 << k) - 1
        dist_start = [_popcount(start_mask ^ nodes[j]) for j in range(k)]
        dist_end = [_popcount(nodes[j] ^ final_mask) for j in range(k)]
        dist_mat = [[_popcount(nodes[i] ^ nodes[j]) for j in range(k)] for i in range(k)]

        # Precompute small depth-bias tie-breaker per edge (prefer lower-depth controls early)
        def _edge_bias(m1: int, m2: int) -> int:
            diff = m1 ^ m2
            s = 0
            while diff:
                lsb = diff & -diff
                s += base_w2q[bit_to_cw[lsb.bit_length() - 1]]
                diff ^= lsb
            return s

        INF = 1 << 30
        dp: List[List[Tuple[int, int]]] = [[(INF, INF)] * k for _ in range(1 << k)]
        parent: List[List[int]] = [[-1] * k for _ in range(1 << k)]

        for j in range(k):
            dp[1 << j][j] = (dist_start[j], _edge_bias(start_mask, nodes[j]))

        for mask in range(1, 1 << k):
            row = dp[mask]
            for last in range(k):
                c_cx, c_b = row[last]
                if c_cx >= INF:
                    continue
                rem = full ^ mask
                while rem:
                    lsb = rem & -rem
                    nxt = lsb.bit_length() - 1
                    rem ^= lsb
                    nmask = mask | lsb
                    ncx = c_cx + dist_mat[last][nxt]
                    nb = c_b + _edge_bias(nodes[last], nodes[nxt])
                    if (ncx, nb) < dp[nmask][nxt]:
                        dp[nmask][nxt] = (ncx, nb)
                        parent[nmask][nxt] = last

        best_end = -1
        best_tot = (INF, INF)
        for last in range(k):
            c_cx, c_b = dp[full][last]
            tot = (c_cx + dist_end[last], c_b)
            if tot < best_tot:
                best_tot = tot
                best_end = last

        order_idx: List[int] = []
        cur_mask = full
        cur_last = best_end
        while cur_last != -1:
            order_idx.append(cur_last)
            prev = parent[cur_mask][cur_last]
            cur_mask ^= (1 << cur_last)
            cur_last = prev
        order_idx.reverse()
        order = [nodes[idx] for idx in order_idx]
        cx, md, td, _ = _simulate_path_cost(start_mask, order, final_mask, t_wire, bit_to_cw, base_w2q)
        return cx, md, td, order

    # Greedy nearest-Hamming-neighbor with depth-aware tie-breaking for 11 <= k <= 32
    rem_set = list(nodes)
    cur_m = start_mask
    order = []
    sim_d = dict(base_w2q)
    sim_d[t_wire] = 0
    while rem_set:
        best_pos = 0
        best_k = (1 << 30, 1 << 30, 1 << 30)
        for idx_r, cand in enumerate(rem_set):
            d_cur = _popcount(cur_m ^ cand)
            d_fin = -_popcount(final_mask ^ cand)
            diff = cur_m ^ cand
            max_cw = 0
            while diff:
                lsb = diff & -diff
                w_d = sim_d[bit_to_cw[lsb.bit_length() - 1]]
                if w_d > max_cw:
                    max_cw = w_d
                diff ^= lsb
            key = (d_cur, max_cw, d_fin)
            if key < best_k:
                best_k = key
                best_pos = idx_r
        chosen_m = rem_set.pop(best_pos)
        for cw in _order_diff_bits_by_depth(cur_m ^ chosen_m, bit_to_cw, sim_d):
            d = max(sim_d[cw], sim_d[t_wire]) + 1
            sim_d[cw] = d
            sim_d[t_wire] = d
        cur_m = chosen_m
        order.append(chosen_m)

    cx, md, td, _ = _simulate_path_cost(start_mask, order, final_mask, t_wire, bit_to_cw, base_w2q)
    return cx, md, td, order


def _subrule_2a_px0_free_shift(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-rule 2A: Full ``PX(t, 0)`` free coordinate-shift 3-CNOT mux (and exact X-dual
    ``PZ(t, 0)`` free coordinate-shift 3-CZ mux) with depth-aware Hamiltonian path synthesis.
    """
    ops = list(circ.ops)
    n = len(ops)
    if n < 3:
        return circ, False

    ext_in = set(circ.inputs)
    ext_out = set(circ.outputs)
    wire_ops, pos_in_wire = _build_wire_index(ops)
    pre_snap, final_w2q = _compute_w2q_timeline(circ.inputs, ops)
    _, by_targ_pos = _find_rzz_blocks(ops, wire_ops, pos_in_wire)

    scalar = circ.scalar
    del_set: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    used_indices: Set[int] = set()
    used_wires: Set[str] = set()
    changed = False

    for t, t_lst in wire_ops.items():
        if t in ext_in or t in used_wires or len(t_lst) < 3:
            continue
        p_idx = t_lst[0]
        prep = ops[p_idx]
        if prep.cond is not None or not prep.phase.is_const():
            continue
        if prep.kind == "PX":
            is_dual = False
        elif prep.kind == "PZ":
            is_dual = True
        else:
            continue

        # Collect maximal prefix of single-target phase-poly ops on t:
        #   PX mode: {CX(*, t), const Z(t, *), const X(t, 1)}
        #   PZ mode (exact H-dual): {CZ(*, t), const X(t, *), const Z(t, 1)}
        block_idxs: List[int] = []
        ctrl_wires: List[str] = []
        ctrl_seen: Set[str] = set()
        twoq_count = 0
        rot_count = 0

        k = 1
        while k < len(t_lst):
            idx = t_lst[k]
            op = ops[idx]
            if op.cond is not None:
                break
            if not is_dual:
                if op.kind == "CX" and op.other == t:
                    twoq_count += 1
                    if op.wire not in ctrl_seen:
                        ctrl_seen.add(op.wire)
                        ctrl_wires.append(op.wire)
                    block_idxs.append(idx)
                    k += 1
                    continue
                if op.kind == "Z" and op.phase.is_const():
                    rot_count += 1
                    block_idxs.append(idx)
                    k += 1
                    continue
                if op.kind == "X" and op.phase.is_const() and op.phase.offset == 1:
                    block_idxs.append(idx)
                    k += 1
                    continue
                break
            else:
                if op.kind == "CZ":
                    cw = op.other if op.wire == t else op.wire
                    twoq_count += 1
                    if cw not in ctrl_seen:
                        ctrl_seen.add(cw)
                        ctrl_wires.append(cw)
                    block_idxs.append(idx)
                    k += 1
                    continue
                if op.kind == "X" and op.phase.is_const():
                    rot_count += 1
                    block_idxs.append(idx)
                    k += 1
                    continue
                if op.kind == "Z" and op.phase.is_const() and op.phase.offset == 1:
                    block_idxs.append(idx)
                    k += 1
                    continue
                break

        if twoq_count < 2 or rot_count < 1:
            continue

        last_prefix_idx = block_idxs[-1]
        # Trailing pull-in for commuting final 2Q gate on an already-used control wire
        # (e.g. CZ(t, c) separated from the last X(t, *) only by Z-diagonal ops on t, or
        # CX(c, t) separated from the last Z(t, *) only by X-diagonal ops on t).
        k_scan = k
        pulled_idxs: List[int] = []
        while k_scan < len(t_lst):
            idx = t_lst[k_scan]
            op = ops[idx]
            if not is_dual:
                if op.kind == "CX" and op.cond is None and op.other == t and op.wire in ctrl_seen:
                    pulled_idxs.append(idx)
                    twoq_count += 1
                    k_scan += 1
                    continue
                if _is_x_diag_on_wire(op, t):
                    k_scan += 1
                    continue
                break
            else:
                if op.kind == "CZ" and op.cond is None:
                    cw = op.other if op.wire == t else op.wire
                    if cw in ctrl_seen:
                        pulled_idxs.append(idx)
                        twoq_count += 1
                        k_scan += 1
                        continue
                if _is_z_diag_on_wire(op, t):
                    k_scan += 1
                    continue
                break

        all_block_idxs = block_idxs + pulled_idxs

        def _validate_and_find_emit(cand_block: List[int], cand_prefix_last: int) -> Optional[Tuple[int, List[str]]]:
            c_set = set(cand_block)
            c_ctrls: List[str] = []
            c_seen: Set[str] = set()
            c_2q = 0
            c_rot = 0
            for idx in cand_block:
                op = ops[idx]
                if (not is_dual and op.kind == "CX") or (is_dual and op.kind == "CZ"):
                    cw = op.wire if not is_dual else (op.other if op.wire == t else op.wire)
                    c_2q += 1
                    if cw not in c_seen:
                        c_seen.add(cw)
                        c_ctrls.append(cw)
                elif (not is_dual and op.kind == "Z") or (is_dual and op.kind == "X"):
                    c_rot += 1
            if c_2q < 2 or c_rot < 1:
                return None
            if any(cw in used_wires for cw in c_ctrls):
                return None
            if p_idx in used_indices or any(idx in used_indices for idx in cand_block):
                return None
            lo_e = cand_block[0]
            hi_e = cand_prefix_last
            for cw in c_ctrls:
                cw_lst = wire_ops[cw]
                if cw not in ext_in:
                    lo_e = max(lo_e, cw_lst[0] + 1)
                if cw not in ext_out:
                    hi_e = min(hi_e, cw_lst[-1] - 1)
            if lo_e > hi_e:
                return None
            e_pos = lo_e
            # Never insert strictly inside a 3-op Rzz(other, cw, theta) block on any control wire:
            # ops[e_pos] is preceded by full_rep, so blk.k1 < e_pos <= blk.k2 splits the sandwich!
            shifted = True
            while shifted:
                shifted = False
                for cw in c_ctrls:
                    cw_lst = wire_ops[cw]
                    p_near = bisect_left(cw_lst, e_pos)
                    for p_cand in (p_near - 2, p_near - 1):
                        if p_cand >= 0:
                            blk = by_targ_pos.get((cw, p_cand))
                            if blk is not None and blk.k1 < e_pos <= blk.k2:
                                e_pos = blk.k2 + 1
                                if e_pos > hi_e:
                                    return None
                                shifted = True
                                break
                    if shifted:
                        break
            for cw in c_ctrls:
                cw_2q = [
                    idx for idx in cand_block
                    if (ops[idx].kind == "CX" and ops[idx].wire == cw)
                    or (ops[idx].kind == "CZ" and (ops[idx].wire == cw or ops[idx].other == cw))
                ]
                span_lo = min(cw_2q[0], e_pos)
                span_hi = max(cw_2q[-1], e_pos)
                cw_lst = wire_ops[cw]
                p0 = bisect_left(cw_lst, span_lo)
                p1 = bisect_right(cw_lst, span_hi)
                p_it = p0
                while p_it < p1:
                    c_idx = cw_lst[p_it]
                    if c_idx in c_set:
                        p_it += 1
                        continue
                    blk = by_targ_pos.get((cw, p_it))
                    if (
                        blk is not None
                        and p_it + 2 < p1
                        and blk.k1 not in c_set
                        and blk.kz not in c_set
                        and blk.k2 not in c_set
                        and not (blk.k1 < e_pos <= blk.k2)
                    ):
                        p_it += 3
                        continue
                    if _is_z_diag_on_wire(ops[c_idx], cw):
                        p_it += 1
                        continue
                    return None
            return e_pos, c_ctrls

        val_res = _validate_and_find_emit(all_block_idxs, last_prefix_idx)
        if val_res is None:
            # Fallback: trim trailing 2Q gates after the last rotation on NEW wires that
            # failed commutation, pulling only commuting trailing 2Q gates on core controls!
            rot_kind_chk = "X" if is_dual else "Z"
            last_rot_pos = -1
            for bi, idx in enumerate(block_idxs):
                if ops[idx].kind == rot_kind_chk:
                    last_rot_pos = bi
            if last_rot_pos < 0:
                continue
            core_block = block_idxs[: last_rot_pos + 1]
            core_ctrls: Set[str] = set()
            for idx in core_block:
                op = ops[idx]
                if (not is_dual and op.kind == "CX") or (is_dual and op.kind == "CZ"):
                    core_ctrls.add(op.wire if not is_dual else (op.other if op.wire == t else op.wire))
            trimmed_pulled: List[int] = []
            # Scan all ops on t after core_block[-1] across commuting diagonal ops on t
            k_after = 1 + last_rot_pos + 1
            while k_after < len(t_lst):
                idx = t_lst[k_after]
                op = ops[idx]
                if not is_dual:
                    if op.kind == "CX" and op.cond is None and op.other == t and op.wire in core_ctrls:
                        trimmed_pulled.append(idx)
                        k_after += 1
                        continue
                    if _is_x_diag_on_wire(op, t):
                        k_after += 1
                        continue
                    break
                else:
                    if op.kind == "CZ" and op.cond is None:
                        cw = op.other if op.wire == t else op.wire
                        if cw in core_ctrls:
                            trimmed_pulled.append(idx)
                            k_after += 1
                            continue
                    if _is_z_diag_on_wire(op, t):
                        k_after += 1
                        continue
                    break
            all_block_idxs = core_block + trimmed_pulled
            last_prefix_idx = core_block[-1]
            val_res = _validate_and_find_emit(all_block_idxs, last_prefix_idx)
            if val_res is None:
                continue

        emit_pos, ctrl_wires = val_res
        twoq_count = sum(
            1 for idx in all_block_idxs
            if (not is_dual and ops[idx].kind == "CX") or (is_dual and ops[idx].kind == "CZ")
        )

        # Extract exact phase polynomial over F_2 bitmasks (0..len(ctrl)-1 = controls, len(ctrl) = t)
        bit_to_cw = list(ctrl_wires)
        cw_to_bit = {cw: bi for bi, cw in enumerate(bit_to_cw)}
        init_t_mask = 1 << len(bit_to_cw)

        cur_mask = init_t_mask
        cur_const = 0
        poly: Dict[int, Fraction] = {}
        extra_sc = Fraction(0)

        def _add_term(m: int, cbit: int, ang: Fraction) -> None:
            nonlocal extra_sc
            a = ang % 2
            if a == 0:
                return
            if cbit == 1:
                extra_sc = (extra_sc + a) % 2
                a = (-a) % 2
            nv = (poly.get(m, Fraction(0)) + a) % 2
            if nv == 0:
                poly.pop(m, None)
            else:
                poly[m] = nv

        init_phase = prep.phase.offset % 2
        if init_phase != 0:
            _add_term(cur_mask, 0, init_phase)

        for idx in all_block_idxs:
            op = ops[idx]
            if (not is_dual and op.kind == "CX") or (is_dual and op.kind == "CZ"):
                cw = op.wire if not is_dual else (op.other if op.wire == t else op.wire)
                cur_mask ^= (1 << cw_to_bit[cw])
            elif (not is_dual and op.kind == "X") or (is_dual and op.kind == "Z"):
                cur_const ^= 1
            else:
                _add_term(cur_mask, cur_const, op.phase.offset)

        final_mask = cur_mask
        final_const = cur_const

        # Compute base 2Q depths of control wires right before emit_pos
        base_w2q: Dict[str, int] = {
            cw: _wire_w2q_at_index(wire_ops, pre_snap, final_w2q, cw, emit_pos)
            for cw in ctrl_wires
        }

        # Original block cost metrics
        orig_sim = dict(base_w2q)
        orig_sim[t] = 0
        for idx in all_block_idxs:
            op = ops[idx]
            if (not is_dual and op.kind == "CX") or (is_dual and op.kind == "CZ"):
                cw = op.wire if not is_dual else (op.other if op.wire == t else op.wire)
                d = max(orig_sim[cw], orig_sim[t]) + 1
                orig_sim[cw] = d
                orig_sim[t] = d
        orig_max_d = max(orig_sim.values()) if orig_sim else 0
        orig_t_d = orig_sim[t]
        orig_cx = twoq_count
        orig_nc = (1 if (init_phase * 2).denominator != 1 else 0) + sum(
            1 for idx in all_block_idxs
            if ops[idx].kind in ("Z", "X") and (ops[idx].phase.offset * 2).denominator != 1
        )
        orig_tot = len(all_block_idxs)
        orig_cost = (orig_cx, orig_nc, orig_max_d, orig_t_d, orig_tot)

        # Search ALL candidate coordinate shifts delta = m0 ^ init_t_mask (plus delta = 0)
        cand_deltas: List[int] = [0]
        seen_deltas: Set[int] = {0}
        if len(poly) <= 32:
            for m0 in poly:
                dlt = m0 ^ init_t_mask
                if dlt not in seen_deltas:
                    seen_deltas.add(dlt)
                    cand_deltas.append(dlt)
            if not poly:
                dlt = final_mask ^ init_t_mask
                if dlt not in seen_deltas:
                    seen_deltas.add(dlt)
                    cand_deltas.append(dlt)

        x_flips = (0, 1) if final_const == 1 else (0,)
        best_cost = orig_cost
        best_synth: Optional[Tuple[Fraction, List[LMOp], Fraction]] = None

        for delta in cand_deltas:
            for x_flip in x_flips:
                shifted: Dict[int, Fraction] = {}
                sc_flip = Fraction(0)
                if x_flip:
                    for m, ang in poly.items():
                        sc_flip = (sc_flip + ang) % 2
                        shifted[m ^ delta] = (-ang) % 2
                else:
                    for m, ang in poly.items():
                        shifted[m ^ delta] = ang

                sh_final = final_mask ^ delta
                sh_fconst = final_const ^ x_flip
                p0 = shifted.pop(init_t_mask, Fraction(0))

                new_cx, new_md, new_td, order = _synthesize_best_open_path(
                    init_t_mask, shifted, sh_final, t, bit_to_cw, base_w2q
                )
                new_nc = (1 if (p0 * 2).denominator != 1 else 0) + sum(
                    1 for ang in shifted.values() if (ang * 2).denominator != 1
                )
                new_tot = new_cx + len(shifted) + (1 if sh_fconst == 1 else 0)
                cand_cost = (new_cx, new_nc, new_md, new_td, new_tot)
                if cand_cost < best_cost:
                    # Materialize ops for best candidate
                    _, _, _, steps = _simulate_path_cost(
                        init_t_mask, order, sh_final, t, bit_to_cw, base_w2q
                    )
                    rot_kind = "X" if is_dual else "Z"
                    flip_kind = "Z" if is_dual else "X"
                    twoq_kind = "CZ" if is_dual else "CX"

                    emitted: List[LMOp] = []
                    rem_emit = dict(shifted)
                    for cw, new_m in steps:
                        emitted.append(LMOp(twoq_kind, cw, t, _ZERO_PHASE, None))
                        if new_m in rem_emit:
                            ang_emit = rem_emit.pop(new_m)
                            if ang_emit != 0:
                                emitted.append(LMOp(rot_kind, t, "", AffinePhase(ang_emit), None))
                    if sh_fconst == 1:
                        emitted.append(LMOp(flip_kind, t, "", _ONE_PHASE, None))

                    best_cost = cand_cost
                    best_synth = (p0, emitted, (extra_sc + sc_flip) % 2)

        if best_synth is None:
            continue

        p0, emitted_ops, sc_add = best_synth
        prep_kind = "PZ" if is_dual else "PX"
        full_rep = [LMOp(prep_kind, t, "", AffinePhase(p0), None)] + emitted_ops
        del_set.add(p_idx)
        del_set.update(all_block_idxs)
        insert_at.setdefault(emit_pos, []).extend(full_rep)
        used_indices.add(p_idx)
        used_indices.add(emit_pos)
        used_indices.update(all_block_idxs)
        used_wires.add(t)
        used_wires.update(ctrl_wires)
        if sc_add != 0:
            scalar = scalar.add_phase(sc_add)
        changed = True
        _record(
            trace,
            "f3_px0_free_shift_mux" if not is_dual else "f3_pz0_free_shift_mux",
            target=t,
            old_2q=orig_cx,
            new_2q=best_cost[0],
        )

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in insert_at:
            new_ops.extend(insert_at[idx])
        if idx not in del_set:
            new_ops.append(op)

    return _rebuild(circ, new_ops, scalar=scalar), True


def _subrule_2a_euler_zhz_fold(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Companion 1Q Euler fold across Z-diagonal ops:
      ``Z(w, a); H(w); Z(w, 1/2) -> Z(w, a + 3/2); X(w, 3/2)`` (+ scalar ``+1/4``)
      ``Z(w, a); H(w); Z(w, 3/2) -> Z(w, a + 1/2); X(w, 1/2)`` (+ scalar ``+7/4``)
    """
    ops_list: List[Optional[LMOp]] = list(circ.ops)
    n = len(ops_list)
    if n < 3:
        return circ, False

    wire_ops, pos_in_wire = _build_wire_index(circ.ops)
    _, by_targ_pos = _find_rzz_blocks(circ.ops, wire_ops, pos_in_wire)
    end_to_start_all: Dict[Tuple[str, int], int] = {
        (w, p + 2): p for (w, p) in by_targ_pos
    }

    scalar = circ.scalar
    repl_h: Dict[int, List[LMOp]] = {}
    changed = False

    for w, lst in wire_ops.items():
        m = len(lst)
        for p in range(1, m - 1):
            idx_h = lst[p]
            op_h = ops_list[idx_h]
            if op_h is None or op_h.kind != "H" or op_h.cond is not None:
                continue

            # Search backward across Z-diagonal ops on w for const Z(w, a)
            idx_z1 = -1
            q = p - 1
            while q >= 0:
                if (w, q) in end_to_start_all:
                    q = end_to_start_all[(w, q)] - 1
                    continue
                j = lst[q]
                if j in repl_h:
                    break
                oj = ops_list[j]
                if oj is None:
                    q -= 1
                    continue
                if oj.kind == "Z":
                    if oj.cond is None and oj.phase.is_const():
                        idx_z1 = j
                        break
                    q -= 1
                    continue
                if _is_z_diag_on_wire(oj, w):
                    q -= 1
                    continue
                break

            if idx_z1 < 0:
                continue

            # Search forward across Z-diagonal ops on w for const Z(w, 1/2 or 3/2)
            idx_z2 = -1
            q = p + 1
            while q < m:
                if (w, q) in by_targ_pos:
                    q += 3
                    continue
                j = lst[q]
                if j in repl_h:
                    break
                oj = ops_list[j]
                if oj is None:
                    q += 1
                    continue
                if oj.kind == "Z":
                    if oj.cond is None and oj.phase.is_const() and oj.phase.offset in (_HALF, _THREE_HALVES):
                        idx_z2 = j
                        break
                    q += 1
                    continue
                if _is_z_diag_on_wire(oj, w):
                    q += 1
                    continue
                break

            if idx_z2 < 0:
                continue

            oz1 = ops_list[idx_z1]
            oz2 = ops_list[idx_z2]
            assert oz1 is not None and oz2 is not None
            a_off = oz1.phase.offset
            if oz2.phase.offset == _HALF:
                new_a = (a_off + _THREE_HALVES) % 2
                x_off = _THREE_HALVES
                scalar = scalar.add_phase(_QUARTER)
            else:
                new_a = (a_off + _HALF) % 2
                x_off = _HALF
                scalar = scalar.add_phase(_SEVEN_QUARTERS)

            ops_list[idx_z1] = None
            ops_list[idx_z2] = None
            ops_list[idx_h] = None
            seq: List[LMOp] = []
            if new_a != 0:
                seq.append(LMOp("Z", w, "", AffinePhase(new_a), None))
            seq.append(LMOp("X", w, "", AffinePhase(x_off), None))
            repl_h[idx_h] = seq
            changed = True
            _record(trace, "f3_euler_zhz_fold", wire=w)

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for idx in range(n):
        if idx in repl_h:
            new_ops.extend(repl_h[idx])
        elif ops_list[idx] is not None:
            new_ops.append(ops_list[idx])  # type: ignore[arg-type]

    return _rebuild(circ, new_ops, scalar=scalar), True


def _subrule_2b_cond_cz_absorb(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Sub-rule 2B: Exact conditional-CZ + CX Clifford absorption:
      ``cond(p): CZ(a, b); CX(a, b) -> cond(p): Z(b, 3/2); CX(a, b); cond(p): Z(b, 1/2); cond(p): Z(a, 3/2)``
      ``CX(a, b); cond(p): CZ(a, b) -> cond(p): Z(b, 3/2); CX(a, b); cond(p): Z(b, 1/2); cond(p): Z(a, 1/2)``
    """
    ops = list(circ.ops)
    n = len(ops)
    if n < 2:
        return circ, False

    wire_ops, pos_in_wire = _build_wire_index(ops)
    bit_def = _build_bit_def_idx(ops)

    def _all_pred_in_range(w: str, i_lo: int, i_hi: int, pred) -> bool:
        lst = wire_ops[w]
        p = bisect_right(lst, i_lo)
        p_end = bisect_left(lst, i_hi)
        while p < p_end:
            if not pred(ops[lst[p]], w):
                return False
            p += 1
        return True

    del_set: Set[int] = set()
    repl_at: Dict[int, List[LMOp]] = {}
    used: Set[int] = set()
    used_wires: Set[str] = set()
    changed = False

    for i, op in enumerate(ops):
        if i in used or op.kind != "CZ" or op.cond is None or op.cond.is_const():
            continue
        p_cond = op.cond
        u, v = op.wire, op.other
        if u in used_wires or v in used_wires:
            continue
        u_lst = wire_ops[u]
        pu = pos_in_wire[(i, u)]

        matched = False

        # Direction 1: cond(p): CZ(u, v) followed by unconditional CX(a, b) with {a, b} == {u, v}
        q = pu + 1
        while q < len(u_lst):
            j = u_lst[q]
            oj = ops[j]
            if j in used:
                break
            if (
                oj.kind == "CX"
                and oj.cond is None
                and ((oj.wire == u and oj.other == v) or (oj.wire == v and oj.other == u))
            ):
                if _all_pred_in_range(v, i, j, _is_z_diag_on_wire):
                    a, b = oj.wire, oj.other
                    # Emit at j (cond(p): CZ commuted forward to right before CX(a, b))
                    del_set.add(i)
                    del_set.add(j)
                    repl_at[j] = [
                        LMOp("Z", b, "", AffinePhase(_THREE_HALVES), p_cond),
                        LMOp("CX", a, b, _ZERO_PHASE, None),
                        LMOp("Z", b, "", AffinePhase(_HALF), p_cond),
                        LMOp("Z", a, "", AffinePhase(_THREE_HALVES), p_cond),
                    ]
                    used.add(i)
                    used.add(j)
                    used_wires.add(a)
                    used_wires.add(b)
                    changed = True
                    matched = True
                    _record(trace, "f3_cond_cz_cx_absorb_fwd", ctrl=a, targ=b)
                break
            if _is_z_diag_on_wire(oj, u):
                q += 1
                continue
            break

        if matched:
            continue

        # Direction 2: unconditional CX(a, b) followed by cond(p): CZ(u, v) with {a, b} == {u, v}
        # Check backward on both u and v so CX(a, b); X(b, *); cond(p): CZ(a, b) is also found!
        for scan_w in (u, v):
            s_lst = wire_ops[scan_w]
            q = pos_in_wire[(i, scan_w)] - 1
            found_bwd = False
            while q >= 0:
                j = s_lst[q]
                oj = ops[j]
                if j in used:
                    break
                if (
                    oj.kind == "CX"
                    and oj.cond is None
                    and ((oj.wire == u and oj.other == v) or (oj.wire == v and oj.other == u))
                ):
                    a, b = oj.wire, oj.other
                    # Option A: move cond(p): CZ backward to j (all ops on both a, b Z-diag, p defined < j)
                    can_at_j = (
                        _all_pred_in_range(a, j, i, _is_z_diag_on_wire)
                        and _all_pred_in_range(b, j, i, _is_z_diag_on_wire)
                        and _bits_defined_before(set(p_cond.bits), bit_def, j)
                    )
                    # Option B: move CX(a, b) forward to i (ops on a Z-diag, ops on b X-diag)
                    can_at_i = (
                        _all_pred_in_range(a, j, i, _is_z_diag_on_wire)
                        and _all_pred_in_range(b, j, i, _is_x_diag_on_wire)
                    )
                    if can_at_j or can_at_i:
                        emit_idx = j if can_at_j else i
                        del_set.add(i)
                        del_set.add(j)
                        repl_at[emit_idx] = [
                            LMOp("Z", b, "", AffinePhase(_THREE_HALVES), p_cond),
                            LMOp("CX", a, b, _ZERO_PHASE, None),
                            LMOp("Z", b, "", AffinePhase(_HALF), p_cond),
                            LMOp("Z", a, "", AffinePhase(_HALF), p_cond),
                        ]
                        used.add(i)
                        used.add(j)
                        used_wires.add(a)
                        used_wires.add(b)
                        changed = True
                        found_bwd = True
                        _record(trace, "f3_cx_cond_cz_absorb_bwd", ctrl=a, targ=b)
                    break
                if _is_z_diag_on_wire(oj, scan_w):
                    q -= 1
                    continue
                break
            if found_bwd:
                break

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in repl_at:
            new_ops.extend(repl_at[idx])
        if idx not in del_set:
            new_ops.append(op)

    return _rebuild(circ, new_ops), True


def pass_px0_free_shift_and_cond_cz_absorb(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass 2: Full ``PX(t, 0)`` / ``PZ(t, 0)`` free coordinate-shift mux + companion 1Q Euler
    ``Z; H; Z(+-1/2)`` fold (2A) and exact conditional-CZ + CX Clifford absorption (2B).
    """
    cur = circ
    any_changed = False

    if any(op.kind in ("RESET_Z", "RESET_X") for op in cur.ops):
        cur = lower_resets(cur)
        any_changed = True
        _record(trace, "f3_lower_resets")

    def _p2_key(c: LinearMapCircuit) -> Tuple[int, int, int, int]:
        st = compute_stats(c)
        return (
            int(st["two_qubit"]),
            int(st["t_count"]),
            int(st["depth_2q"]),
            int(st["total_quantum_gates"]),
        )

    for _ in range(8):
        round_changed = False

        # Sub-rule 2A: free coordinate shift mux (may fire across multiple independent ancillas)
        tr1: List[Dict[str, Any]] = []
        c1, ch1 = _subrule_2a_px0_free_shift(cur, tr1)
        if ch1:
            c1_sn, _ = pass_seed_norm(c1, tr1)
            if _p2_key(c1_sn) < _p2_key(cur):
                cur = c1_sn
                if trace is not None:
                    trace.extend(tr1)
                round_changed = True

        # Companion 1Q Euler fold Z(a); H; Z(+-1/2) -> Z(a +- 3/2); X(+-1/2)
        c2, ch2 = _subrule_2a_euler_zhz_fold(cur, trace)
        if ch2:
            cur = c2
            round_changed = True

        # Sub-rule 2B: cond-CZ + CX Clifford absorption (strictly drops two_qubit!)
        for _ in range(64):
            c3, ch3 = _subrule_2b_cond_cz_absorb(cur, trace)
            if not ch3:
                break
            cur = c3
            round_changed = True

        if round_changed:
            cur_sn, _ = pass_seed_norm(cur, trace)
            cur = cur_sn
            any_changed = True
        else:
            break

    if not any_changed:
        return circ, False
    return cur, True


# ===========================================================================
# PASS 3: Commuting-Generalized Wire-Bend Collapse (WB-1/2/3) & |0>-Rooted
#         Balanced Binary CNOT-Tree Rebalancing
# ===========================================================================

@dataclass(frozen=True)
class _WBCandidate:
    wb_kind: str  # "WB1", "WB2", "WB3"
    b: str
    a: str
    prep_idx: int
    g2_idx: int
    tail_a: Tuple[int, ...]
    cone: Tuple[int, ...]
    cone_wires: FrozenSet[str]
    alpha_ph: AffinePhase
    beta: Fraction
    m_bit: str


def _match_mx_tail(
    ops: Sequence[LMOp],
    tail_idxs: Sequence[int],
    pub_bits: Set[str],
) -> Optional[Tuple[AffinePhase, str]]:
    if not tail_idxs:
        return None
    last = ops[tail_idxs[-1]]
    if last.kind == "MX":
        mid = tail_idxs[:-1]
        bit_name = last.other
    elif (
        last.kind == "MZ"
        and len(tail_idxs) >= 2
        and ops[tail_idxs[-2]].kind == "H"
        and ops[tail_idxs[-2]].cond is None
    ):
        mid = tail_idxs[:-2]
        bit_name = last.other
    else:
        return None
    if bit_name in pub_bits:
        return None
    acc = _ZERO_PHASE
    for i in mid:
        g = ops[i]
        if g.kind != "Z" or g.cond is not None or not acc.can_add(g.phase):
            return None
        acc = acc + g.phase
    return acc, bit_name


def _match_mz_x_tail(
    ops: Sequence[LMOp],
    tail_idxs: Sequence[int],
    pub_bits: Set[str],
) -> Optional[Tuple[AffinePhase, str]]:
    if not tail_idxs:
        return None
    last = ops[tail_idxs[-1]]
    if last.kind != "MZ" or last.other in pub_bits:
        return None
    acc = _ZERO_PHASE
    for i in tail_idxs[:-1]:
        g = ops[i]
        if g.kind != "X" or g.cond is not None or not acc.can_add(g.phase):
            return None
        acc = acc + g.phase
    return acc, last.other


def _compute_forward_cone(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    pos_in_wire: Dict[Tuple[int, str], int],
    bit_consumers: Dict[str, List[int]],
    prefix_idxs: Sequence[int],
    g2_idx: int,
    a_wire: str,
    tail_a_set: Set[int],
) -> Optional[Tuple[Tuple[int, ...], FrozenSet[str]]]:
    """Compute forward causal cone ``Cone(P)`` strictly within ``[min(P), g2_idx)`` via bounded BFS.

    Returns ``None`` if ``Cone(P)`` touches wire ``a_wire`` or defines a bit consumed by
    ``g2_idx`` or ``tail_a_set`` (or on ``a_wire`` at/before ``g2_idx``).
    Runs in O(|Cone(P)|).
    """
    if not prefix_idxs:
        return (), frozenset()

    visited: Set[int] = set()
    cone_wires: Set[str] = set()
    queue: deque[int] = deque()

    for idx in prefix_idxs:
        op = ops[idx]
        ws = _op_wires(op)
        if a_wire in ws:
            return None
        visited.add(idx)
        cone_wires.update(ws)
        queue.append(idx)

    while queue:
        u = queue.popleft()
        op_u = ops[u]
        for w in _op_wires(op_u):
            lst = wire_ops[w]
            p = pos_in_wire[(u, w)] + 1
            m = len(lst)
            while p < m:
                v = lst[p]
                if v >= g2_idx:
                    break
                if v in visited:
                    # Subsequent ops on w (< g2_idx) were already explored from v!
                    break
                op_v = ops[v]
                ws_v = _op_wires(op_v)
                if a_wire in ws_v:
                    return None
                visited.add(v)
                cone_wires.update(ws_v)
                queue.append(v)
                p += 1
        if op_u.kind in ("MZ", "MX"):
            for v in bit_consumers.get(op_u.other, ()):
                if v == g2_idx or v in tail_a_set:
                    return None
                if v < g2_idx and v not in visited:
                    op_v = ops[v]
                    ws_v = _op_wires(op_v)
                    if a_wire in ws_v:
                        return None
                    visited.add(v)
                    cone_wires.update(ws_v)
                    queue.append(v)

    return tuple(sorted(visited)), frozenset(cone_wires)


def _discover_wb_candidates(
    circ: LinearMapCircuit,
    ops: Sequence[LMOp],
    pub_bits: Set[str],
) -> List[_WBCandidate]:
    """Discover commuting-generalized WB-1 / WB-2 / WB-3 candidates in O(|ops|)."""
    wire_ops, pos_in_wire = _build_wire_index(ops)
    bit_def = _build_bit_def_idx(ops)
    bit_consumers: Dict[str, List[int]] = {}
    for i, op in enumerate(ops):
        if op.phase.bits:
            for b in op.phase.bits:
                bit_consumers.setdefault(b, []).append(i)
        if op.phase.sign_bits:
            for b in op.phase.sign_bits:
                bit_consumers.setdefault(b, []).append(i)
        if op.cond is not None and op.cond.bits:
            for b in op.cond.bits:
                bit_consumers.setdefault(b, []).append(i)

    ext_in = set(circ.inputs)
    cands: List[_WBCandidate] = []

    for b, b_idxs in wire_ops.items():
        if b in ext_in or len(b_idxs) < 2:
            continue
        prep_b = ops[b_idxs[0]]
        if prep_b.kind not in ("PX", "PZ") or prep_b.cond is not None or not prep_b.phase.is_const():
            continue
        beta = prep_b.phase.offset
        need_z_prefix = (prep_b.kind == "PX")

        for k in range(1, len(b_idxs)):
            g2_idx = b_idxs[k]
            g2 = ops[g2_idx]

            wb_kind: Optional[str] = None
            if g2.cond is None:
                if need_z_prefix and g2.kind == "CZ":
                    wb_kind = "WB1"
                elif (not need_z_prefix) and g2.kind == "CX" and g2.other == b:
                    wb_kind = "WB2"
                elif need_z_prefix and g2.kind == "CX" and g2.wire == b:
                    wb_kind = "WB3"

            if wb_kind is not None:
                a = g2.other if g2.wire == b else g2.wire
                if a != b:
                    a_idxs = wire_ops[a]
                    pa = pos_in_wire[(g2_idx, a)]
                    tail_a = a_idxs[pa + 1 :]
                    tail_match = (
                        _match_mx_tail(ops, tail_a, pub_bits)
                        if wb_kind in ("WB1", "WB2")
                        else _match_mz_x_tail(ops, tail_a, pub_bits)
                    )
                    if tail_match is not None:
                        alpha_ph, m_bit = tail_match
                        if _bits_defined_before(_phase_used_bits(alpha_ph), bit_def, g2_idx):
                            prefix_idxs = b_idxs[1:k]
                            cone_res = _compute_forward_cone(
                                ops,
                                wire_ops,
                                pos_in_wire,
                                bit_consumers,
                                prefix_idxs,
                                g2_idx,
                                a,
                                set(tail_a),
                            )
                            if cone_res is not None:
                                cone_tuple, cone_wires = cone_res
                                cands.append(
                                    _WBCandidate(
                                        wb_kind=wb_kind,
                                        b=b,
                                        a=a,
                                        prep_idx=b_idxs[0],
                                        g2_idx=g2_idx,
                                        tail_a=tuple(tail_a),
                                        cone=cone_tuple,
                                        cone_wires=cone_wires,
                                        alpha_ph=alpha_ph,
                                        beta=beta,
                                        m_bit=m_bit,
                                    )
                                )
                                break

            # Check whether g2 can remain inside prefix P for a larger k' > k
            if g2.cond is not None:
                break
            if need_z_prefix:
                if not _is_z_diag_on_wire(g2, b):
                    break
            else:
                if not _is_x_diag_on_wire(g2, b):
                    break

    cands.sort(key=lambda c: c.g2_idx)
    return cands


def _select_compatible_wb_batch(
    ops: Sequence[LMOp],
    cands: Sequence[_WBCandidate],
) -> List[_WBCandidate]:
    """Greedily pack a maximal non-conflicting topological wave of WB candidates."""
    batch: List[_WBCandidate] = []
    used_b: Set[str] = set()
    used_a: Set[str] = set()
    used_mbits: Set[str] = set()
    used_del: Set[int] = set()
    used_cone_ops: Set[int] = set()
    used_cone_wires: Set[str] = set()
    used_read_bits: Set[str] = set()
    used_cone_def_bits: Set[str] = set()

    for c in cands:
        if c.b in used_b or c.b in used_a or c.a in used_b or c.a in used_a:
            continue
        if c.m_bit in used_mbits:
            continue
        if c.a in used_cone_wires or c.b in used_cone_wires:
            continue
        if c.cone_wires & used_b or c.cone_wires & used_a or c.cone_wires & used_cone_wires:
            continue
        del_c = {c.prep_idx, c.g2_idx, *c.tail_a}
        if del_c & used_del or del_c & used_cone_ops:
            continue
        cone_set = set(c.cone)
        if cone_set & used_del or cone_set & used_cone_ops:
            continue

        # Prevent cross-candidate classical causality inversion when cones move forward
        # while alpha_ph pulls backward from tail_a to g2_idx.
        c_read_bits: Set[str] = set(c.alpha_ph.bits) | set(c.alpha_ph.sign_bits)
        c_cone_def: Set[str] = set()
        for u in c.cone:
            ou = ops[u]
            if ou.kind in ("MZ", "MX"):
                c_cone_def.add(ou.other)
            if ou.phase.bits:
                c_read_bits.update(ou.phase.bits)
            if ou.phase.sign_bits:
                c_read_bits.update(ou.phase.sign_bits)
            if ou.cond is not None and ou.cond.bits:
                c_read_bits.update(ou.cond.bits)

        if (c_cone_def & used_read_bits) or (c_read_bits & used_cone_def_bits):
            continue

        batch.append(c)
        used_b.add(c.b)
        used_a.add(c.a)
        used_mbits.add(c.m_bit)
        used_del.update(del_c)
        used_cone_ops.update(cone_set)
        used_cone_wires.update(c.cone_wires)
        used_read_bits.update(c_read_bits)
        used_cone_def_bits.update(c_cone_def)

    return batch


def _try_batch_wb_cancel_bitmask(
    ops: Sequence[LMOp],
    outputs: Tuple[str, ...],
    classical_map: Dict[str, AffineBit],
    pub_bits: Set[str],
    batch: Sequence[_WBCandidate],
) -> Tuple[Optional[Tuple[List[LMOp], Tuple[str, ...]]], int]:
    """Execute an entire wave of WB-1/2/3 collapses + private Pauli-bit frame cancellation
    in ONE O(|ops|) pass using O(1) integer bitmasks!

    Returns ``((new_ops, new_outputs), 0)`` on success, or ``(None, failed_mask)`` where
    ``failed_mask`` identifies which candidate bits failed to cancel cleanly.
    """
    # Map every raw measurement bit to a dense integer id
    bit_to_id: Dict[str, int] = {}
    id_to_bit: List[str] = []

    def _bid(name: str) -> int:
        v = bit_to_id.get(name)
        if v is None:
            v = len(id_to_bit)
            bit_to_id[name] = v
            id_to_bit.append(name)
        return v

    def _fset_to_mask(fs: FrozenSet[str]) -> int:
        m = 0
        for b in fs:
            m |= 1 << _bid(b)
        return m

    def _mask_to_fset(m: int) -> FrozenSet[str]:
        if m == 0:
            return frozenset()
        out: List[str] = []
        x = m
        while x:
            lsb = x & -x
            out.append(id_to_bit[lsb.bit_length() - 1])
            x ^= lsb
        return frozenset(out)

    pub_mask = _fset_to_mask(frozenset(pub_bits))
    for ab in classical_map.values():
        pub_mask |= _fset_to_mask(ab.bits)

    target_mask = 0
    cand_bit_mask: Dict[str, int] = {}
    for c in batch:
        bm = 1 << _bid(c.m_bit)
        cand_bit_mask[c.m_bit] = bm
        target_mask |= bm

    if target_mask & pub_mask:
        return None, target_mask & pub_mask

    g2_map: Dict[int, _WBCandidate] = {}
    skip_set: Set[int] = set()
    for c in batch:
        g2_map[c.g2_idx] = c
        skip_set.add(c.prep_idx)
        skip_set.add(c.g2_idx)
        skip_set.update(c.tail_a)
        skip_set.update(c.cone)

    rename_map: Dict[str, str] = {}
    zf: Dict[str, int] = {}
    xf: Dict[str, int] = {}
    bit_subst: List[Tuple[int, int]] = []  # (old_bit_id, xor_target_mask)
    failed_mask = 0

    # Store intermediate ops with integer bitmasks; materialize frozensets only on full success
    # Tuple: (kind, wire, other, offset, pb_mask, sb_mask, cond_const_or_none, cond_mask)
    raw_out: List[Tuple[str, str, str, Fraction, int, int, Optional[int], int]] = []

    def _apply_subst(mask: int) -> int:
        if mask and bit_subst:
            for b_id, xor_m in bit_subst:
                if (mask >> b_id) & 1:
                    mask ^= xor_m
        return mask

    def _process_op(op: LMOp) -> bool:
        nonlocal failed_mask
        k = op.kind
        w = rename_map.get(op.wire, op.wire)
        other = (
            rename_map.get(op.other, op.other)
            if k in ("CX", "CZ", "RESET_Z", "RESET_X")
            else op.other
        )

        pb_m = _apply_subst(_fset_to_mask(op.phase.bits)) if op.phase.bits else 0
        sb_m = _apply_subst(_fset_to_mask(op.phase.sign_bits)) if op.phase.sign_bits else 0
        if op.cond is not None:
            cc: Optional[int] = op.cond.const
            cm = _apply_subst(_fset_to_mask(op.cond.bits)) if op.cond.bits else 0
            if cm & target_mask:
                failed_mask |= cm & target_mask
                return False
        else:
            cc = None
            cm = 0

        if k in ("PZ", "PX"):
            bad = (pb_m | sb_m) & target_mask
            if bad:
                failed_mask |= bad
                return False
            raw_out.append((k, w, other, op.phase.offset, pb_m, sb_m, cc, cm))
            return True

        if k == "DISCARD":
            zf.pop(w, None)
            xf.pop(w, None)
            raw_out.append((k, w, "", op.phase.offset, 0, 0, None, 0))
            return True

        if k in ("POST_Z", "POST_X"):
            bad = zf.get(w, 0) | xf.get(w, 0) | ((pb_m | sb_m) & target_mask)
            if bad:
                failed_mask |= bad
                return False
            raw_out.append((k, w, "", op.phase.offset, pb_m, sb_m, None, 0))
            return True

        if k in ("RESET_Z", "RESET_X"):
            zf.pop(w, None)
            xf.pop(w, None)
            raw_out.append((k, w, other, op.phase.offset, 0, 0, None, 0))
            return True

        if k == "MZ":
            zf.pop(w, None)
            xw = xf.pop(w, 0)
            if xw:
                b2_id = _bid(other)
                if (pub_mask >> b2_id) & 1:
                    failed_mask |= xw
                    return False
                bit_subst.append((b2_id, xw))
            raw_out.append((k, w, other, Fraction(0), 0, 0, None, 0))
            return True

        if k == "MX":
            xf.pop(w, None)
            zw = zf.pop(w, 0)
            if zw:
                b2_id = _bid(other)
                if (pub_mask >> b2_id) & 1:
                    failed_mask |= zw
                    return False
                bit_subst.append((b2_id, zw))
            raw_out.append((k, w, other, Fraction(0), 0, 0, None, 0))
            return True

        if k == "H":
            if cc is not None:
                bad = zf.get(w, 0) | xf.get(w, 0)
                if bad:
                    failed_mask |= bad
                    return False
                raw_out.append((k, w, "", Fraction(0), 0, 0, cc, cm))
                return True
            zw = zf.pop(w, 0)
            xw = xf.pop(w, 0)
            if xw:
                zf[w] = xw
            if zw:
                xf[w] = zw
            raw_out.append((k, w, "", Fraction(0), 0, 0, None, 0))
            return True

        if k == "CX":
            c_w, t_w = w, other
            if cc is not None:
                bad = xf.get(c_w, 0) | zf.get(t_w, 0)
                if bad:
                    failed_mask |= bad
                    return False
                raw_out.append((k, c_w, t_w, Fraction(0), 0, 0, cc, cm))
                return True
            xc = xf.get(c_w, 0)
            if xc:
                nxt_xt = xf.get(t_w, 0) ^ xc
                if nxt_xt:
                    xf[t_w] = nxt_xt
                else:
                    xf.pop(t_w, None)
            zt = zf.get(t_w, 0)
            if zt:
                nxt_zc = zf.get(c_w, 0) ^ zt
                if nxt_zc:
                    zf[c_w] = nxt_zc
                else:
                    zf.pop(c_w, None)
            raw_out.append((k, c_w, t_w, Fraction(0), 0, 0, None, 0))
            return True

        if k == "CZ":
            a_w, b_w = w, other
            if cc is not None:
                bad = xf.get(a_w, 0) | xf.get(b_w, 0)
                if bad:
                    failed_mask |= bad
                    return False
                raw_out.append((k, a_w, b_w, Fraction(0), 0, 0, cc, cm))
                return True
            xa = xf.get(a_w, 0)
            xb = xf.get(b_w, 0)
            if xa:
                nxt_zb = zf.get(b_w, 0) ^ xa
                if nxt_zb:
                    zf[b_w] = nxt_zb
                else:
                    zf.pop(b_w, None)
            if xb:
                nxt_za = zf.get(a_w, 0) ^ xb
                if nxt_za:
                    zf[a_w] = nxt_za
                else:
                    zf.pop(a_w, None)
            raw_out.append((k, a_w, b_w, Fraction(0), 0, 0, None, 0))
            return True

        if k == "Z":
            off = op.phase.offset
            if cc is not None:
                bad = xf.get(w, 0) | ((pb_m | sb_m) & target_mask)
                if bad:
                    failed_mask |= bad
                    return False
                raw_out.append((k, w, "", off, pb_m, sb_m, cc, cm))
                return True
            xw = xf.get(w, 0)
            if xw:
                if off in (0, 1) and sb_m == 0:
                    pass
                elif off in (_HALF, _THREE_HALVES) and sb_m == 0:
                    nxt_zw = zf.get(w, 0) ^ xw
                    if nxt_zw:
                        zf[w] = nxt_zw
                    else:
                        zf.pop(w, None)
                else:
                    sb_m ^= xw
                    if sb_m & target_mask:
                        failed_mask |= sb_m & target_mask
                        return False
            if sb_m & target_mask:
                failed_mask |= sb_m & target_mask
                return False
            zw = zf.get(w, 0)
            if zw:
                shared = zw & pb_m
                if shared:
                    pb_m ^= shared
                    zw ^= shared
                    if zw:
                        zf[w] = zw
                    else:
                        zf.pop(w, None)
            if pb_m & target_mask:
                failed_mask |= pb_m & target_mask
                return False
            if off != 0 or pb_m != 0:
                raw_out.append((k, w, "", off, pb_m, sb_m, None, 0))
            return True

        if k == "X":
            off = op.phase.offset
            if cc is not None:
                bad = zf.get(w, 0) | ((pb_m | sb_m) & target_mask)
                if bad:
                    failed_mask |= bad
                    return False
                raw_out.append((k, w, "", off, pb_m, sb_m, cc, cm))
                return True
            zw = zf.get(w, 0)
            if zw:
                if off in (0, 1) and sb_m == 0:
                    pass
                elif off in (_HALF, _THREE_HALVES) and sb_m == 0:
                    nxt_xw = xf.get(w, 0) ^ zw
                    if nxt_xw:
                        xf[w] = nxt_xw
                    else:
                        xf.pop(w, None)
                else:
                    sb_m ^= zw
                    if sb_m & target_mask:
                        failed_mask |= sb_m & target_mask
                        return False
            if sb_m & target_mask:
                failed_mask |= sb_m & target_mask
                return False
            xw = xf.get(w, 0)
            if xw:
                shared = xw & pb_m
                if shared:
                    pb_m ^= shared
                    xw ^= shared
                    if xw:
                        xf[w] = xw
                    else:
                        xf.pop(w, None)
            if pb_m & target_mask:
                failed_mask |= pb_m & target_mask
                return False
            if off != 0 or pb_m != 0:
                raw_out.append((k, w, "", off, pb_m, sb_m, None, 0))
            return True

        failed_mask |= target_mask
        return False

    for i, op in enumerate(ops):
        c = g2_map.get(i)
        if c is not None:
            a = c.a
            b = c.b
            bm = cand_bit_mask[c.m_bit]

            if c.wb_kind == "WB1":
                if not c.alpha_ph.is_zero():
                    if not _process_op(LMOp("Z", a, "", c.alpha_ph, None)):
                        return None, failed_mask | bm
                if not _process_op(LMOp("H", a)):
                    return None, failed_mask | bm
                nxt_xa = xf.get(a, 0) ^ bm
                if nxt_xa:
                    xf[a] = nxt_xa
                else:
                    xf.pop(a, None)
                if c.beta != 0:
                    if not _process_op(LMOp("Z", a, "", AffinePhase(c.beta), None)):
                        return None, failed_mask | bm
            elif c.wb_kind == "WB2":
                xa_in = xf.get(a, 0)
                if xa_in and not c.alpha_ph.is_pauli_only():
                    return None, xa_in | bm
                if not c.alpha_ph.is_zero():
                    if not _process_op(LMOp("Z", a, "", c.alpha_ph, None)):
                        return None, failed_mask | bm
                nxt_za = zf.get(a, 0) ^ bm
                if nxt_za:
                    zf[a] = nxt_za
                else:
                    zf.pop(a, None)
                if c.beta != 0:
                    if not _process_op(LMOp("X", a, "", AffinePhase(c.beta), None)):
                        return None, failed_mask | bm
            else:  # WB3
                za_in = zf.get(a, 0)
                if za_in and not c.alpha_ph.is_pauli_only():
                    return None, za_in | bm
                if not c.alpha_ph.is_zero():
                    if not _process_op(LMOp("X", a, "", c.alpha_ph, None)):
                        return None, failed_mask | bm
                nxt_xa = xf.get(a, 0) ^ bm
                if nxt_xa:
                    xf[a] = nxt_xa
                else:
                    xf.pop(a, None)
                if c.beta != 0:
                    if not _process_op(LMOp("Z", a, "", AffinePhase(c.beta), None)):
                        return None, failed_mask | bm

            rename_map[b] = a
            for u in c.cone:
                if not _process_op(ops[u]):
                    return None, failed_mask | bm
            continue

        if i in skip_set:
            continue

        if not _process_op(op):
            return None, failed_mask

    # Every pending frame must have completely cancelled!
    if zf or xf:
        rem = 0
        for m in zf.values():
            rem |= m
        for m in xf.values():
            rem |= m
        return None, rem

    # Materialize clean LMOps in O(|ops|) with exact bit-causality verification
    defined_mask = 0
    final_ops: List[LMOp] = []
    for k, w, other, off, pb_m, sb_m, cc, cm in raw_out:
        if (pb_m | sb_m | cm) & ~defined_mask:
            return None, target_mask
        if k in ("MZ", "MX"):
            defined_mask |= 1 << _bid(other)
        ph = (
            _ZERO_PHASE
            if (off == 0 and pb_m == 0 and sb_m == 0)
            else AffinePhase(off, _mask_to_fset(pb_m), _mask_to_fset(sb_m))
        )
        cond = None if cc is None else AffineBit(cc, _mask_to_fset(cm))
        final_ops.append(LMOp(k, w, other, ph, cond))

    new_outputs = tuple(rename_map.get(w, w) for w in outputs)
    return (final_ops, new_outputs), 0


def _rebalance_zero_rooted_cnot_trees(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """O(|ops|) ``|0>``-rooted balanced binary CNOT-tree rebalancing.

    Any maximal uninterrupted tree of unconditional ``CX(u, v)`` gates where every target
    ``v`` is a freshly prepared ``PZ(v, 0)`` produces ``c_0 |0...0> + c_1 |1...1>``
    independently of tree topology, and is rebalanced into a depth-``ceil(log2(k))``
    binomial doubling tree whenever doing so strictly reduces local (and global) ``D2Q``.
    """
    ops = circ.ops
    if len(ops) < 4:
        return circ, False

    fresh_pz0: Dict[str, bool] = {}
    active_tree: Dict[str, int] = {}
    trees: List[Tuple[str, List[str], List[int]]] = []  # (root, members, cx_idxs)

    for i, op in enumerate(ops):
        k = op.kind
        if k == "PZ" and op.cond is None and op.phase.is_zero():
            fresh_pz0[op.wire] = True
            continue
        if (
            k == "CX"
            and op.cond is None
            and op.wire != op.other
            and fresh_pz0.get(op.other, False)
        ):
            u, v = op.wire, op.other
            fresh_pz0[u] = False
            fresh_pz0[v] = False
            tid = active_tree.get(u)
            if tid is None:
                tid = len(trees)
                trees.append((u, [u, v], [i]))
                active_tree[u] = tid
                active_tree[v] = tid
            else:
                _, members, cx_idxs = trees[tid]
                members.append(v)
                cx_idxs.append(i)
                active_tree[v] = tid
            continue

        # Any other op seals any active trees whose wires it touches
        for w in _op_wires(op):
            fresh_pz0[w] = False
            tid = active_tree.get(w)
            if tid is not None:
                _, members, _ = trees[tid]
                for mw in members:
                    active_tree.pop(mw, None)

    # Identify trees where rebalancing strictly improves local 2Q depth
    del_set: Set[int] = set()
    emit_at: Dict[int, List[LMOp]] = {}
    rebal_count = 0

    for root, members, cx_idxs in trees:
        k = len(members)
        if k < 4:
            continue
        # Compute local depth of existing tree (with root at 0)
        sim: Dict[str, int] = {m: 0 for m in members}
        for idx in cx_idxs:
            op = ops[idx]
            d = max(sim[op.wire], sim[op.other]) + 1
            sim[op.wire] = d
            sim[op.other] = d
        old_local_d = max(sim.values())
        new_local_d = (k - 1).bit_length()  # exact ceil(log2(k))
        if new_local_d >= old_local_d:
            continue

        # Build depth-optimal binomial doubling tree in O(k)
        ready: List[str] = [root]
        fresh: List[str] = members[1:]
        f_ptr = 0
        new_cxs: List[LMOp] = []
        while f_ptr < len(fresh):
            n_ready = len(ready)
            layer_added: List[str] = []
            for r_idx in range(n_ready):
                if f_ptr >= len(fresh):
                    break
                tgt = fresh[f_ptr]
                f_ptr += 1
                new_cxs.append(LMOp("CX", ready[r_idx], tgt, _ZERO_PHASE, None))
                layer_added.append(tgt)
            ready.extend(layer_added)

        del_set.update(cx_idxs)
        emit_at[cx_idxs[-1]] = new_cxs
        rebal_count += 1

    if rebal_count == 0:
        return circ, False

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx not in del_set:
            new_ops.append(op)
        if idx in emit_at:
            new_ops.extend(emit_at[idx])

    cand = _rebuild(circ, new_ops)
    if compute_stats(cand)["depth_2q"] < compute_stats(circ)["depth_2q"]:
        _record(trace, "f3_rebalance_zero_rooted_cnot_tree", trees=rebal_count)
        return cand, True
    return circ, False


def pass_generalized_wb_collapse(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Pass 3: Commuting-generalized WB-1 / WB-2 / WB-3 wire-bend collapse (O(|ops|) bitmask
    waves) paired with ``|0>``-rooted balanced binary CNOT-tree rebalancing.

    Strictly guards against inflating ``D2Q`` unless ``two_qubit`` strictly drops.
    """
    orig_stats = compute_stats(circ)
    cur = circ
    any_wb_changed = False

    if any(op.kind in ("RESET_Z", "RESET_X") for op in cur.ops):
        cur = lower_resets(cur)
        _record(trace, "f3_lower_resets")

    if any(op.kind in ("MZ", "MX") for op in cur.ops):
        pub_bits = _public_raw_bits(cur)
        ops = list(cur.ops)
        outputs = cur.outputs

        for _wave in range(32):
            cands = _discover_wb_candidates(cur, ops, pub_bits)
            if not cands:
                break

            batch = _select_compatible_wb_batch(ops, cands)
            if not batch:
                break

            # Try full compatible wave first (handles all 255 bridges of GHZ-1024 in 1 O(|ops|) sweep!)
            res, failed_mask = _try_batch_wb_cancel_bitmask(
                ops, outputs, cur.classical_map, pub_bits, batch
            )
            applied_batch: Optional[List[_WBCandidate]] = None

            if res is not None:
                ops, outputs = res
                applied_batch = batch
            elif len(batch) > 1:
                # Filter out failing candidates and retry remaining subset once
                bit_id_map: Dict[str, int] = {}
                for idx_c, c in enumerate(batch):
                    bit_id_map[c.m_bit] = idx_c
                # Fallback: try dropping failed candidates or trying individual candidates (capped)
                # Re-run individually to pick up any valid collapses cleanly
                max_single_tries = min(len(batch), 32)
                for c in batch[:max_single_tries]:
                    r1, _ = _try_batch_wb_cancel_bitmask(
                        ops, outputs, cur.classical_map, pub_bits, [c]
                    )
                    if r1 is not None:
                        ops, outputs = r1
                        applied_batch = [c]
                        break

            if not applied_batch:
                # If the packed batch failed, check any non-batched candidates (up to 16)
                batched_g2 = {c.g2_idx for c in batch}
                extra_found = False
                tried = 0
                for c in cands:
                    if c.g2_idx in batched_g2:
                        continue
                    tried += 1
                    if tried > 16:
                        break
                    r1, _ = _try_batch_wb_cancel_bitmask(
                        ops, outputs, cur.classical_map, pub_bits, [c]
                    )
                    if r1 is not None:
                        ops, outputs = r1
                        applied_batch = [c]
                        extra_found = True
                        break
                if not extra_found:
                    break

            for c in applied_batch:
                _record(
                    trace,
                    f"f3_gen_wb_collapse_{c.wb_kind.lower()}",
                    from_wire=c.a,
                    to_wire=c.b,
                    bit=c.m_bit,
                    cone_size=len(c.cone),
                )
            any_wb_changed = True
            cur = _rebuild(cur, ops, outputs=outputs)

    if any_wb_changed:
        cur, _ = pass_seed_norm(cur, trace)

    # Pair with |0>-rooted balanced binary CNOT-tree rebalancing
    cur_rebal, ch_rebal = _rebalance_zero_rooted_cnot_trees(cur, trace)
    if ch_rebal:
        cur = cur_rebal

    if not any_wb_changed and not ch_rebal:
        return circ, False

    try:
        validate_linear_map_circuit(cur)
    except Exception:
        return circ, False

    new_stats = compute_stats(cur)
    old_2q = int(orig_stats["two_qubit"])
    new_2q = int(new_stats["two_qubit"])
    old_d2q = int(orig_stats["depth_2q"])
    new_d2q = int(new_stats["depth_2q"])

    # Strict guard: NEVER inflate D2Q unless two_qubit strictly drops!
    if new_2q < old_2q:
        return cur, True
    if new_2q == old_2q and new_d2q < old_d2q:
        return cur, True
    if new_2q == old_2q and new_d2q == old_d2q:
        old_t = (
            int(orig_stats["total_quantum_gates"]),
            int(orig_stats["meas_count"]),
            int(orig_stats["feedforward_ops"]),
        )
        new_t = (
            int(new_stats["total_quantum_gates"]),
            int(new_stats["meas_count"]),
            int(new_stats["feedforward_ops"]),
        )
        if new_t < old_t:
            return cur, True

    return circ, False
