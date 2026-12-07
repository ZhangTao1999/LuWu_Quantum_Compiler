"""Scalable 2,048-Qubit C++11 Unitary-Island Bridge & Commuting-2Q Rescheduler (LuWu G5 v2).

Provides:
  - ``coalesce_unitary_epochs(circ)``:
      Peak-preserving O(|ops|) epoch-local preparation hoisting and closing / dead-tail
      sinking. Partitions the circuit into epochs whenever a ``PZ``/``PX`` appears after a
      closing op (and isolates ``RESET_Z``/``RESET_X`` barriers), hoists preps whose
      classical dependencies are already defined before epoch start, and sinks closing /
      trailing non-unitary ops backward without crossing epoch boundaries. Preserves
      ``peak_qubits_sequential``, ``peak_qubits``, ``reset_equiv_count``, ``depth_2q``,
      and exact operational semantics.
  - ``pass_commuting_2q_reschedule(circ, trace=None)``:
      Exact atomic ``RZZ`` / ``RXX`` grouping, intra-run ``Z``/``X`` (and same-pair
      ``CZ``/``CX``/``RZZ``/``RXX``) fusion, virtual-sync O(|ops|) commutation DAG, and
      an exact O(K log K) earliest-2Q-start / max-``tail_2q`` list scheduler guarded by
      strict non-regression on ``(two_qubit, t_count, depth_2q, total_quantum_gates,
      peak_qubits_sequential, peak_qubits)``.
  - ``pass_unitary_island_v2(circ, trace=None, ...)``:
      Scalable up to 2,048-qubit native C++11 G33 unitary-island co-optimization using
      zero-overhead ``compile_unitary_fast``, epoch coalescing (committed only when at
      least one island improves), 3-candidate competition (``cand_g33``,
      ``cand_g33_sched``, ``cand_direct_sched`` plus optional ``pre_island_hook`` /
      ``post_island_hook``), strict non-regression guards on ``(two_qubit, t_count,
      depth_2q)``, exact ``k <= 5`` global-phase alignment, ``k <= 8`` high-denominator
      precision verification guard, and cross-round ``tried_island_hashes`` skipping.
"""

from __future__ import annotations

from collections import deque
from fractions import Fraction
import heapq
import math
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import pyzx as zx

from .linear_map_ir import (
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    from_pyzx_circuit,
    snap_angle_to_fraction,
    to_pyzx_circuit,
)
from .linear_map_oracle import verify_linear_map_exact

try:
    from .unitary import HAS_NATIVE_BACKEND, compile_unitary_fast
except Exception:
    HAS_NATIVE_BACKEND = False
    compile_unitary_fast = None  # type: ignore[assignment]


__all__ = [
    "coalesce_unitary_epochs",
    "pass_commuting_2q_reschedule",
    "pass_unitary_island_v2",
]


# ---------------------------------------------------------------------------
# Constants & Lightweight Helpers
# ---------------------------------------------------------------------------

_UNITARY_1Q_KINDS: FrozenSet[str] = frozenset({"Z", "X", "H"})
_UNITARY_2Q_KINDS: FrozenSet[str] = frozenset({"CX", "CZ"})
_UNITARY_KINDS: FrozenSet[str] = _UNITARY_1Q_KINDS | _UNITARY_2Q_KINDS
_PREP_KINDS: FrozenSet[str] = frozenset({"PZ", "PX"})
_CLOSE_KINDS: FrozenSet[str] = frozenset({"MZ", "MX", "POST_Z", "POST_X", "DISCARD"})
_RESET_KINDS: FrozenSet[str] = frozenset({"RESET_Z", "RESET_X"})

_ONE: Fraction = Fraction(1, 1)
_ZERO: Fraction = Fraction(0, 1)
_HIGH_DENOM_THRESHOLD: int = 1 << 28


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


def _is_pure_unitary_op(op: LMOp) -> bool:
    return (
        op.kind in _UNITARY_KINDS
        and op.cond is None
        and op.phase.is_const()
    )


def _op_read_bits(op: LMOp) -> Set[str]:
    bits: Set[str] = set()
    if op.phase.bits:
        bits.update(op.phase.bits)
    if op.phase.sign_bits:
        bits.update(op.phase.sign_bits)
    if op.cond is not None and op.cond.bits:
        bits.update(op.cond.bits)
    return bits


def _rebuild_circuit(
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


def _fold_unitary_local(ops_in: Sequence[LMOp]) -> List[LMOp]:
    """O(|ops|) exact global-phase-preserving pure-unitary local 1Q/2Q fusion & H-conjugation.

    Performs:
      - Zero-phase Z/X deletion
      - Adjacent Z(a); Z(b) -> Z(a+b), X(a); X(b) -> X(a+b)
      - H; H -> I, H; Z(p); H -> X(p), H; X(p); H -> Z(p) (re-fusing into preceding Z/X)
      - Adjacent CX(c, t); CX(c, t) -> I, CZ(a, b); CZ(a, b) -> I
    Every rewrite preserves exact global phase = 1.
    """
    out: List[Optional[LMOp]] = []
    wire_stack: Dict[str, List[int]] = {}

    def _top(w: str) -> Optional[Tuple[int, LMOp]]:
        st = wire_stack.get(w)
        while st:
            pos = st[-1]
            o = out[pos]
            if o is None:
                st.pop()
                continue
            return pos, o
        return None

    def _delete(pos: int) -> None:
        o = out[pos]
        if o is None:
            return
        out[pos] = None
        w0 = o.wire
        st0 = wire_stack.get(w0)
        if st0 and st0[-1] == pos:
            st0.pop()
        if o.kind in _UNITARY_2Q_KINDS:
            w1 = o.other
            st1 = wire_stack.get(w1)
            if st1 and st1[-1] == pos:
                st1.pop()

    def _push_1q_or_fuse(kind: str, w: str, ph: AffinePhase) -> None:
        if kind in ("Z", "X") and ph.offset == 0:
            return
        prev = _top(w)
        if prev is not None:
            p_pos, p_op = prev
            if p_op.kind == kind:
                if kind == "H":
                    _delete(p_pos)
                    return
                merged = (p_op.phase.offset + ph.offset) % 2
                if merged == 0:
                    _delete(p_pos)
                else:
                    out[p_pos] = LMOp(kind, w, "", AffinePhase(merged), None)
                return
            if kind == "H" and p_op.kind in ("Z", "X"):
                st = wire_stack[w]
                prev2_pos = -1
                for j in range(len(st) - 2, -1, -1):
                    if out[st[j]] is not None:
                        prev2_pos = st[j]
                        break
                if prev2_pos >= 0:
                    p2 = out[prev2_pos]
                    if p2 is not None and p2.kind == "H":
                        new_k = "X" if p_op.kind == "Z" else "Z"
                        saved_ph = p_op.phase
                        _delete(p_pos)
                        _delete(prev2_pos)
                        _push_1q_or_fuse(new_k, w, saved_ph)
                        return
        pos = len(out)
        out.append(LMOp(kind, w, "", ph, None))
        wire_stack.setdefault(w, []).append(pos)

    for op in ops_in:
        k = op.kind
        if k in _UNITARY_1Q_KINDS:
            _push_1q_or_fuse(k, op.wire, op.phase)
        elif k == "CX":
            c, t = op.wire, op.other
            pc = _top(c)
            pt = _top(t)
            if pc is not None and pt is not None and pc[0] == pt[0]:
                if pc[1].kind == "CX" and pc[1].wire == c and pc[1].other == t:
                    _delete(pc[0])
                    continue
            pos = len(out)
            out.append(op)
            wire_stack.setdefault(c, []).append(pos)
            wire_stack.setdefault(t, []).append(pos)
        elif k == "CZ":
            a, b = op.wire, op.other
            pa = _top(a)
            pb = _top(b)
            if pa is not None and pb is not None and pa[0] == pb[0]:
                if pa[1].kind == "CZ":
                    _delete(pa[0])
                    continue
            pos = len(out)
            out.append(op)
            wire_stack.setdefault(a, []).append(pos)
            wire_stack.setdefault(b, []).append(pos)
        else:
            pos = len(out)
            out.append(op)
            wire_stack.setdefault(op.wire, []).append(pos)

    return [o for o in out if o is not None]


# ---------------------------------------------------------------------------
# 1. Peak-Preserving O(|ops|) Epoch Coalescing
# ---------------------------------------------------------------------------

def coalesce_unitary_epochs(circ: LinearMapCircuit) -> LinearMapCircuit:
    """Peak-preserving O(|ops|) epoch-local prep hoisting and closing/dead-tail sinking.

    Partitions ``circ.ops`` into epochs whenever a ``PZ``/``PX`` appears after any
    closing op (``MZ``, ``MX``, ``POST_Z``, ``POST_X``, ``DISCARD``), isolating
    ``RESET_Z``/``RESET_X`` as singleton barriers. Within each epoch:
      1. Hoists every ``PZ``/``PX`` whose classical bits are defined before epoch start
         to the front of the epoch.
      2. Moves every pure unitary op that is causally independent of in-epoch
         non-unitary / feedforward ops into a contiguous middle block.
      3. Sinks closing ops whose defined bit (if any) has no consumer in the same epoch
         to the very end of the epoch.

    Guarantees identical ``peak_qubits_sequential``, ``peak_qubits``,
    ``reset_equiv_count``, ``depth_2q``, and exact operational semantics.
    """
    ops = circ.ops
    if len(ops) < 2:
        return circ

    # Step 1: Partition into epochs
    epochs: List[Tuple[bool, List[LMOp]]] = []
    cur: List[LMOp] = []
    seen_close = False

    for op in ops:
        k = op.kind
        if k in _RESET_KINDS:
            if cur:
                epochs.append((False, cur))
                cur = []
            epochs.append((True, [op]))
            seen_close = False
        elif k in _PREP_KINDS:
            if seen_close:
                if cur:
                    epochs.append((False, cur))
                cur = [op]
                seen_close = False
            else:
                cur.append(op)
        else:
            cur.append(op)
            if k in _CLOSE_KINDS:
                seen_close = True

    if cur:
        epochs.append((False, cur))

    # Step 2: Reorder inside each epoch in O(|ep|)
    defined_bits_before: Set[str] = set()
    out_ops: List[LMOp] = []
    changed = False

    for is_reset, ep in epochs:
        if is_reset or len(ep) < 2:
            out_ops.extend(ep)
            for op in ep:
                if op.kind in ("MZ", "MX"):
                    defined_bits_before.add(op.other)
            continue

        # Precompute classical bits read anywhere inside this epoch
        bits_read_in_ep: Set[str] = set()
        for op in ep:
            if op.phase.bits:
                bits_read_in_ep.update(op.phase.bits)
            if op.phase.sign_bits:
                bits_read_in_ep.update(op.phase.sign_bits)
            if op.cond is not None and op.cond.bits:
                bits_read_in_ep.update(op.cond.bits)

        head_preps: List[LMOp] = []
        mid_unitary: List[LMOp] = []
        tail_body: List[LMOp] = []
        tail_wires: Set[str] = set()
        epoch_closings: List[LMOp] = []

        for op in ep:
            k = op.kind
            if k in _PREP_KINDS:
                rb = _op_read_bits(op)
                if not rb or rb.issubset(defined_bits_before):
                    head_preps.append(op)
                else:
                    tail_body.append(op)
                    tail_wires.add(op.wire)
            elif k in _CLOSE_KINDS:
                if k in ("MZ", "MX") and op.other in bits_read_in_ep:
                    tail_body.append(op)
                    tail_wires.add(op.wire)
                else:
                    epoch_closings.append(op)
            elif _is_pure_unitary_op(op):
                w0 = op.wire
                w1 = op.other if k in _UNITARY_2Q_KINDS else ""
                if w0 not in tail_wires and (not w1 or w1 not in tail_wires):
                    mid_unitary.append(op)
                else:
                    tail_body.append(op)
                    tail_wires.add(w0)
                    if w1:
                        tail_wires.add(w1)
            else:
                tail_body.append(op)
                tail_wires.add(op.wire)
                if k in _UNITARY_2Q_KINDS:
                    tail_wires.add(op.other)

        ep_new = head_preps + mid_unitary + tail_body + epoch_closings
        if ep_new != ep:
            changed = True
        out_ops.extend(ep_new)

        for op in ep:
            if op.kind in ("MZ", "MX"):
                defined_bits_before.add(op.other)

    if not changed:
        return circ
    return _rebuild_circuit(circ, out_ops)


# ---------------------------------------------------------------------------
# 2. Exact Atomic RZZ/RXX + Virtual-Sync DAG + O(K log K) List Rescheduler
# ---------------------------------------------------------------------------

def _reschedule_unitary_run(
    run_ops: Sequence[LMOp],
    init_w2q: Optional[Dict[str, int]] = None,
) -> List[LMOp]:
    """Reschedule a single contiguous pure-unitary run via atomic RZZ/RXX + virtual-sync DAG."""
    if len(run_ops) < 2:
        return list(run_ops)

    # Local 1Q/2Q cleanup first (exact global phase = 1)
    ops = _fold_unitary_local(run_ops)
    m = len(ops)
    if m < 2:
        return ops

    twoq_cnt = sum(1 for o in ops if o.kind in _UNITARY_2Q_KINDS)
    if twoq_cnt < 2:
        return ops

    # Build per-wire op lists for O(1)-amortized atomic RZZ / RXX matching
    wire_ops: Dict[str, List[int]] = {}
    pos_in_wire: Dict[Tuple[int, str], int] = {}
    for idx, op in enumerate(ops):
        w0 = op.wire
        l0 = wire_ops.get(w0)
        if l0 is None:
            l0 = []
            wire_ops[w0] = l0
        pos_in_wire[(idx, w0)] = len(l0)
        l0.append(idx)
        if op.kind in _UNITARY_2Q_KINDS:
            w1 = op.other
            l1 = wire_ops.get(w1)
            if l1 is None:
                l1 = []
                wire_ops[w1] = l1
            pos_in_wire[(idx, w1)] = len(l1)
            l1.append(idx)

    # Step A: Exact atomic RZZ(a, b, alpha) and RXX(a, b, alpha) grouping
    #   RZZ(a, b, alpha) = CX(a, b); Z(b, alpha); CX(a, b)  [Z-diagonal on both a, b]
    #   RXX(a, b, alpha) = CX(a, b); X(a, alpha); CX(a, b)  [X-diagonal on both a, b]
    group_role: List[Optional[str]] = [None] * m
    # Each macro: [kind, w0, w1, phase_frac]
    macros: List[List[Any]] = []
    _MAX_GAP = 64

    for i1 in range(m):
        if group_role[i1] is not None:
            continue
        op = ops[i1]
        k = op.kind

        if k == "CX":
            c, t = op.wire, op.other
            matched = False

            # Try atomic RZZ: CX(c, t); Z(t, +); CX(c, t)
            lt = wire_ops[t]
            pt = pos_in_wire[(i1, t)] + 1
            z_idxs: List[int] = []
            z_sum = _ZERO
            while pt < len(lt):
                idx_z = lt[pt]
                if group_role[idx_z] is not None:
                    break
                oz = ops[idx_z]
                if oz.kind == "Z":
                    z_idxs.append(idx_z)
                    z_sum = (z_sum + oz.phase.offset) % 2
                    pt += 1
                else:
                    break
            if z_idxs and pt < len(lt):
                i2 = lt[pt]
                if group_role[i2] is None:
                    o2 = ops[i2]
                    if o2.kind == "CX" and o2.wire == c and o2.other == t:
                        # Check every op on wire c between i1 and i2 commutes with CX(c, t)
                        lc = wire_ops[c]
                        pc1 = pos_in_wire[(i1, c)]
                        pc2 = pos_in_wire[(i2, c)]
                        if pc2 - pc1 - 1 <= _MAX_GAP:
                            ok_c = True
                            for pc in range(pc1 + 1, pc2):
                                mid_idx = lc[pc]
                                r_mid = group_role[mid_idx]
                                if r_mid == "RZZ":
                                    continue
                                if r_mid is not None:
                                    ok_c = False
                                    break
                                om = ops[mid_idx]
                                if om.kind == "Z":
                                    continue
                                if om.kind == "CZ" and om.wire != t and om.other != t:
                                    continue
                                if om.kind == "CX" and om.wire == c and om.other != t:
                                    continue
                                ok_c = False
                                break
                            if ok_c:
                                group_role[i1] = "RZZ"
                                group_role[i2] = "RZZ"
                                for iz in z_idxs:
                                    group_role[iz] = "RZZ"
                                if z_sum == _ZERO:
                                    pass  # exact identity!
                                elif z_sum == _ONE:
                                    macros.append(["Z", c, "", _ONE])
                                    macros.append(["Z", t, "", _ONE])
                                else:
                                    macros.append(["RZZ", c, t, z_sum])
                                matched = True

            if matched:
                continue

            # Try atomic RXX: CX(c, t); X(c, +); CX(c, t)
            lc = wire_ops[c]
            pc = pos_in_wire[(i1, c)] + 1
            x_idxs: List[int] = []
            x_sum = _ZERO
            while pc < len(lc):
                idx_x = lc[pc]
                if group_role[idx_x] is not None:
                    break
                ox = ops[idx_x]
                if ox.kind == "X":
                    x_idxs.append(idx_x)
                    x_sum = (x_sum + ox.phase.offset) % 2
                    pc += 1
                else:
                    break
            if x_idxs and pc < len(lc):
                i2 = lc[pc]
                if group_role[i2] is None:
                    o2 = ops[i2]
                    if o2.kind == "CX" and o2.wire == c and o2.other == t:
                        # Check every op on wire t between i1 and i2 commutes with CX(c, t)
                        pt1 = pos_in_wire[(i1, t)]
                        pt2 = pos_in_wire[(i2, t)]
                        if pt2 - pt1 - 1 <= _MAX_GAP:
                            ok_t = True
                            for pti in range(pt1 + 1, pt2):
                                mid_idx = lt[pti]
                                r_mid = group_role[mid_idx]
                                if r_mid == "RXX":
                                    continue
                                if r_mid is not None:
                                    ok_t = False
                                    break
                                om = ops[mid_idx]
                                if om.kind == "X":
                                    continue
                                if om.kind == "CX" and om.other == t and om.wire != c:
                                    continue
                                ok_t = False
                                break
                            if ok_t:
                                group_role[i1] = "RXX"
                                group_role[i2] = "RXX"
                                for ix in x_idxs:
                                    group_role[ix] = "RXX"
                                if x_sum == _ZERO:
                                    pass  # exact identity!
                                elif x_sum == _ONE:
                                    macros.append(["X", c, "", _ONE])
                                    macros.append(["X", t, "", _ONE])
                                else:
                                    macros.append(["RXX", c, t, x_sum])
                                matched = True

            if matched:
                continue

            macros.append(["CX", c, t, _ZERO])
        elif k == "CZ":
            macros.append(["CZ", op.wire, op.other, _ZERO])
        elif k == "Z":
            if op.phase.offset != 0:
                macros.append(["Z", op.wire, "", op.phase.offset])
        elif k == "X":
            if op.phase.offset != 0:
                macros.append(["X", op.wire, "", op.phase.offset])
        elif k == "H":
            macros.append(["H", op.wire, "", _ZERO])

    if not macros:
        return []

    # Step B: Assign per-wire commuting basis runs ("Z", "X", "G") & perform O(|macros|)
    #         intra-run fusion (Z/X 1Q fusion + same-pair CZ/CX/RZZ/RXX cancellation/fusion)
    num_m = len(macros)
    cur_run: Dict[str, int] = {}
    cur_basis: Dict[str, str] = {}
    macro_wire_runs: List[Tuple[Tuple[str, int], ...]] = []

    def _assign_run(w: str, basis: str) -> int:
        prev_b = cur_basis.get(w)
        if basis == "G" or prev_b != basis:
            rid = cur_run.get(w, -1) + 1
            cur_run[w] = rid
            cur_basis[w] = basis
            return rid
        return cur_run[w]

    for mac in macros:
        mk = mac[0]
        if mk == "Z":
            r0 = _assign_run(mac[1], "Z")
            macro_wire_runs.append(((mac[1], r0),))
        elif mk == "X":
            r0 = _assign_run(mac[1], "X")
            macro_wire_runs.append(((mac[1], r0),))
        elif mk == "H":
            r0 = _assign_run(mac[1], "G")
            macro_wire_runs.append(((mac[1], r0),))
        elif mk == "CX":
            r0 = _assign_run(mac[1], "Z")
            r1 = _assign_run(mac[2], "X")
            macro_wire_runs.append(((mac[1], r0), (mac[2], r1)))
        elif mk in ("CZ", "RZZ"):
            r0 = _assign_run(mac[1], "Z")
            r1 = _assign_run(mac[2], "Z")
            macro_wire_runs.append(((mac[1], r0), (mac[2], r1)))
        else:  # RXX
            r0 = _assign_run(mac[1], "X")
            r1 = _assign_run(mac[2], "X")
            macro_wire_runs.append(((mac[1], r0), (mac[2], r1)))

    alive: List[bool] = [True] * num_m
    z_run_owner: Dict[Tuple[str, int], int] = {}
    x_run_owner: Dict[Tuple[str, int], int] = {}
    cz_pair_owner: Dict[Tuple[str, str, int, int], int] = {}
    cx_pair_owner: Dict[Tuple[str, str, int, int], int] = {}
    rzz_pair_owner: Dict[Tuple[str, str, int, int], int] = {}
    rxx_pair_owner: Dict[Tuple[str, str, int, int], int] = {}

    def _add_1q_in_run(axis: str, w: str, rid: int, ang: Fraction) -> None:
        ang = ang % 2
        if ang == 0:
            return
        owner_map = z_run_owner if axis == "Z" else x_run_owner
        key = (w, rid)
        prev_u = owner_map.get(key)
        if prev_u is not None and alive[prev_u]:
            new_ang = (macros[prev_u][3] + ang) % 2
            if new_ang == 0:
                alive[prev_u] = False
                del owner_map[key]
            else:
                macros[prev_u][3] = new_ang
        else:
            new_idx = len(macros)
            macros.append([axis, w, "", ang])
            macro_wire_runs.append(((w, rid),))
            alive.append(True)
            owner_map[key] = new_idx

    for u in range(num_m):
        mac = macros[u]
        mk = mac[0]
        wrs = macro_wire_runs[u]
        if mk == "Z":
            key = wrs[0]
            prev_u = z_run_owner.get(key)
            if prev_u is not None and alive[prev_u]:
                new_ang = (macros[prev_u][3] + mac[3]) % 2
                alive[u] = False
                if new_ang == 0:
                    alive[prev_u] = False
                    del z_run_owner[key]
                else:
                    macros[prev_u][3] = new_ang
            else:
                z_run_owner[key] = u
        elif mk == "X":
            key = wrs[0]
            prev_u = x_run_owner.get(key)
            if prev_u is not None and alive[prev_u]:
                new_ang = (macros[prev_u][3] + mac[3]) % 2
                alive[u] = False
                if new_ang == 0:
                    alive[prev_u] = False
                    del x_run_owner[key]
                else:
                    macros[prev_u][3] = new_ang
            else:
                x_run_owner[key] = u
        elif mk == "CZ":
            (wa, ra), (wb, rb) = wrs
            pkey = (wa, wb, ra, rb) if wa < wb else (wb, wa, rb, ra)
            prev_u = cz_pair_owner.get(pkey)
            if prev_u is not None and alive[prev_u]:
                alive[prev_u] = False
                alive[u] = False
                del cz_pair_owner[pkey]
            else:
                cz_pair_owner[pkey] = u
        elif mk == "CX":
            (wc, rc), (wt, rt) = wrs
            pkey = (wc, wt, rc, rt)
            prev_u = cx_pair_owner.get(pkey)
            if prev_u is not None and alive[prev_u]:
                alive[prev_u] = False
                alive[u] = False
                del cx_pair_owner[pkey]
            else:
                cx_pair_owner[pkey] = u
        elif mk == "RZZ":
            (wa, ra), (wb, rb) = wrs
            pkey = (wa, wb, ra, rb) if wa < wb else (wb, wa, rb, ra)
            prev_u = rzz_pair_owner.get(pkey)
            if prev_u is not None and alive[prev_u]:
                new_ang = (macros[prev_u][3] + mac[3]) % 2
                alive[u] = False
                if new_ang == _ZERO:
                    alive[prev_u] = False
                    del rzz_pair_owner[pkey]
                elif new_ang == _ONE:
                    alive[prev_u] = False
                    del rzz_pair_owner[pkey]
                    _add_1q_in_run("Z", wa, ra, _ONE)
                    _add_1q_in_run("Z", wb, rb, _ONE)
                else:
                    macros[prev_u][3] = new_ang
            else:
                rzz_pair_owner[pkey] = u
        elif mk == "RXX":
            (wa, ra), (wb, rb) = wrs
            pkey = (wa, wb, ra, rb) if wa < wb else (wb, wa, rb, ra)
            prev_u = rxx_pair_owner.get(pkey)
            if prev_u is not None and alive[prev_u]:
                new_ang = (macros[prev_u][3] + mac[3]) % 2
                alive[u] = False
                if new_ang == _ZERO:
                    alive[prev_u] = False
                    del rxx_pair_owner[pkey]
                elif new_ang == _ONE:
                    alive[prev_u] = False
                    del rxx_pair_owner[pkey]
                    _add_1q_in_run("X", wa, ra, _ONE)
                    _add_1q_in_run("X", wb, rb, _ONE)
                else:
                    macros[prev_u][3] = new_ang
            else:
                rxx_pair_owner[pkey] = u

    # Compact live real macro nodes
    real_nodes: List[int] = [u for u in range(len(macros)) if alive[u]]
    n_real = len(real_nodes)
    if n_real == 0:
        return []

    # Map old macro idx -> compact node id 0..n_real-1
    wire_run_members: Dict[str, Dict[int, List[int]]] = {}
    node_kind: List[str] = []
    node_w0: List[str] = []
    node_w1: List[str] = []
    node_phase: List[Fraction] = []
    node_dur: List[int] = []

    for nid, u in enumerate(real_nodes):
        mac = macros[u]
        mk = mac[0]
        node_kind.append(mk)
        node_w0.append(mac[1])
        node_w1.append(mac[2])
        node_phase.append(mac[3])
        if mk in ("CX", "CZ"):
            node_dur.append(1)
        elif mk in ("RZZ", "RXX"):
            node_dur.append(2)
        else:
            node_dur.append(0)
        for w, rid in macro_wire_runs[u]:
            rmap = wire_run_members.get(w)
            if rmap is None:
                rmap = {}
                wire_run_members[w] = rmap
            lst = rmap.get(rid)
            if lst is None:
                lst = []
                rmap[rid] = lst
            lst.append(nid)

    # Step C: Build Virtual-Sync O(|ops|) Commutation DAG
    succ: List[List[int]] = [[] for _ in range(n_real)]
    indeg: List[int] = [0] * n_real
    dur_all: List[int] = list(node_dur)

    for w, rmap in wire_run_members.items():
        if len(rmap) < 2:
            continue
        ordered_rids = sorted(rmap.keys())
        for k_idx in range(len(ordered_rids) - 1):
            prev_members = rmap[ordered_rids[k_idx]]
            next_members = rmap[ordered_rids[k_idx + 1]]
            sync_id = len(succ)
            succ.append([])
            indeg.append(len(prev_members))
            dur_all.append(0)
            for u in prev_members:
                succ[u].append(sync_id)
            succ[sync_id] = list(next_members)
            for v in next_members:
                indeg[v] += 1

    n_total = len(succ)

    # Step D: Reverse topological tail_2q computation in O(|V| + |E|)
    indeg_tmp = list(indeg)
    q_topo: deque[int] = deque(u for u in range(n_total) if indeg_tmp[u] == 0)
    topo: List[int] = []
    while q_topo:
        u = q_topo.popleft()
        topo.append(u)
        for v in succ[u]:
            indeg_tmp[v] -= 1
            if indeg_tmp[v] == 0:
                q_topo.append(v)

    if len(topo) != n_total:
        # Defensive fallback (DAG is mathematically acyclic)
        return list(run_ops)

    tail_2q: List[int] = [0] * n_total
    for u in reversed(topo):
        best_child = 0
        for v in succ[u]:
            tv = tail_2q[v]
            if tv > best_child:
                best_child = tv
        tail_2q[u] = dur_all[u] + best_child

    # Step E: Exact O(K log K) Earliest-2Q-Start / Max-tail_2q List Scheduler
    w_2q: Dict[str, int] = {
        w: (init_w2q.get(w, 0) if init_w2q is not None else 0)
        for w in wire_run_members
    }
    wait_on: Dict[str, List[Tuple[int, int, int, int]]] = {w: [] for w in wire_run_members}
    owner: List[str] = [""] * n_real
    pushed_est: List[int] = [-1] * n_real
    ver: List[int] = [0] * n_real
    scheduled: List[bool] = [False] * n_real

    # global_heap entries: (est, -tail_2q, -dur_2q, orig_nid, nid, ver)
    global_heap: List[Tuple[int, int, int, int, int, int]] = []
    scheduled_order: List[int] = []
    zero_dur_queue: deque[int] = deque()

    def _promote_wires(seed_wires: Sequence[str]) -> None:
        stack = list(seed_wires)
        while stack:
            cw = stack.pop()
            wq = wait_on[cw]
            while wq:
                neg_t, neg_d, oidx, u = wq[0]
                if scheduled[u] or owner[u] != cw:
                    heapq.heappop(wq)
                    continue
                wa = node_w0[u]
                wb = node_w1[u]
                other = wb if cw == wa else wa
                if w_2q[other] > w_2q[cw]:
                    heapq.heappop(wq)
                    owner[u] = other
                    heapq.heappush(wait_on[other], (neg_t, neg_d, oidx, u))
                    stack.append(other)
                    continue
                est = w_2q[cw]
                if pushed_est[u] != est:
                    ver[u] += 1
                    pushed_est[u] = est
                    heapq.heappush(global_heap, (est, neg_t, neg_d, oidx, u, ver[u]))
                break

    def _activate_node(u: int) -> None:
        if u >= n_real or node_dur[u] == 0:
            zero_dur_queue.append(u)
            return
        wa = node_w0[u]
        wb = node_w1[u]
        bw = wa if w_2q[wa] >= w_2q[wb] else wb
        owner[u] = bw
        heapq.heappush(wait_on[bw], (-tail_2q[u], -node_dur[u], u, u))
        _promote_wires((bw,))

    def _drain_zero_dur() -> None:
        while zero_dur_queue:
            u = zero_dur_queue.popleft()
            if u < n_real:
                scheduled[u] = True
                scheduled_order.append(u)
            for v in succ[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    _activate_node(v)

    for u in range(n_total):
        if indeg[u] == 0:
            _activate_node(u)
    _drain_zero_dur()

    while global_heap:
        est, neg_t, neg_d, oidx, u, v_tok = heapq.heappop(global_heap)
        if scheduled[u] or v_tok != ver[u]:
            continue
        wa = node_w0[u]
        wb = node_w1[u]
        real_est = w_2q[wa] if w_2q[wa] >= w_2q[wb] else w_2q[wb]
        if real_est > est:
            old_w = owner[u]
            new_w = wa if w_2q[wa] >= w_2q[wb] else wb
            if new_w != old_w:
                owner[u] = new_w
                heapq.heappush(wait_on[new_w], (neg_t, neg_d, oidx, u))
                _promote_wires((old_w, new_w))
            else:
                _promote_wires((old_w,))
            continue

        # Schedule 2Q macro u!
        scheduled[u] = True
        scheduled_order.append(u)
        new_t = real_est + node_dur[u]
        w_2q[wa] = new_t
        w_2q[wb] = new_t

        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                _activate_node(v)
        _drain_zero_dur()
        _promote_wires((wa, wb))

    if len(scheduled_order) != n_real:
        return list(run_ops)

    # Step F: Expand scheduled macros back to LMOp sequence & final local fold
    expanded: List[LMOp] = []
    for u in scheduled_order:
        mk = node_kind[u]
        wa = node_w0[u]
        wb = node_w1[u]
        ph = node_phase[u]
        if mk == "Z":
            if ph != 0:
                expanded.append(LMOp("Z", wa, "", AffinePhase(ph), None))
        elif mk == "X":
            if ph != 0:
                expanded.append(LMOp("X", wa, "", AffinePhase(ph), None))
        elif mk == "H":
            expanded.append(LMOp("H", wa))
        elif mk == "CX":
            expanded.append(LMOp("CX", wa, wb))
        elif mk == "CZ":
            expanded.append(LMOp("CZ", wa, wb))
        elif mk == "RZZ":
            expanded.append(LMOp("CX", wa, wb))
            expanded.append(LMOp("Z", wb, "", AffinePhase(ph), None))
            expanded.append(LMOp("CX", wa, wb))
        elif mk == "RXX":
            expanded.append(LMOp("CX", wa, wb))
            expanded.append(LMOp("X", wa, "", AffinePhase(ph), None))
            expanded.append(LMOp("CX", wa, wb))

    return _fold_unitary_local(expanded)


def pass_commuting_2q_reschedule(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    init_w2q: Optional[Dict[str, int]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Exact atomic RZZ/RXX + intra-run Z/X fusion + virtual-sync O(|ops|) DAG list scheduler.

    Guarded by strict non-regression on:
        (two_qubit, t_count, depth_2q, total_quantum_gates, peak_qubits_sequential, peak_qubits).
    """
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < 2:
        return circ, False

    st_old = compute_stats(circ)
    if st_old["two_qubit"] < 2:
        return circ, False

    # Fast path: pure unitary circuit (entire circuit is a single run)
    if all(_is_pure_unitary_op(op) for op in ops):
        new_ops = _reschedule_unitary_run(ops, init_w2q=init_w2q)
        if tuple(new_ops) == ops:
            return circ, False
        cand = _rebuild_circuit(circ, new_ops)
    else:
        # General circuit: reschedule each maximal contiguous pure-unitary run in place,
        # tracking running causal w_2q timestamps so scheduling is globally arrival-aware.
        cur_w2q: Dict[str, int] = {w: 0 for w in circ.inputs}
        bit_2q: Dict[str, int] = {}
        out_ops: List[LMOp] = []
        any_run_changed = False

        def _advance_w2q(op: LMOp) -> None:
            k = op.kind
            c2 = 0
            if op.phase.bits:
                for b in op.phase.bits:
                    if bit_2q.get(b, 0) > c2:
                        c2 = bit_2q[b]
            if op.phase.sign_bits:
                for b in op.phase.sign_bits:
                    if bit_2q.get(b, 0) > c2:
                        c2 = bit_2q[b]
            if op.cond is not None and op.cond.bits:
                for b in op.cond.bits:
                    if bit_2q.get(b, 0) > c2:
                        c2 = bit_2q[b]
            if k in _PREP_KINDS:
                cur_w2q[op.wire] = c2
            elif k in _RESET_KINDS:
                cur_w2q[op.other] = max(cur_w2q.get(op.wire, 0), c2)
            elif k in ("MZ", "MX"):
                bit_2q[op.other] = max(cur_w2q.get(op.wire, 0), c2)
            elif k in _UNITARY_2Q_KINDS:
                e2 = max(cur_w2q.get(op.wire, 0), cur_w2q.get(op.other, 0), c2) + 1
                cur_w2q[op.wire] = e2
                cur_w2q[op.other] = e2
            elif k in _UNITARY_1Q_KINDS:
                if c2 > cur_w2q.get(op.wire, 0):
                    cur_w2q[op.wire] = c2

        i = 0
        while i < n_ops:
            if not _is_pure_unitary_op(ops[i]):
                _advance_w2q(ops[i])
                out_ops.append(ops[i])
                i += 1
                continue
            start = i
            while i < n_ops and _is_pure_unitary_op(ops[i]):
                i += 1
            run = ops[start:i]
            sched_run = _reschedule_unitary_run(run, init_w2q=cur_w2q)
            if tuple(sched_run) != run:
                any_run_changed = True
            for rop in sched_run:
                _advance_w2q(rop)
                out_ops.append(rop)

        if not any_run_changed:
            return circ, False
        cand = _rebuild_circuit(circ, out_ops)

    st_new = compute_stats(cand)
    # Strict non-regression guard on all 6 metrics
    if (
        st_new["two_qubit"] > st_old["two_qubit"]
        or st_new["t_count"] > st_old["t_count"]
        or st_new["depth_2q"] > st_old["depth_2q"]
        or st_new["total_quantum_gates"] > st_old["total_quantum_gates"]
        or st_new["peak_qubits_sequential"] > st_old["peak_qubits_sequential"]
        or st_new["peak_qubits"] > st_old["peak_qubits"]
    ):
        return circ, False

    old_key = (
        int(st_old["two_qubit"]),
        int(st_old["t_count"]),
        int(st_old["depth_2q"]),
        int(st_old["total_quantum_gates"]),
        int(st_old["depth_hw"]),
    )
    new_key = (
        int(st_new["two_qubit"]),
        int(st_new["t_count"]),
        int(st_new["depth_2q"]),
        int(st_new["total_quantum_gates"]),
        int(st_new["depth_hw"]),
    )
    if not (new_key < old_key):
        return circ, False

    _record_trace(
        trace,
        "commuting_2q_reschedule",
        {
            "old_2q": int(st_old["two_qubit"]),
            "new_2q": int(st_new["two_qubit"]),
            "old_t": int(st_old["t_count"]),
            "new_t": int(st_new["t_count"]),
            "old_d2q": int(st_old["depth_2q"]),
            "new_d2q": int(st_new["depth_2q"]),
        },
    )
    return cand, True


# ---------------------------------------------------------------------------
# 3. Scalable 2,048q C++11 Unitary-Island Bridge (G5 v2)
# ---------------------------------------------------------------------------

def _island_cost_key_v2(st: Dict[str, Any]) -> Tuple[int, int, int, int]:
    """Aligned 4-metric island cost key: (two_qubit, t_count, depth_2q, total_quantum_gates)."""
    return (
        int(st["two_qubit"]),
        int(st["t_count"]),
        int(st["depth_2q"]),
        int(st["total_quantum_gates"]),
    )


def _apply_island_hook(
    hook: Optional[Callable[..., Any]],
    sub_circ: LinearMapCircuit,
) -> Optional[LinearMapCircuit]:
    """Invoke an optional pre/post island hook accepting LinearMapCircuit -> LinearMapCircuit or (circ, bool)."""
    if hook is None:
        return None
    try:
        res = hook(sub_circ)
    except Exception:
        return None
    if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], LinearMapCircuit):
        out = res[0]
    elif isinstance(res, LinearMapCircuit):
        out = res
    else:
        return None
    if out.inputs != sub_circ.inputs or out.outputs != sub_circ.outputs:
        return None
    if not all(_is_pure_unitary_op(op) for op in out.ops):
        return None
    return out


def _compile_island_g33(
    work_circ: LinearMapCircuit,
    island_wires: Tuple[str, ...],
    *,
    gen: int,
) -> Tuple[Optional[LinearMapCircuit], str, bool]:
    """Compile a pure unitary island via compile_unitary_fast (native C++11) or PyZX fallback.

    Returns ``(compiled_lm_circ, backend_tag, used_external_compiler)``.
    """
    try:
        pyzx_c = to_pyzx_circuit(work_circ, skip_validate=True)
    except Exception:
        return None, "", False

    opt_pyzx: Optional[zx.Circuit] = None
    backend_tag = ""

    if HAS_NATIVE_BACKEND and compile_unitary_fast is not None:
        try:
            opt_pyzx = compile_unitary_fast(pyzx_c, gen=gen, require_exact_phases=True)
            if opt_pyzx is not None:
                backend_tag = f"luwu_g{gen}_fast"
        except Exception:
            opt_pyzx = None

    if opt_pyzx is None:
        # Clean pure-Python fallback when native C++11 extension is unavailable
        if len(work_circ.ops) > 2000:
            return None, "", False
        try:
            basic_in = pyzx_c.to_basic_gates()
            c_norm = zx.Circuit(basic_in.qubits)
            for g in basic_in.gates:
                if type(g).__name__ == "XPhase":
                    c_norm.add_gate("HAD", g.target)
                    c_norm.add_gate("ZPhase", g.target, phase=g.phase)
                    c_norm.add_gate("HAD", g.target)
                else:
                    c_norm.add_gate(g)
            opt_pyzx = zx.basic_optimization(c_norm, do_swaps=False)
            backend_tag = "pyzx_basic_fallback"
        except Exception:
            return None, "", False

    try:
        opt_sub = from_pyzx_circuit(
            opt_pyzx,
            wire_names=island_wires,
            initial_zero=False,
            already_basic=True,
        )
        folded = _fold_unitary_local(opt_sub.ops)
        opt_sub = LinearMapCircuit(
            inputs=island_wires,
            ops=tuple(folded),
            outputs=island_wires,
            regime="isometry",
        )
    except Exception:
        return None, "", False

    return opt_sub, backend_tag, True


def _optimize_unitary_island_v2(
    sub_ops: Sequence[LMOp],
    island_wires: Tuple[str, ...],
    *,
    gen: int,
    regime: str,
    pre_island_hook: Optional[Callable[..., Any]] = None,
    post_island_hook: Optional[Callable[..., Any]] = None,
    init_w2q: Optional[Dict[str, int]] = None,
) -> Optional[Tuple[Tuple[LMOp, ...], Fraction, str]]:
    """Evaluate G33, G33+reschedule, direct reschedule (+ hooks) with strict non-regression & precision guards."""
    sub_circ = LinearMapCircuit(
        inputs=island_wires,
        ops=tuple(sub_ops),
        outputs=island_wires,
        regime="isometry",
    )
    st_old = compute_stats(sub_circ)
    if st_old["two_qubit"] < 1:
        return None
    key_old = _island_cost_key_v2(st_old)

    # Optional pre-island hook (e.g., B5 Venn-atom / Z-epoch / Clifford passes)
    work_circ = sub_circ
    pre_scalar_phase = _ZERO
    pre_hook_used = False
    if pre_island_hook is not None:
        hooked = _apply_island_hook(pre_island_hook, sub_circ)
        if hooked is not None and hooked.ops != sub_circ.ops:
            work_circ = hooked
            pre_scalar_phase = hooked.scalar.phase % 2
            pre_hook_used = True

    # Collect candidate list: (cand_circ, backend_tag, scalar_hint, needs_external_check)
    candidates: List[Tuple[LinearMapCircuit, str, Fraction, bool]] = []

    if pre_hook_used:
        candidates.append((work_circ, "pre_hook", pre_scalar_phase, True))
        pre_sched, ch_ps = pass_commuting_2q_reschedule(work_circ, init_w2q=init_w2q)
        if ch_ps:
            candidates.append((pre_sched, "pre_hook_sched", pre_scalar_phase, True))

    # Candidate 1: Native C++11 G33 (or pure-Python fallback)
    cand_g33, g33_tag, used_ext = _compile_island_g33(work_circ, island_wires, gen=gen)
    if cand_g33 is not None:
        candidates.append((cand_g33, g33_tag, _ZERO, used_ext))

        # Candidate 2: G33 + commuting 2Q reschedule (run BEFORE strict guard so it can fix D2Q!)
        cand_g33_sched, ch_gs = pass_commuting_2q_reschedule(cand_g33, init_w2q=init_w2q)
        if ch_gs:
            candidates.append((cand_g33_sched, f"{g33_tag}+sched", _ZERO, used_ext))

        if post_island_hook is not None:
            g33_post = _apply_island_hook(post_island_hook, cand_g33)
            if g33_post is not None and g33_post.ops != cand_g33.ops:
                candidates.append((g33_post, f"{g33_tag}+post", g33_post.scalar.phase % 2, True))
                g33_post_sched, ch_gps = pass_commuting_2q_reschedule(g33_post, init_w2q=init_w2q)
                if ch_gps:
                    candidates.append((g33_post_sched, f"{g33_tag}+post+sched", g33_post.scalar.phase % 2, True))

    # Candidate 3: Direct commuting 2Q reschedule on original island
    cand_direct_sched, ch_ds = pass_commuting_2q_reschedule(sub_circ, init_w2q=init_w2q)
    if ch_ds:
        candidates.append((cand_direct_sched, "direct_sched", _ZERO, False))

    if post_island_hook is not None:
        base_for_post = cand_direct_sched if ch_ds else sub_circ
        direct_post = _apply_island_hook(post_island_hook, base_for_post)
        if direct_post is not None and direct_post.ops != sub_circ.ops:
            candidates.append((direct_post, "direct+post", direct_post.scalar.phase % 2, True))

    if not candidates:
        return None

    # Filter candidates by strict non-regression guard on (two_qubit, t_count, depth_2q)
    # and strict improvement on aligned cost key (two_qubit, t_count, depth_2q, total_quantum_gates).
    valid: List[Tuple[Tuple[int, int, int, int], LinearMapCircuit, str, Fraction, bool]] = []
    seen_ops: Set[Tuple[LMOp, ...]] = set()
    for cand_c, tag, sc_hint, ext_flag in candidates:
        c_ops = cand_c.ops
        if c_ops in seen_ops:
            continue
        seen_ops.add(c_ops)
        st_new = compute_stats(cand_c)
        if (
            st_new["two_qubit"] > st_old["two_qubit"]
            or st_new["t_count"] > st_old["t_count"]
            or st_new["depth_2q"] > st_old["depth_2q"]
        ):
            continue
        key_new = _island_cost_key_v2(st_new)
        if not (key_new < key_old):
            continue
        valid.append((key_new, cand_c, tag, sc_hint, ext_flag))

    if not valid:
        return None

    # Rank best-to-worst and verify global phase (k <= 14) + high-denom precision guard (k <= 8)
    valid.sort(key=lambda item: item[0])
    n_wires = len(island_wires)
    has_high_denom = any(
        op.phase.offset.denominator > _HIGH_DENOM_THRESHOLD
        for op in sub_ops
        if op.kind in ("Z", "X")
    )
    need_gp_align_exact = (n_wires <= 5) and (regime in ("postselect", "isometry", "auto"))
    need_gp_align_ket = (5 < n_wires <= 14) and (regime in ("postselect", "isometry", "auto"))
    need_ext_verify = n_wires <= 5
    need_prec_guard = (n_wires <= 8) and has_high_denom

    for _, cand_c, tag, sc_hint, ext_flag in valid:
        gp_corr = sc_hint
        if need_gp_align_exact or (need_ext_verify and ext_flag) or (need_prec_guard and ext_flag):
            cand_unitary = LinearMapCircuit(
                inputs=island_wires,
                ops=cand_c.ops,
                outputs=island_wires,
                regime="isometry",
            )
            try:
                ver = verify_linear_map_exact(sub_circ, cand_unitary, exact_scalar=False, atol=1e-10)
                if not ver["equivalent"]:
                    continue
                if need_gp_align_exact or (regime in ("postselect", "isometry", "auto")):
                    gp_rad = float(ver["global_phase_rad"])
                    if abs(gp_rad) > 1e-12:
                        snapped = snap_angle_to_fraction(gp_rad, max_denom=10**12, tol=1e-13)
                        if abs(float(snapped) * math.pi - gp_rad) > 1e-10:
                            if need_gp_align_exact or need_gp_align_ket:
                                continue
                        else:
                            gp_corr = (-snapped) % 2
                    else:
                        gp_corr = _ZERO
            except Exception:
                continue
        elif need_gp_align_ket:
            try:
                from ._evo_f5_unitary_alg import _align_global_phase_ket

                gp_aligned = _align_global_phase_ket(island_wires, sub_ops, cand_c.ops)
                if gp_aligned is None:
                    continue
                gp_corr = gp_aligned
            except Exception:
                continue
        return cand_c.ops, gp_corr, tag

    return None


def pass_unitary_island_v2(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    max_island_qubits: int = 2048,
    gen: int = 33,
    tried_island_hashes: Optional[Set[int]] = None,
    pre_island_hook: Optional[Callable[..., Any]] = None,
    post_island_hook: Optional[Callable[..., Any]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Scalable up to 2,048q C++11 G33 unitary-island co-optimization with epoch coalescing.

    1. Runs ``coalesce_unitary_epochs`` to expose maximal peak-preserving unitary islands,
       committing the coalesced op ordering ONLY if at least one island strictly improves.
    2. Splits each maximal contiguous pure-unitary run into wire-connected components via
       Union-Find in O(|run| alpha(n)) time.
    3. Skips unchanged islands across outer fixed-point rounds via ``tried_island_hashes``.
    4. Evaluates ``cand_g33``, ``cand_g33_sched``, and ``cand_direct_sched`` (plus optional
       ``pre_island_hook`` / ``post_island_hook``) under strict non-regression on
       ``(two_qubit, t_count, depth_2q)``, exact ``k <= 5`` global-phase alignment, and
       ``k <= 8`` high-denominator precision verification.
    """
    if len(circ.ops) < 4:
        return circ, False

    work_circ = coalesce_unitary_epochs(circ)
    ops = work_circ.ops
    n_ops = len(ops)

    new_ops: List[LMOp] = []
    scalar = work_circ.scalar
    changed = False

    # Track running 2Q timestamps across epochs for arrival-aware rescheduling
    cur_w2q: Dict[str, int] = {w: 0 for w in work_circ.inputs}
    bit_2q: Dict[str, int] = {}

    def _advance_w2q(op: LMOp) -> None:
        k = op.kind
        c2 = 0
        if op.phase.bits:
            for b in op.phase.bits:
                if bit_2q.get(b, 0) > c2:
                    c2 = bit_2q[b]
        if op.phase.sign_bits:
            for b in op.phase.sign_bits:
                if bit_2q.get(b, 0) > c2:
                    c2 = bit_2q[b]
        if op.cond is not None and op.cond.bits:
            for b in op.cond.bits:
                if bit_2q.get(b, 0) > c2:
                    c2 = bit_2q[b]
        if k in _PREP_KINDS:
            cur_w2q[op.wire] = c2
        elif k in _RESET_KINDS:
            cur_w2q[op.other] = max(cur_w2q.get(op.wire, 0), c2)
        elif k in ("MZ", "MX"):
            bit_2q[op.other] = max(cur_w2q.get(op.wire, 0), c2)
        elif k in _UNITARY_2Q_KINDS:
            e2 = max(cur_w2q.get(op.wire, 0), cur_w2q.get(op.other, 0), c2) + 1
            cur_w2q[op.wire] = e2
            cur_w2q[op.other] = e2
        elif k in _UNITARY_1Q_KINDS:
            if c2 > cur_w2q.get(op.wire, 0):
                cur_w2q[op.wire] = c2

    i = 0
    while i < n_ops:
        if not _is_pure_unitary_op(ops[i]):
            _advance_w2q(ops[i])
            new_ops.append(ops[i])
            i += 1
            continue

        start = i
        while i < n_ops and _is_pure_unitary_op(ops[i]):
            i += 1
        run = ops[start:i]

        if len(run) < 4:
            for rop in run:
                _advance_w2q(rop)
                new_ops.append(rop)
            continue

        # Split contiguous unitary run into wire-connected components via Union-Find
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

        for r in comp_order:
            c_ops = comp_ops[r]
            c_wires = tuple(comp_wires[r])
            if len(c_ops) < 4 or len(c_wires) > max_island_qubits:
                for rop in c_ops:
                    _advance_w2q(rop)
                    new_ops.append(rop)
                continue
            if not any(o.kind in _UNITARY_2Q_KINDS for o in c_ops):
                for rop in c_ops:
                    _advance_w2q(rop)
                    new_ops.append(rop)
                continue

            c_ops_tuple = tuple(c_ops)
            island_hash: Optional[int] = None
            if tried_island_hashes is not None:
                island_hash = hash((c_ops_tuple, gen))
                if island_hash in tried_island_hashes:
                    for rop in c_ops:
                        _advance_w2q(rop)
                        new_ops.append(rop)
                    continue

            opt_res = _optimize_unitary_island_v2(
                c_ops_tuple,
                c_wires,
                gen=gen,
                regime=work_circ.regime,
                pre_island_hook=pre_island_hook,
                post_island_hook=post_island_hook,
                init_w2q=cur_w2q,
            )

            if opt_res is not None:
                opt_ops, gp_corr, backend_tag = opt_res
                for rop in opt_ops:
                    _advance_w2q(rop)
                    new_ops.append(rop)
                if gp_corr != 0:
                    scalar = scalar.add_phase(gp_corr)
                changed = True
                if tried_island_hashes is not None and island_hash is not None:
                    tried_island_hashes.add(island_hash)
                _record_trace(
                    trace,
                    "g5_unitary_island_v2_opt",
                    {
                        "backend": backend_tag,
                        "qubits": len(c_wires),
                        "ops_before": len(c_ops),
                        "ops_after": len(opt_ops),
                    },
                )
            else:
                if tried_island_hashes is not None and island_hash is not None:
                    tried_island_hashes.add(island_hash)
                for rop in c_ops:
                    _advance_w2q(rop)
                    new_ops.append(rop)

    if not changed:
        # Do not commit coalesced op order unless at least one island actually improved!
        return circ, False

    return _rebuild_circuit(work_circ, new_ops, scalar=scalar), True
