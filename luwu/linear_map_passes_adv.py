"""Advanced Evolutionary ZX_perp + hybrid Passes for General Linear Maps (G4, G5, G6).

Implements the upper three generations of the LuWu General Linear-Map Compiler:

  - **G4** (:func:`pass_postselect_lcu_and_teleport`):
      1. Closed disconnected 1-qubit and 2-qubit component exact scalar contraction
         (analytical symbolic ``LinearMapScalar`` formulas + exact 2x2/4x4 fallback).
      2. Bidirectional boundary preparation/post-selection absorption & COPY (Alg 3A).
      3. Ancilla-sandwiched Z-basis and X-basis phase-gadget elimination.
      4. General single-ancilla LCU-to-unitary / Pauli / rank-1-projector contraction
         (collapses ``c_0 I + c_1 P`` whenever ``|c_0 + c_1| == |c_0 - c_1|``, e.g.
         ``LCU(I + iZ)`` -> ``S^dagger`` with exact scalar ``(1/sqrt(2)) e^{i*pi/4}``).
      5. Boolean-spider 1D/2D MBQC, post-selected & CPTP Bell-teleportation, Baumer
         Bell-bridge long-range CNOT, and magic-state T-injection wire-bend collapse
         (Alg 3B), including adaptive ``sign_bits`` cancellation.
      6. Active clean-ancilla compute-uncompute Toffoli-to-MBU rewrite (Alg 3C,
         ``allow_active_mbu=True``): replaces uncompute 7-T 6-CX ``CCX`` + ``DISCARD``
         with exact 0-T Gidney MBU ``MX(anc, m); cond(m): CZ(a, b)``.

  - **G5** (:func:`pass_unitary_island`):
      Extracts maximal DAG-convex pure unitary islands (split into wire-connected
      components via Union-Find to preserve ``peak_qubits``), compiles each island
      with native C++11 ``compile_unitary(..., gen=33)`` (falling back cleanly to
      PyZX ``basic_optimization`` when the native C++11 extension is unavailable),
      and enforces a strict lexicographic acceptance guard on
      ``(t_count, two_qubit, depth_2q, total_quantum_gates)`` plus global-phase
      alignment on small pure/postselected islands.

  - **G6** (:func:`pass_active_constant_depth`):
      Streaming low-peak-ancilla constant-2Q-depth dynamic rewrites:
      - Alg 4A-1: ``|0>``-rooted GHZ prep -> exact **2Q-depth = 2** (``peak = k``).
      - Alg 4B: Weight-``n`` arbitrary-angle non-Clifford phase gadget
        ``exp(-i (theta/2) Z^{tensor n})`` -> exact **2Q-depth = 3**, ZERO extra
        T gates (``peak = n + 4``).
      - Alg 4A-2: General unitary CNOT-star / CZ-star (and CNOT-fanin) fanout ->
        exact **2Q-depth = 3** (``peak = n_live + 3``).
      - Alg 4A-3: General unitary CNOT staircase (prefix-XOR) -> exact **2Q-depth = 3**
        (``peak = n_live + 2``).

All passes adhere strictly to the signature:
    ``(circ: LinearMapCircuit, trace: Optional[List[Dict[str, Any]]] = None, ...) -> Tuple[LinearMapCircuit, bool]``
run in ``O(|ops|)`` or ``O(|ops| log |ops|)`` time, preserve ``validate_linear_map_circuit``,
and pass exact Tier 1 / Tier 2 / Tier 3 verification.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from fractions import Fraction
import math
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import pyzx as zx

from .linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    compute_stats,
    from_pyzx_circuit,
    snap_angle_to_fraction,
    to_pyzx_circuit,
    validate_linear_map_circuit,
)
from .linear_map_oracle import (
    verify_linear_map_exact,
)

try:
    from .unitary import HAS_NATIVE_BACKEND, compile_unitary
except Exception:
    HAS_NATIVE_BACKEND = False
    compile_unitary = None  # type: ignore[assignment]


__all__ = [
    "pass_postselect_lcu_and_teleport",
    "pass_unitary_island",
    "pass_active_constant_depth",
    "run_linear_map_g4",
    "run_linear_map_g5",
    "run_linear_map_g6",
]


# ---------------------------------------------------------------------------
# Constants & Lightweight Shared Helpers
# ---------------------------------------------------------------------------

_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_ZERO_PHASE: AffinePhase = AffinePhase(Fraction(0))
_PI_PHASE: AffinePhase = AffinePhase(Fraction(1))
_UNITARY_1Q_KINDS: FrozenSet[str] = frozenset({"Z", "X", "H"})
_UNITARY_2Q_KINDS: FrozenSet[str] = frozenset({"CX", "CZ"})
_UNITARY_KINDS: FrozenSet[str] = _UNITARY_1Q_KINDS | _UNITARY_2Q_KINDS
_PREP_KINDS: FrozenSet[str] = frozenset({"PZ", "PX"})
_POST_KINDS: FrozenSet[str] = frozenset({"POST_Z", "POST_X"})
_MEAS_KINDS: FrozenSet[str] = frozenset({"MZ", "MX"})
_CLOSE_KINDS: FrozenSet[str] = frozenset({"MZ", "MX", "POST_Z", "POST_X", "DISCARD"})
_PURE_KINDS: FrozenSet[str] = _PREP_KINDS | _POST_KINDS | _UNITARY_KINDS


def _record_trace(
    trace: Optional[List[Dict[str, Any]]],
    rule: str,
    detail: Any = None,
) -> None:
    if trace is not None:
        trace.append({"rule": rule, "detail": detail})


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


def _complex_to_lm_scalar(z: complex, tol: float = 1e-12) -> LinearMapScalar:
    """Convert an exact complex amplitude into a clean LinearMapScalar."""
    mag = abs(z)
    if mag <= tol:
        return LinearMapScalar(is_zero=True)
    # Try exact sqrt(2)^k * exp(i*pi*p)
    k = int(round(2.0 * math.log2(mag)))
    mag_k = math.ldexp(1.0, k // 2) * (math.sqrt(2.0) if (k & 1) else 1.0)
    ang_rad = math.atan2(z.imag, z.real)
    p = snap_angle_to_fraction(ang_rad, max_denom=1024, tol=1e-10) % 2
    if abs(mag - mag_k) <= tol * max(1.0, mag):
        cand = mag_k * _exp_i_pi(p)
        if abs(z - cand) <= tol * max(1.0, mag):
            return LinearMapScalar(power2=k, phase=p)
    return LinearMapScalar(floatfactor=complex(z))


def _collect_used_names(circ: LinearMapCircuit) -> Tuple[Set[str], Set[str]]:
    used_wires: Set[str] = set(circ.inputs) | set(circ.outputs)
    used_bits: Set[str] = set(circ.classical_outputs) | set(circ.classical_map.keys())
    for ab in circ.classical_map.values():
        used_bits.update(ab.bits)
    for op in circ.ops:
        used_wires.add(op.wire)
        if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other:
            used_wires.add(op.other)
        elif op.kind in ("MZ", "MX") and op.other:
            used_bits.add(op.other)
        if op.phase.bits:
            used_bits.update(op.phase.bits)
        if op.phase.sign_bits:
            used_bits.update(op.phase.sign_bits)
        if op.cond is not None and op.cond.bits:
            used_bits.update(op.cond.bits)
    return used_wires, used_bits


class _NameAllocator:
    __slots__ = ("used_wires", "used_bits", "_wc", "_bc")

    def __init__(self, circ: LinearMapCircuit) -> None:
        self.used_wires, self.used_bits = _collect_used_names(circ)
        self._wc = 0
        self._bc = 0

    def fresh_wire(self, prefix: str = "_aw") -> str:
        while True:
            cand = f"{prefix}{self._wc}"
            self._wc += 1
            if cand not in self.used_wires:
                self.used_wires.add(cand)
                return cand

    def fresh_bit(self, prefix: str = "_ab") -> str:
        while True:
            cand = f"{prefix}{self._bc}"
            self._bc += 1
            if cand not in self.used_bits:
                self.used_bits.add(cand)
                return cand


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


def _is_pure_unitary_op(op: LMOp) -> bool:
    return (
        op.kind in _UNITARY_KINDS
        and op.cond is None
        and op.phase.is_const()
    )


def _rebuild_circuit(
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
        classical_map=dict(circ.classical_map) if classical_map is None else classical_map,
        scalar=circ.scalar if scalar is None else scalar,
        regime=circ.regime,
        metadata=dict(circ.metadata),
    )


# ---------------------------------------------------------------------------
# G4 Sub-pass 4.0: Local Cleanup & Bidirectional Boundary Absorption
# ---------------------------------------------------------------------------

def _is_z_diag_on_wire(op: LMOp, w: str) -> bool:
    """Return True if op commutes with Z_w (leaves computational basis of w unchanged)."""
    k = op.kind
    if k == "Z":
        return True
    if k == "CZ":
        return True
    if k == "CX":
        return op.wire == w  # control only
    return False


def _is_x_diag_on_wire(op: LMOp, w: str) -> bool:
    """Return True if op commutes with X_w."""
    k = op.kind
    if k == "X":
        return True
    if k == "CX":
        return op.other == w  # target only
    return False


def _local_boundary_and_cancel(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """O(|ops|) local 1Q/2Q fusion + forward prep COPY/absorb + backward POST COPY/absorb."""
    ops: List[LMOp] = list(circ.ops)
    scalar = circ.scalar
    changed = False

    # 1. Strip trivial conds and zero-phase Z/X ops
    cleaned: List[LMOp] = []
    for op in ops:
        if op.cond is not None and op.cond.is_const():
            changed = True
            if op.cond.const == 0:
                _record_trace(trace, "g4_const_zero_cond_drop", op.kind)
                continue
            op = LMOp(op.kind, op.wire, op.other, op.phase, None)
        if op.kind in ("Z", "X") and op.cond is None and op.phase.is_zero():
            changed = True
            continue
        cleaned.append(op)
    ops = cleaned

    # 2. Forward pass: local 1Q/2Q fusion + prep absorption & forward COPY
    # Track last emitted op index per live wire for O(1) adjacent fusion/cancellation.
    out_ops: List[Optional[LMOp]] = []
    last_on_wire: Dict[str, int] = {}

    def _emit(op: LMOp) -> int:
        pos = len(out_ops)
        out_ops.append(op)
        last_on_wire[op.wire] = pos
        if op.kind in ("CX", "CZ"):
            last_on_wire[op.other] = pos
        elif op.kind in ("RESET_Z", "RESET_X"):
            last_on_wire.pop(op.wire, None)
            last_on_wire[op.other] = pos
        elif op.kind in _CLOSE_KINDS:
            last_on_wire.pop(op.wire, None)
        return pos

    def _find_prev_on_wire(w: str, before_pos: int) -> int:
        # Only used when an op is deleted; bounded scan only on deletion
        for p in range(before_pos - 1, -1, -1):
            o = out_ops[p]
            if o is None:
                continue
            if o.wire == w or (o.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and o.other == w):
                return p
        return -1

    # Actually keep a per-wire stack of active op indices so deletion is O(1)!
    wire_stack: Dict[str, List[int]] = {}
    bit_def_pos: Dict[str, int] = {}

    def _phase_ready_at(ph: AffinePhase, target_pos: int) -> bool:
        for b in ph.bits:
            if bit_def_pos.get(b, 10**18) >= target_pos:
                return False
        for b in ph.sign_bits:
            if bit_def_pos.get(b, 10**18) >= target_pos:
                return False
        return True

    def _push_emit(op: LMOp) -> None:
        pos = len(out_ops)
        out_ops.append(op)
        if op.kind in ("MZ", "MX"):
            bit_def_pos[op.other] = pos
        if op.kind in ("CX", "CZ"):
            wire_stack.setdefault(op.wire, []).append(pos)
            wire_stack.setdefault(op.other, []).append(pos)
        elif op.kind in ("RESET_Z", "RESET_X"):
            wire_stack.setdefault(op.wire, []).append(pos)
            wire_stack[op.other] = [pos]
        else:
            wire_stack.setdefault(op.wire, []).append(pos)

    def _pop_last(w: str) -> Optional[Tuple[int, LMOp]]:
        st = wire_stack.get(w)
        while st:
            pos = st[-1]
            o = out_ops[pos]
            if o is None:
                st.pop()
                continue
            return pos, o
        return None

    def _delete_at(pos: int) -> None:
        o = out_ops[pos]
        if o is None:
            return
        out_ops[pos] = None
        for ww in _op_wires(o):
            st = wire_stack.get(ww)
            if st and st[-1] == pos:
                st.pop()

    for op in ops:
        # Try forward rewrite against the immediate predecessor on op's wire(s)
        k = op.kind
        if k in ("Z", "X") and op.cond is None and op.phase.is_zero():
            changed = True
            continue

        if k in ("Z", "X", "H") and op.cond is None:
            prev = _pop_last(op.wire)
            if prev is not None:
                p_pos, p_op = prev
                pk = p_op.kind
                if pk == "PZ" and p_op.cond is None:
                    if k == "X" and p_op.phase.can_add(op.phase) and _phase_ready_at(op.phase, p_pos):
                        out_ops[p_pos] = LMOp("PZ", p_op.wire, "", p_op.phase + op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_pz_absorb_x", op.wire)
                        continue
                    if k == "H":
                        out_ops[p_pos] = LMOp("PX", p_op.wire, "", p_op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_pz_h_to_px", op.wire)
                        continue
                    if k == "Z" and p_op.phase.is_const() and op.phase.is_const():
                        if p_op.phase.offset == 0:
                            changed = True
                            _record_trace(trace, "g4_pz0_absorb_z", op.wire)
                            continue
                        if p_op.phase.offset == 1:
                            scalar = scalar.add_phase(op.phase.offset)
                            changed = True
                            _record_trace(trace, "g4_pz1_absorb_z", op.wire)
                            continue
                elif pk == "PX" and p_op.cond is None:
                    if k == "Z" and p_op.phase.can_add(op.phase) and _phase_ready_at(op.phase, p_pos):
                        out_ops[p_pos] = LMOp("PX", p_op.wire, "", p_op.phase + op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_px_absorb_z", op.wire)
                        continue
                    if k == "H":
                        out_ops[p_pos] = LMOp("PZ", p_op.wire, "", p_op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_px_h_to_pz", op.wire)
                        continue
                    if k == "X" and p_op.phase.is_const() and op.phase.is_const():
                        if p_op.phase.offset == 0:
                            changed = True
                            _record_trace(trace, "g4_px0_absorb_x", op.wire)
                            continue
                        if p_op.phase.offset == 1:
                            scalar = scalar.add_phase(op.phase.offset)
                            changed = True
                            _record_trace(trace, "g4_px1_absorb_x", op.wire)
                            continue
                elif pk == k and p_op.cond is None:
                    if k == "H":
                        _delete_at(p_pos)
                        changed = True
                        _record_trace(trace, "g4_hh_cancel", op.wire)
                        continue
                    if p_op.phase.can_add(op.phase):
                        merged_ph = p_op.phase + op.phase
                        if merged_ph.is_zero():
                            _delete_at(p_pos)
                        elif _phase_ready_at(op.phase, p_pos):
                            out_ops[p_pos] = LMOp(k, op.wire, "", merged_ph, None)
                        else:
                            _delete_at(p_pos)
                            _push_emit(LMOp(k, op.wire, "", merged_ph, None))
                        changed = True
                        continue
                elif k == "H" and pk in ("Z", "X") and p_op.cond is None:
                    # Check H -> Z/X -> H = X/Z
                    st = wire_stack[op.wire]
                    # Find op before p_pos on op.wire
                    prev2_pos = -1
                    for j in range(len(st) - 2, -1, -1):
                        if out_ops[st[j]] is not None:
                            prev2_pos = st[j]
                            break
                    if prev2_pos >= 0:
                        p2 = out_ops[prev2_pos]
                        if p2 is not None and p2.kind == "H" and p2.cond is None:
                            new_k = "X" if pk == "Z" else "Z"
                            _delete_at(p_pos)
                            _delete_at(prev2_pos)
                            # Re-emit new_k and fuse if possible
                            _push_emit(LMOp(new_k, op.wire, "", p_op.phase, None))
                            changed = True
                            _record_trace(trace, "g4_h_conj_1q", op.wire)
                            continue

        elif k == "CX" and op.cond is None:
            pc = _pop_last(op.wire)
            pt = _pop_last(op.other)
            # Identical adjacent CX cancel
            if pc is not None and pt is not None and pc[0] == pt[0]:
                if pc[1].kind == "CX" and pc[1].cond is None and pc[1].wire == op.wire and pc[1].other == op.other:
                    _delete_at(pc[0])
                    changed = True
                    _record_trace(trace, "g4_cx_cx_cancel", (op.wire, op.other))
                    continue
            # Forward COPY from PZ(0/1) on control
            if pc is not None and pc[1].kind == "PZ" and pc[1].cond is None and pc[1].phase.is_pauli_only():
                ph = pc[1].phase
                changed = True
                _record_trace(trace, "g4_fwd_copy_cx_pz", (op.wire, op.other))
                if not ph.is_zero():
                    _push_emit(LMOp("X", op.other, "", ph, None))
                continue
            # Forward COPY from PX(0/1) on target
            if pt is not None and pt[1].kind == "PX" and pt[1].cond is None and pt[1].phase.is_pauli_only():
                ph = pt[1].phase
                changed = True
                _record_trace(trace, "g4_fwd_copy_cx_px", (op.wire, op.other))
                if not ph.is_zero():
                    _push_emit(LMOp("Z", op.wire, "", ph, None))
                continue

        elif k == "CZ" and op.cond is None:
            pa = _pop_last(op.wire)
            pb = _pop_last(op.other)
            if pa is not None and pb is not None and pa[0] == pb[0]:
                if pa[1].kind == "CZ" and pa[1].cond is None:
                    _delete_at(pa[0])
                    changed = True
                    _record_trace(trace, "g4_cz_cz_cancel", (op.wire, op.other))
                    continue
            if pa is not None and pa[1].kind == "PZ" and pa[1].cond is None and pa[1].phase.is_pauli_only():
                ph = pa[1].phase
                changed = True
                _record_trace(trace, "g4_fwd_copy_cz_pz", (op.wire, op.other))
                if not ph.is_zero():
                    _push_emit(LMOp("Z", op.other, "", ph, None))
                continue
            if pb is not None and pb[1].kind == "PZ" and pb[1].cond is None and pb[1].phase.is_pauli_only():
                ph = pb[1].phase
                changed = True
                _record_trace(trace, "g4_fwd_copy_cz_pz", (op.other, op.wire))
                if not ph.is_zero():
                    _push_emit(LMOp("Z", op.wire, "", ph, None))
                continue

        _push_emit(op)

    fwd_ops: List[LMOp] = [o for o in out_ops if o is not None]

    # 3. Backward pass: POST_Z / POST_X absorption & backward COPY (Alg 3A)
    rev_out: List[Optional[LMOp]] = []
    rev_stack: Dict[str, List[int]] = {}

    def _rpush(op: LMOp) -> None:
        pos = len(rev_out)
        rev_out.append(op)
        if op.kind in ("CX", "CZ"):
            rev_stack.setdefault(op.wire, []).append(pos)
            rev_stack.setdefault(op.other, []).append(pos)
        elif op.kind in ("RESET_Z", "RESET_X"):
            rev_stack.setdefault(op.wire, []).append(pos)
            rev_stack.setdefault(op.other, []).append(pos)
        else:
            rev_stack.setdefault(op.wire, []).append(pos)

    def _rpop_next(w: str) -> Optional[Tuple[int, LMOp]]:
        st = rev_stack.get(w)
        while st:
            pos = st[-1]
            o = rev_out[pos]
            if o is None:
                st.pop()
                continue
            return pos, o
        return None

    fwd_bit_def: Dict[str, int] = {
        o.other: idx_b for idx_b, o in enumerate(fwd_ops) if o.kind in ("MZ", "MX")
    }

    def _bwd_phase_ready_before(ph: AffinePhase, cur_idx: int) -> bool:
        for b in ph.bits:
            if fwd_bit_def.get(b, 10**18) >= cur_idx:
                return False
        for b in ph.sign_bits:
            if fwd_bit_def.get(b, 10**18) >= cur_idx:
                return False
        return True

    for idx_f in range(len(fwd_ops) - 1, -1, -1):
        op = fwd_ops[idx_f]
        k = op.kind
        if k in ("Z", "X", "H") and op.cond is None:
            nxt = _rpop_next(op.wire)
            if nxt is not None:
                n_pos, n_op = nxt
                nk = n_op.kind
                if nk == "POST_Z":
                    if k == "X" and n_op.phase.can_add(op.phase):
                        rev_out[n_pos] = LMOp("POST_Z", n_op.wire, "", n_op.phase + op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_post_z_absorb_x", op.wire)
                        continue
                    if k == "H":
                        rev_out[n_pos] = LMOp("POST_X", n_op.wire, "", n_op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_h_post_z_to_post_x", op.wire)
                        continue
                    if k == "Z" and n_op.phase.is_const() and op.phase.is_const():
                        if n_op.phase.offset == 0:
                            changed = True
                            _record_trace(trace, "g4_post_z0_absorb_z", op.wire)
                            continue
                        if n_op.phase.offset == 1:
                            scalar = scalar.add_phase(op.phase.offset)
                            changed = True
                            _record_trace(trace, "g4_post_z1_absorb_z", op.wire)
                            continue
                elif nk == "POST_X":
                    if k == "Z" and n_op.phase.can_add(op.phase):
                        rev_out[n_pos] = LMOp("POST_X", n_op.wire, "", n_op.phase + op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_post_x_absorb_z", op.wire)
                        continue
                    if k == "H":
                        rev_out[n_pos] = LMOp("POST_Z", n_op.wire, "", n_op.phase, None)
                        changed = True
                        _record_trace(trace, "g4_h_post_x_to_post_z", op.wire)
                        continue
                    if k == "X" and n_op.phase.is_const() and op.phase.is_const():
                        if n_op.phase.offset == 0:
                            changed = True
                            _record_trace(trace, "g4_post_x0_absorb_x", op.wire)
                            continue
                        if n_op.phase.offset == 1:
                            scalar = scalar.add_phase(op.phase.offset)
                            changed = True
                            _record_trace(trace, "g4_post_x1_absorb_x", op.wire)
                            continue
                elif nk == "DISCARD":
                    changed = True
                    _record_trace(trace, "g4_discard_absorb_1q", op.wire)
                    continue

        elif k == "CX" and op.cond is None:
            nc = _rpop_next(op.wire)
            nt = _rpop_next(op.other)
            if (
                nc is not None
                and nc[1].kind == "POST_Z"
                and nc[1].phase.is_pauli_only()
                and (nc[1].phase.is_zero() or _bwd_phase_ready_before(nc[1].phase, idx_f))
            ):
                ph = nc[1].phase
                changed = True
                _record_trace(trace, "g4_bwd_copy_cx_post_z", (op.wire, op.other))
                if not ph.is_zero():
                    _rpush(LMOp("X", op.other, "", ph, None))
                continue
            if (
                nt is not None
                and nt[1].kind == "POST_X"
                and nt[1].phase.is_pauli_only()
                and (nt[1].phase.is_zero() or _bwd_phase_ready_before(nt[1].phase, idx_f))
            ):
                ph = nt[1].phase
                changed = True
                _record_trace(trace, "g4_bwd_copy_cx_post_x", (op.wire, op.other))
                if not ph.is_zero():
                    _rpush(LMOp("Z", op.wire, "", ph, None))
                continue
            if nc is not None and nt is not None and nc[1].kind == "DISCARD" and nt[1].kind == "DISCARD":
                changed = True
                _record_trace(trace, "g4_discard_both_cx", (op.wire, op.other))
                continue

        elif k == "CZ" and op.cond is None:
            na = _rpop_next(op.wire)
            nb = _rpop_next(op.other)
            if (
                na is not None
                and na[1].kind == "POST_Z"
                and na[1].phase.is_pauli_only()
                and (na[1].phase.is_zero() or _bwd_phase_ready_before(na[1].phase, idx_f))
            ):
                ph = na[1].phase
                changed = True
                _record_trace(trace, "g4_bwd_copy_cz_post_z", (op.wire, op.other))
                if not ph.is_zero():
                    _rpush(LMOp("Z", op.other, "", ph, None))
                continue
            if (
                nb is not None
                and nb[1].kind == "POST_Z"
                and nb[1].phase.is_pauli_only()
                and (nb[1].phase.is_zero() or _bwd_phase_ready_before(nb[1].phase, idx_f))
            ):
                ph = nb[1].phase
                changed = True
                _record_trace(trace, "g4_bwd_copy_cz_post_z", (op.other, op.wire))
                if not ph.is_zero():
                    _rpush(LMOp("Z", op.wire, "", ph, None))
                continue
            if na is not None and nb is not None and na[1].kind == "DISCARD" and nb[1].kind == "DISCARD":
                changed = True
                _record_trace(trace, "g4_discard_both_cz", (op.wire, op.other))
                continue

        _rpush(op)

    final_ops = [o for o in reversed(rev_out) if o is not None]
    if not changed:
        return circ, False
    return _rebuild_circuit(circ, final_ops, scalar=scalar), True


# ---------------------------------------------------------------------------
# G4 Sub-pass 4.1: Closed Disconnected 1Q & 2Q Component Scalar Contraction
# ---------------------------------------------------------------------------

def _eval_1q_inner_symbolic(
    prep_kind: str,
    a: Fraction,
    post_kind: str,
    b: Fraction,
) -> LinearMapScalar:
    """Exact symbolic LinearMapScalar for <POST_{Z/X}(b) | P{Z/X}(a)>."""
    a = a % 2
    b = b % 2
    if (prep_kind == "PZ" and post_kind == "POST_Z") or (prep_kind == "PX" and post_kind == "POST_X"):
        # (1 + exp(i*pi*(a + b))) / 2
        return LinearMapScalar(power2=-2).add_phase_node((a + b) % 2)
    # Cross basis: <POST_Z(b) | PX(a)> or <POST_X(b) | PZ(a)> (symmetric in a, b!)
    if b == 0 or a == 0:
        return LinearMapScalar(power2=-1)
    if b == 1:
        return LinearMapScalar(power2=-1, phase=a)
    if a == 1:
        return LinearMapScalar(power2=-1, phase=b)
    ca = _exp_i_pi(a)
    cb = _exp_i_pi(b)
    val = (0.5 * _INV_SQRT2) * ((1.0 + cb) + (1.0 - cb) * ca)
    return _complex_to_lm_scalar(val)


def _apply_1q_vec(op: LMOp, v0: complex, v1: complex) -> Tuple[complex, complex]:
    k = op.kind
    if k == "Z":
        return v0, v1 * _exp_i_pi(op.phase.offset)
    if k == "H":
        return _INV_SQRT2 * (v0 + v1), _INV_SQRT2 * (v0 - v1)
    if k == "X":
        c = _exp_i_pi(op.phase.offset)
        a = 0.5 * (1.0 + c)
        b = 0.5 * (1.0 - c)
        return a * v0 + b * v1, b * v0 + a * v1
    raise ValueError(f"Unexpected 1Q op {k!r}")


def _prep_vec(kind: str, ph: Fraction) -> Tuple[complex, complex]:
    c = _exp_i_pi(ph)
    if kind == "PZ":
        return 0.5 * (1.0 + c), 0.5 * (1.0 - c)
    if kind == "PX":
        return _INV_SQRT2 + 0.0j, _INV_SQRT2 * c
    raise ValueError(f"Unexpected prep kind {kind!r}")


def _post_bra(kind: str, ph: Fraction) -> Tuple[complex, complex]:
    c = _exp_i_pi(ph)
    if kind == "POST_Z":
        return 0.5 * (1.0 + c), 0.5 * (1.0 - c)
    if kind == "POST_X":
        return _INV_SQRT2 + 0.0j, _INV_SQRT2 * c
    raise ValueError(f"Unexpected post kind {kind!r}")


def _eval_closed_1q_component(comp_ops: Sequence[LMOp]) -> LinearMapScalar:
    """Evaluate a closed 1-qubit pure component [PZ/PX, 1Q*, POST_Z/POST_X] to exact LinearMapScalar."""
    prep = comp_ops[0]
    post = comp_ops[-1]
    mid = comp_ops[1:-1]
    if not mid:
        return _eval_1q_inner_symbolic(prep.kind, prep.phase.offset, post.kind, post.phase.offset)
    # Fast symbolic reduction for single mid op (or H-flipped prep)
    pk, pa = prep.kind, prep.phase.offset
    ek, eb = post.kind, post.phase.offset
    s_acc = LinearMapScalar()
    # Fold from left
    lo = 0
    hi = len(mid) - 1
    while lo <= hi:
        g = mid[lo]
        if pk == "PZ":
            if g.kind == "X":
                pa = (pa + g.phase.offset) % 2
                lo += 1
                continue
            if g.kind == "H":
                pk = "PX"
                lo += 1
                continue
            if g.kind == "Z" and pa == 0:
                lo += 1
                continue
            if g.kind == "Z" and pa == 1:
                s_acc = s_acc.add_phase(g.phase.offset)
                lo += 1
                continue
        else:  # PX
            if g.kind == "Z":
                pa = (pa + g.phase.offset) % 2
                lo += 1
                continue
            if g.kind == "H":
                pk = "PZ"
                lo += 1
                continue
            if g.kind == "X" and pa == 0:
                lo += 1
                continue
            if g.kind == "X" and pa == 1:
                s_acc = s_acc.add_phase(g.phase.offset)
                lo += 1
                continue
        break
    while lo <= hi:
        g = mid[hi]
        if ek == "POST_Z":
            if g.kind == "X":
                eb = (eb + g.phase.offset) % 2
                hi -= 1
                continue
            if g.kind == "H":
                ek = "POST_X"
                hi -= 1
                continue
            if g.kind == "Z" and eb == 0:
                hi -= 1
                continue
            if g.kind == "Z" and eb == 1:
                s_acc = s_acc.add_phase(g.phase.offset)
                hi -= 1
                continue
        else:  # POST_X
            if g.kind == "Z":
                eb = (eb + g.phase.offset) % 2
                hi -= 1
                continue
            if g.kind == "H":
                ek = "POST_Z"
                hi -= 1
                continue
            if g.kind == "X" and eb == 0:
                hi -= 1
                continue
            if g.kind == "X" and eb == 1:
                s_acc = s_acc.add_phase(g.phase.offset)
                hi -= 1
                continue
        break
    if lo > hi:
        return s_acc.mul(_eval_1q_inner_symbolic(pk, pa, ek, eb))

    # General exact 2-vector contraction
    v0, v1 = _prep_vec(pk, pa)
    for g in mid[lo : hi + 1]:
        v0, v1 = _apply_1q_vec(g, v0, v1)
    b0, b1 = _post_bra(ek, eb)
    return s_acc.mul(_complex_to_lm_scalar(b0 * v0 + b1 * v1))


def _eval_closed_2q_component(comp_ops: Sequence[LMOp], w0: str, w1: str) -> LinearMapScalar:
    """Exact 4-amplitude contraction of a closed 2-qubit pure component on (w0, w1)."""
    # Track 4-element state [00, 01, 10, 11] once both prepped, or 2-element while 1 live
    live: List[str] = []
    vec: List[complex] = [1.0 + 0.0j]

    for op in comp_ops:
        k = op.kind
        if k in ("PZ", "PX"):
            a0, a1 = _prep_vec(k, op.phase.offset)
            new_vec: List[complex] = []
            for x in vec:
                new_vec.append(x * a0)
                new_vec.append(x * a1)
            vec = new_vec
            live.append(op.wire)
        elif k in ("POST_Z", "POST_X"):
            idx = live.index(op.wire)
            b0, b1 = _post_bra(k, op.phase.offset)
            if len(live) == 1:
                vec = [b0 * vec[0] + b1 * vec[1]]
            elif idx == 0:
                vec = [b0 * vec[0] + b1 * vec[2], b0 * vec[1] + b1 * vec[3]]
            else:
                vec = [b0 * vec[0] + b1 * vec[1], b0 * vec[2] + b1 * vec[3]]
            live.pop(idx)
        elif k in ("Z", "X", "H"):
            idx = live.index(op.wire)
            if len(live) == 1:
                u0, u1 = _apply_1q_vec(op, vec[0], vec[1])
                vec = [u0, u1]
            elif idx == 0:
                u0, u2 = _apply_1q_vec(op, vec[0], vec[2])
                u1, u3 = _apply_1q_vec(op, vec[1], vec[3])
                vec = [u0, u1, u2, u3]
            else:
                u0, u1 = _apply_1q_vec(op, vec[0], vec[1])
                u2, u3 = _apply_1q_vec(op, vec[2], vec[3])
                vec = [u0, u1, u2, u3]
        elif k == "CZ":
            vec[3] = -vec[3]
        elif k == "CX":
            ic = live.index(op.wire)
            if ic == 0:
                vec[2], vec[3] = vec[3], vec[2]
            else:
                vec[1], vec[3] = vec[3], vec[1]
        else:
            raise ValueError(f"Unsupported op {k!r} in 2Q closed contraction")

    return _complex_to_lm_scalar(vec[0])


def _contract_closed_components(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Contract all closed 1Q & 2Q disconnected components into exact LinearMapScalar in O(|ops|)."""
    ops = circ.ops
    if not ops:
        return circ, False

    ext_wires: Set[str] = set(circ.inputs) | set(circ.outputs)
    parent: Dict[str, str] = {}

    def _find(x: str) -> str:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for op in ops:
        w = op.wire
        if w not in parent:
            parent[w] = w
        if op.kind in ("CX", "CZ", "RESET_Z", "RESET_X"):
            w2 = op.other
            if w2 not in parent:
                parent[w2] = w2
            _union(w, w2)

    comp_wires: Dict[str, Set[str]] = {}
    comp_op_indices: Dict[str, List[int]] = {}
    for w in parent:
        r = _find(w)
        comp_wires.setdefault(r, set()).add(w)
    for i, op in enumerate(ops):
        r = _find(op.wire)
        comp_op_indices.setdefault(r, []).append(i)

    delete_indices: Set[int] = set()
    scalar = circ.scalar
    changed = False

    for root, wires in comp_wires.items():
        if len(wires) > 2:
            continue
        if wires & ext_wires:
            continue
        idxs = comp_op_indices.get(root, ())
        if not idxs:
            continue

        # Check whether component is pure prep->unitary->post OR pure prep->unitary->discard
        all_pure_post = True
        all_unitary_discard = True
        has_post = False
        has_discard = False
        for i in idxs:
            op = ops[i]
            if op.cond is not None or not op.phase.is_const():
                all_pure_post = False
                all_unitary_discard = False
                break
            if op.kind in _POST_KINDS:
                has_post = True
                all_unitary_discard = False
            elif op.kind == "DISCARD":
                has_discard = True
                all_pure_post = False
            elif op.kind not in (_PREP_KINDS | _UNITARY_KINDS):
                all_pure_post = False
                all_unitary_discard = False
                break

        if all_pure_post and has_post:
            comp_ops = [ops[i] for i in idxs]
            if len(wires) == 1:
                sc = _eval_closed_1q_component(comp_ops)
            else:
                ws = sorted(wires)
                sc = _eval_closed_2q_component(comp_ops, ws[0], ws[1])
            scalar = scalar.mul(sc)
            delete_indices.update(idxs)
            changed = True
            _record_trace(trace, "g4_closed_component_scalar", {"wires": sorted(wires), "scalar": repr(sc)})
        elif all_unitary_discard and has_discard:
            # Trace of unitary applied to normalized pure product state is identically 1
            delete_indices.update(idxs)
            changed = True
            _record_trace(trace, "g4_closed_discard_component", sorted(wires))

    if not changed:
        return circ, False

    new_ops = [op for i, op in enumerate(ops) if i not in delete_indices]
    return _rebuild_circuit(circ, new_ops, scalar=scalar), True


# ---------------------------------------------------------------------------
# G4 Sub-pass 4.2 & 4.3: Ancilla Phase-Gadget & Single-Ancilla LCU Contraction
# ---------------------------------------------------------------------------

def _wire_ops_commute_in_range(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    w: str,
    lo_exclusive: int,
    hi_exclusive: int,
    pred: Callable[[LMOp], bool],
    skip_indices: Set[int],
) -> bool:
    """Check in O(k log |ops|) that every op on `w` in (lo_exclusive, hi_exclusive) satisfies `pred`."""
    wlist = wire_ops.get(w)
    if not wlist:
        return True
    p = bisect_right(wlist, lo_exclusive)
    end = bisect_left(wlist, hi_exclusive)
    for k in range(p, end):
        idx = wlist[k]
        if idx in skip_indices:
            continue
        if not pred(ops[idx]):
            return False
    return True


def _contract_ancilla_phase_gadgets(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Eliminate ancilla-sandwiched Z-parity and X-parity phase gadgets in O(|ops| log |ops|)."""
    ops = circ.ops
    if not ops:
        return circ, False

    ext_wires = set(circ.inputs) | set(circ.outputs)
    wire_ops = _build_wire_ops_index(ops)
    pub_bits = _public_raw_bits(circ)
    used_bits_in_ops: Set[str] = set()
    for op in ops:
        if op.phase.bits:
            used_bits_in_ops.update(op.phase.bits)
        if op.phase.sign_bits:
            used_bits_in_ops.update(op.phase.sign_bits)
        if op.cond is not None and op.cond.bits:
            used_bits_in_ops.update(op.cond.bits)

    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    locked_ops: Set[int] = set()
    scalar = circ.scalar
    changed = False

    for a, idxs in wire_ops.items():
        if a in ext_wires or len(idxs) < 4:
            continue
        if any(i in locked_ops for i in idxs):
            continue
        prep = ops[idxs[0]]
        end_op = ops[idxs[-1]]
        if prep.cond is not None or not prep.phase.is_const():
            continue
        if prep.kind not in ("PZ", "PX"):
            continue
        if prep.phase.offset not in (0, 1):
            continue

        # Allowed closing ops: POST_Z, POST_X, DISCARD, or dead MZ/MX
        end_kind = end_op.kind
        if end_kind in ("POST_Z", "POST_X"):
            if not end_op.phase.is_const():
                continue
        elif end_kind == "DISCARD":
            pass
        elif end_kind in ("MZ", "MX"):
            if end_op.other in pub_bits or end_op.other in used_bits_in_ops:
                continue
        else:
            continue

        # Z-basis ancilla gadget: PZ(a, p_in) -> CX(q, a)+ -> Z(a, *)+ -> CX(r, a)+ -> END(a)
        # X-basis dual gadget:    PX(a, p_in) -> CX(a, q)+ -> X(a, *)+ -> CX(a, r)+ -> END(a)
        is_z_gadget = prep.kind == "PZ"
        mid_idxs = idxs[1:-1]
        comp_idxs: List[int] = []
        phase_idxs: List[int] = []
        uncomp_idxs: List[int] = []
        stage = 0  # 0=compute CX, 1=phase Z/X, 2=uncompute CX
        valid = True

        for idx in mid_idxs:
            op = ops[idx]
            if op.cond is not None or not op.phase.is_const():
                valid = False
                break
            is_cx_match = (
                op.kind == "CX" and (op.other == a if is_z_gadget else op.wire == a)
            )
            is_phase_match = op.kind == ("Z" if is_z_gadget else "X")
            if stage == 0:
                if is_cx_match:
                    comp_idxs.append(idx)
                elif is_phase_match and comp_idxs:
                    stage = 1
                    phase_idxs.append(idx)
                else:
                    valid = False
                    break
            elif stage == 1:
                if is_phase_match:
                    phase_idxs.append(idx)
                elif is_cx_match:
                    stage = 2
                    uncomp_idxs.append(idx)
                else:
                    valid = False
                    break
            else:  # stage == 2
                if is_cx_match:
                    uncomp_idxs.append(idx)
                else:
                    valid = False
                    break

        if not valid or stage != 2 or not comp_idxs or not phase_idxs or not uncomp_idxs:
            continue

        # Compute mod-2 parity sets for compute & uncompute
        comp_order: List[str] = []
        comp_par: Dict[str, int] = {}
        for idx in comp_idxs:
            q = ops[idx].wire if is_z_gadget else ops[idx].other
            if q not in comp_par:
                comp_order.append(q)
                comp_par[q] = 1
            else:
                comp_par[q] ^= 1
        uncomp_par: Dict[str, int] = {}
        for idx in uncomp_idxs:
            q = ops[idx].wire if is_z_gadget else ops[idx].other
            uncomp_par[q] = uncomp_par.get(q, 0) ^ 1

        s_comp = {q for q, v in comp_par.items() if v == 1}
        s_uncomp = {q for q, v in uncomp_par.items() if v == 1}
        if not s_comp or s_comp != s_uncomp:
            continue

        targets = [q for q in comp_order if q in s_comp]
        all_touched = sorted(set(comp_par.keys()) | set(uncomp_par.keys()))
        # Verify commutation on EVERY touched wire (including even-multiplicity wires)
        # between the first compute CX and last uncompute CX with ancilla a
        skip_set = set(idxs)
        first_all = comp_idxs[0]
        last_all = uncomp_idxs[-1]
        comm_ok = True
        for q in all_touched:
            if is_z_gadget:
                ok = _wire_ops_commute_in_range(
                    ops, wire_ops, q, first_all, last_all,
                    lambda g, w=q: _is_z_diag_on_wire(g, w),
                    skip_set,
                )
            else:
                ok = _wire_ops_commute_in_range(
                    ops, wire_ops, q, first_all, last_all,
                    lambda g, w=q: _is_x_diag_on_wire(g, w),
                    skip_set,
                )
            if not ok:
                comm_ok = False
                break
        if not comm_ok:
            continue

        # Compute exact scalar & effective angle
        theta = Fraction(0)
        for idx in phase_idxs:
            theta = (theta + ops[idx].phase.offset) % 2

        p_in = prep.phase.offset  # 0 or 1
        if p_in == 1:
            scalar = scalar.add_phase(theta)
            theta = (-theta) % 2

        if end_kind in ("POST_Z", "POST_X"):
            sc_end = _eval_1q_inner_symbolic(prep.kind, p_in, end_kind, end_op.phase.offset)
            scalar = scalar.mul(sc_end)

        # Build replacement ops at phase_idxs[0]
        rep: List[LMOp] = []
        if theta != 0:
            if len(targets) == 1:
                rep.append(LMOp("Z" if is_z_gadget else "X", targets[0], "", AffinePhase(theta), None))
            else:
                hub = targets[-1]
                others = targets[:-1]
                if is_z_gadget:
                    for q in others:
                        rep.append(LMOp("CX", q, hub))
                    rep.append(LMOp("Z", hub, "", AffinePhase(theta), None))
                    for q in reversed(others):
                        rep.append(LMOp("CX", q, hub))
                else:
                    for q in others:
                        rep.append(LMOp("CX", hub, q))
                    rep.append(LMOp("X", hub, "", AffinePhase(theta), None))
                    for q in reversed(others):
                        rep.append(LMOp("CX", hub, q))

        delete_indices.update(idxs)
        locked_ops.update(idxs)
        # Lock all ops on touched wires between first_all and last_all to prevent conflicting edits
        for q in all_touched:
            wlist = wire_ops[q]
            p0 = bisect_left(wlist, first_all)
            p1 = bisect_right(wlist, last_all)
            for k in range(p0, p1):
                locked_ops.add(wlist[k])

        insert_at[phase_idxs[0]] = rep
        changed = True
        _record_trace(
            trace,
            "g4_ancilla_phase_gadget_elim",
            {"ancilla": a, "basis": "Z" if is_z_gadget else "X", "targets": targets, "theta": str(theta)},
        )

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for i, op in enumerate(ops):
        if i in insert_at:
            new_ops.extend(insert_at[i])
        if i not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops, scalar=scalar), True


def _op_commutes_with_pauli_string(
    op: LMOp,
    tz: Set[str],
    tx: Set[str],
) -> bool:
    """Return True if op commutes with P = (tensor_{w in tz} Z_w) (tensor_{w in tx} X_w)."""
    k = op.kind
    w = op.wire
    if k == "Z":
        return w not in tx
    if k == "X":
        return w not in tz
    if k == "H":
        return (w not in tz) and (w not in tx)
    if k == "CZ":
        return (w not in tx) and (op.other not in tx)
    if k == "CX":
        return (w not in tx) and (op.other not in tz)
    # Any non-unitary op on a wire in tz|tx does not commute
    for ww in _op_wires(op):
        if ww in tz or ww in tx:
            return False
    return True


def _emit_pauli_phase_gadget(
    tz: Sequence[str],
    tx: Sequence[str],
    theta: Fraction,
) -> List[LMOp]:
    """Emit exact diag(1 on P=+1, exp(i*pi*theta) on P=-1) for P = Z_{tz} X_{tx}."""
    theta = theta % 2
    if theta == 0:
        return []
    all_w = list(tz) + list(tx)
    if not all_w:
        return []
    if len(all_w) == 1:
        if tz:
            return [LMOp("Z", tz[0], "", AffinePhase(theta), None)]
        return [LMOp("X", tx[0], "", AffinePhase(theta), None)]

    out: List[LMOp] = []
    for w in tx:
        out.append(LMOp("H", w))
    hub = all_w[-1]
    others = all_w[:-1]
    for w in others:
        out.append(LMOp("CX", w, hub))
    out.append(LMOp("Z", hub, "", AffinePhase(theta), None))
    for w in reversed(others):
        out.append(LMOp("CX", w, hub))
    for w in tx:
        out.append(LMOp("H", w))
    return out


def _contract_single_ancilla_lcu(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Collapse single-ancilla LCU blocks PZ/PX(a) -> ctrl-P(a, T) -> 1Q(a) -> POST_Z/X(a)."""
    ops = circ.ops
    if not ops:
        return circ, False

    ext_wires = set(circ.inputs) | set(circ.outputs)
    wire_ops = _build_wire_ops_index(ops)

    # Apply one clean contraction at a time (or batch disjoint non-renaming contractions)
    # Rank-1 projector contractions rename a wire, so we do one pass and return True on rename.
    for a, idxs in wire_ops.items():
        if a in ext_wires or len(idxs) < 3:
            continue
        prep = ops[idxs[0]]
        post = ops[idxs[-1]]
        if prep.kind not in _PREP_KINDS or post.kind not in _POST_KINDS:
            continue
        if prep.cond is not None or not prep.phase.is_const() or not post.phase.is_const():
            continue

        # Partition ops on `a` into: pre-1Q, 2Q interaction (plus commuting diagonal 1Q), post-1Q
        mid_idxs = idxs[1:-1]
        twoq_positions = [pos for pos, idx in enumerate(mid_idxs) if ops[idx].kind in _UNITARY_2Q_KINDS]
        if not twoq_positions:
            continue
        first_2q_pos = twoq_positions[0]
        last_2q_pos = twoq_positions[-1]

        pre_1q = mid_idxs[:first_2q_pos]
        inter = mid_idxs[first_2q_pos : last_2q_pos + 1]
        post_1q = mid_idxs[last_2q_pos + 1 :]

        # Check all ops on `a` are unconditional const-phase
        if any(ops[i].cond is not None or not ops[i].phase.is_const() for i in mid_idxs):
            continue
        if any(ops[i].kind not in _UNITARY_1Q_KINDS for i in pre_1q):
            continue
        if any(ops[i].kind not in _UNITARY_1Q_KINDS for i in post_1q):
            continue

        # Classify interaction: Z-control (CZ(a, q), CX(a, q), Z(a, *)) OR X-control (CX(q, a), X(a, *))
        is_z_ctrl = True
        is_x_ctrl = True
        for idx in inter:
            g = ops[idx]
            if g.kind == "CZ":
                is_x_ctrl = False
            elif g.kind == "CX":
                if g.wire == a:
                    is_x_ctrl = False
                else:
                    is_z_ctrl = False
            elif g.kind == "Z":
                is_x_ctrl = False
            elif g.kind == "X":
                is_z_ctrl = False
            else:
                is_z_ctrl = False
                is_x_ctrl = False
                break

        if not (is_z_ctrl or is_x_ctrl):
            continue

        # Collect target Pauli sets (each target must have a single axis, mod 2)
        tz_par: Dict[str, int] = {}
        tx_par: Dict[str, int] = {}
        tz_order: List[str] = []
        tx_order: List[str] = []
        extra_post_diag: List[LMOp] = []
        axis_conflict = False

        for idx in inter:
            g = ops[idx]
            if g.kind in ("Z", "X"):
                extra_post_diag.append(g)
                continue
            if is_z_ctrl:
                if g.kind == "CZ":
                    q = g.other if g.wire == a else g.wire
                    if q in tx_par:
                        axis_conflict = True
                        break
                    if q not in tz_par:
                        tz_order.append(q)
                        tz_par[q] = 1
                    else:
                        tz_par[q] ^= 1
                else:  # CX(a, q)
                    q = g.other
                    if q in tz_par:
                        axis_conflict = True
                        break
                    if q not in tx_par:
                        tx_order.append(q)
                        tx_par[q] = 1
                    else:
                        tx_par[q] ^= 1
            else:  # X-control: CX(q, a) -> acts as Z_q controlled on |-> of a
                q = g.wire
                if q not in tz_par:
                    tz_order.append(q)
                    tz_par[q] = 1
                else:
                    tz_par[q] ^= 1

        if axis_conflict:
            continue

        tz_list = [q for q in tz_order if tz_par[q] == 1]
        tx_list = [q for q in tx_order if tx_par[q] == 1]
        tz_set = set(tz_list)
        tx_set = set(tx_list)
        all_targets = tz_list + tx_list
        if not all_targets:
            # All 2Q ops canceled mod 2! Let closed-component pass handle after verifying commutation
            continue

        # Verify commutation of intervening ops on EVERY touched wire (including even-multiplicity wires)
        # between first and last 2Q op on ancilla a
        all_tz_touched = set(tz_par.keys())
        all_tx_touched = set(tx_par.keys())
        all_touched = sorted(all_tz_touched | all_tx_touched)
        first_2q_idx = inter[0]
        last_2q_idx = inter[-1]
        skip_set = set(idxs)
        comm_ok = True
        for q in all_touched:
            if not _wire_ops_commute_in_range(
                ops, wire_ops, q, first_2q_idx, last_2q_idx,
                lambda g, z=all_tz_touched, x=all_tx_touched: _op_commutes_with_pauli_string(g, z, x),
                skip_set,
            ):
                comm_ok = False
                break
        if not comm_ok:
            continue

        # Compute exact pre-interaction state |psi_in> = [v0, v1] and post-interaction bra <bra_out| = [w0, w1]
        v0, v1 = _prep_vec(prep.kind, prep.phase.offset)
        for idx in pre_1q:
            v0, v1 = _apply_1q_vec(ops[idx], v0, v1)

        # Post-1Q bra: apply extra_post_diag then post_1q then post_bra
        # Remember bra_out = <post| U_post ... U_diag = (U_diag^T ... <post|^T)^T
        # Compute via columns: apply post_ops to |0> and |1>, then contract with <post|!
        post_chain = extra_post_diag + [ops[i] for i in post_1q]
        b0, b1 = _post_bra(post.kind, post.phase.offset)
        p00, p10 = 1.0 + 0.0j, 0.0 + 0.0j
        p01, p11 = 0.0 + 0.0j, 1.0 + 0.0j
        for g in post_chain:
            p00, p10 = _apply_1q_vec(g, p00, p10)
            p01, p11 = _apply_1q_vec(g, p01, p11)
        w0 = b0 * p00 + b1 * p10
        w1 = b0 * p01 + b1 * p11

        if not is_z_ctrl:
            # Transform into X-basis {|+>, |->} of ancilla a via H
            v0, v1 = _INV_SQRT2 * (v0 + v1), _INV_SQRT2 * (v0 - v1)
            w0, w1 = _INV_SQRT2 * (w0 + w1), _INV_SQRT2 * (w0 - w1)

        # Induced operator on targets: M = c0 * I + c1 * P
        c0 = w0 * v0
        c1 = w1 * v1
        lam_plus = c0 + c1   # eigenvalue on P = +1
        lam_minus = c0 - c1  # eigenvalue on P = -1
        m_plus = abs(lam_plus)
        m_minus = abs(lam_minus)

        # Case 0: Identically zero map
        if m_plus <= 1e-13 and m_minus <= 1e-13:
            new_ops = [op for i, op in enumerate(ops) if i not in skip_set]
            _record_trace(trace, "g4_lcu_zero_collapse", a)
            return _rebuild_circuit(circ, new_ops, scalar=LinearMapScalar(is_zero=True)), True

        # Case 1: Scalar * Identity
        if abs(c1) <= 1e-13:
            sc = _complex_to_lm_scalar(c0)
            new_ops = [op for i, op in enumerate(ops) if i not in skip_set]
            _record_trace(trace, "g4_lcu_identity_collapse", {"ancilla": a, "scalar": repr(sc)})
            return _rebuild_circuit(circ, new_ops, scalar=circ.scalar.mul(sc)), True

        # Case 2: Scalar * Pauli P
        if abs(c0) <= 1e-13:
            sc = _complex_to_lm_scalar(c1)
            rep = [LMOp("Z", q, "", _PI_PHASE, None) for q in tz_list] + [
                LMOp("X", q, "", _PI_PHASE, None) for q in tx_list
            ]
            new_ops: List[LMOp] = []
            for i, op in enumerate(ops):
                if i == first_2q_idx:
                    new_ops.extend(rep)
                if i not in skip_set:
                    new_ops.append(op)
            _record_trace(trace, "g4_lcu_pauli_collapse", {"ancilla": a, "tz": tz_list, "tx": tx_list})
            return _rebuild_circuit(circ, new_ops, scalar=circ.scalar.mul(sc)), True

        # Case 3: Proportional to unitary phase gadget (|lam_plus| == |lam_minus|)
        # Guard against 2Q regression: for |T| <= 2, 2*(|T|-1) <= |T| (0 regression);
        # for |T| >= 3, only fire when theta is Pauli (0 or 1), which emits 0 2Q gates.
        if abs(m_plus - m_minus) <= 1e-11 * max(1.0, m_plus, m_minus):
            ratio = lam_minus / lam_plus
            theta_rad = math.atan2(ratio.imag, ratio.real)
            theta = snap_angle_to_fraction(theta_rad, max_denom=10000, tol=1e-10) % 2
            if abs(ratio - _exp_i_pi(theta)) <= 1e-10 and (len(all_targets) <= 2 or theta in (0, 1)):
                sc = _complex_to_lm_scalar(lam_plus)
                rep = _emit_pauli_phase_gadget(tz_list, tx_list, theta)
                new_ops = []
                for i, op in enumerate(ops):
                    if i == first_2q_idx:
                        new_ops.extend(rep)
                    if i not in skip_set:
                        new_ops.append(op)
                _record_trace(
                    trace,
                    "g4_lcu_unitary_gadget_collapse",
                    {"ancilla": a, "tz": tz_list, "tx": tx_list, "theta": str(theta), "scalar": repr(sc)},
                )
                return _rebuild_circuit(circ, new_ops, scalar=circ.scalar.mul(sc)), True

        # Case 4: Rank-1 projector on 1 target (eliminates ancilla + 2Q gate, splits wire for COPY!)
        if len(all_targets) == 1 and (m_minus <= 1e-13 or m_plus <= 1e-13):
            q = all_targets[0]
            alloc = _NameAllocator(circ)
            q_new = alloc.fresh_wire(f"{q}_p")
            is_z_axis = bool(tz_list)
            if m_minus <= 1e-13:
                # Project onto +1 eigenspace (|0><0| or |+><+|) with scalar lam_plus
                sc = _complex_to_lm_scalar(lam_plus)
                eig_ph = _ZERO_PHASE
            else:
                # Project onto -1 eigenspace (|1><1| or |-><-|) with scalar lam_minus
                sc = _complex_to_lm_scalar(lam_minus)
                eig_ph = _PI_PHASE
            post_k = "POST_Z" if is_z_axis else "POST_X"
            prep_k = "PZ" if is_z_axis else "PX"

            new_ops = []
            for i, op in enumerate(ops):
                if i == first_2q_idx:
                    new_ops.append(LMOp(post_k, q, "", eig_ph, None))
                    new_ops.append(LMOp(prep_k, q_new, "", eig_ph, None))
                if i in skip_set:
                    continue
                if i > first_2q_idx:
                    w0 = q_new if op.wire == q else op.wire
                    w1 = (
                        q_new
                        if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == q)
                        else op.other
                    )
                    new_ops.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                else:
                    new_ops.append(op)
            new_outputs = tuple(q_new if w == q else w for w in circ.outputs)
            _record_trace(
                trace,
                "g4_lcu_projector_collapse",
                {"ancilla": a, "target": q, "new_wire": q_new, "post_kind": post_k},
            )
            return _rebuild_circuit(circ, new_ops, outputs=new_outputs, scalar=circ.scalar.mul(sc)), True

    return circ, False


# ---------------------------------------------------------------------------
# G4 Sub-pass 4.4: Boolean-Spider Wire-Bend, MBQC, Teleport & Magic-State Collapse
# ---------------------------------------------------------------------------

def _rename_wire_after(
    ops: Sequence[LMOp],
    outputs: Tuple[str, ...],
    start_exclusive: int,
    old_w: str,
    new_w: str,
) -> Tuple[List[LMOp], Tuple[str, ...]]:
    out_ops: List[LMOp] = []
    for i, op in enumerate(ops):
        if i > start_exclusive:
            w0 = new_w if op.wire == old_w else op.wire
            w1 = (
                new_w
                if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == old_w)
                else op.other
            )
            if w0 != op.wire or w1 != op.other:
                out_ops.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                continue
        out_ops.append(op)
    new_outputs = tuple(new_w if w == old_w else w for w in outputs)
    return out_ops, new_outputs


def _try_cancel_private_pauli_bits(
    ops: Sequence[LMOp],
    start_idx: int,
    init_z: Dict[str, FrozenSet[str]],
    init_x: Dict[str, FrozenSet[str]],
    target_bits: FrozenSet[str],
    pub_bits: Set[str],
    classical_map: Dict[str, AffineBit],
) -> Optional[List[LMOp]]:
    """Push spawned Pauli frames carrying `target_bits` forward from `start_idx` in CPTP.

    Returns the rewritten suffix `new_ops` (length == len(ops)) if EVERY occurrence of every bit
    in `target_bits` completely cancels from all frames, all ops, and `classical_map`.
    Otherwise returns None.
    """
    if target_bits & pub_bits:
        return None
    for ab in classical_map.values():
        if ab.bits & target_bits:
            return None

    # Per-wire XOR bitsets restricted to `target_bits`
    zf: Dict[str, Set[str]] = {w: set(bs) for w, bs in init_z.items() if bs}
    xf: Dict[str, Set[str]] = {w: set(bs) for w, bs in init_x.items() if bs}
    # Classical bit substitution table for flipped private downstream measurements: b2 -> target_bits XOR mask
    bit_subst: Dict[str, Set[str]] = {}

    def _subst_fset(fs: FrozenSet[str]) -> FrozenSet[str]:
        if not fs or not bit_subst:
            return fs
        acc: Set[str] = set()
        for b in fs:
            if b in bit_subst:
                acc.symmetric_difference_update(bit_subst[b])
            if b in acc:
                acc.remove(b)
            else:
                acc.add(b)
        return frozenset(acc)

    def _subst_phase(ph: AffinePhase) -> AffinePhase:
        if not bit_subst or (not ph.bits and not ph.sign_bits):
            return ph
        nb = _subst_fset(ph.bits)
        nsb = _subst_fset(ph.sign_bits)
        if nb == ph.bits and nsb == ph.sign_bits:
            return ph
        return AffinePhase(ph.offset, nb, nsb)

    new_ops: List[LMOp] = list(ops[:start_idx])
    for i in range(start_idx, len(ops)):
        op = ops[i]
        # Apply any downstream measurement bit flip substitutions first
        ph = _subst_phase(op.phase)
        cond = op.cond
        if cond is not None and cond.bits and bit_subst:
            ncb = _subst_fset(cond.bits)
            if ncb != cond.bits:
                cond = AffineBit(cond.const, ncb)

        # Cannot eliminate target_bits if referenced in any non-Pauli cond
        if cond is not None and (cond.bits & target_bits):
            return None

        k = op.kind
        w = op.wire

        if k in ("PZ", "PX"):
            if (ph.bits & target_bits) or (ph.sign_bits & target_bits):
                return None
            new_ops.append(LMOp(k, w, op.other, ph, cond))
            continue

        if k == "DISCARD":
            zf.pop(w, None)
            xf.pop(w, None)
            new_ops.append(op)
            continue

        if k in ("POST_Z", "POST_X"):
            if zf.get(w) or xf.get(w) or (ph.bits & target_bits) or (ph.sign_bits & target_bits):
                return None
            new_ops.append(LMOp(k, w, "", ph, None))
            continue

        if k == "RESET_Z" or k == "RESET_X":
            zf.pop(w, None)
            xf.pop(w, None)
            new_ops.append(op)
            continue

        if k == "MZ":
            zf.pop(w, None)
            xw = xf.pop(w, None)
            if xw:
                b2 = op.other
                if b2 in pub_bits:
                    return None
                bit_subst[b2] = set(xw)
            new_ops.append(op)
            continue

        if k == "MX":
            xf.pop(w, None)
            zw = zf.pop(w, None)
            if zw:
                b2 = op.other
                if b2 in pub_bits:
                    return None
                bit_subst[b2] = set(zw)
            new_ops.append(op)
            continue

        if k == "H":
            if cond is not None:
                if zf.get(w) or xf.get(w):
                    return None
                new_ops.append(LMOp(k, w, "", ph, cond))
                continue
            zw = zf.pop(w, None)
            xw = xf.pop(w, None)
            if xw:
                zf[w] = xw
            if zw:
                xf[w] = zw
            new_ops.append(op)
            continue

        if k == "CX":
            c, t = op.wire, op.other
            if cond is not None:
                if xf.get(c) or zf.get(t):
                    return None
                new_ops.append(LMOp(k, c, t, ph, cond))
                continue
            xc = xf.get(c)
            if xc:
                xt = xf.setdefault(t, set())
                xt.symmetric_difference_update(xc)
                if not xt:
                    xf.pop(t, None)
            zt = zf.get(t)
            if zt:
                zc = zf.setdefault(c, set())
                zc.symmetric_difference_update(zt)
                if not zc:
                    zf.pop(c, None)
            new_ops.append(op)
            continue

        if k == "CZ":
            a, b = op.wire, op.other
            if cond is not None:
                if xf.get(a) or xf.get(b):
                    return None
                new_ops.append(LMOp(k, a, b, ph, cond))
                continue
            xa = xf.get(a)
            xb = xf.get(b)
            if xa:
                zb = zf.setdefault(b, set())
                zb.symmetric_difference_update(xa)
                if not zb:
                    zf.pop(b, None)
            if xb:
                za = zf.setdefault(a, set())
                za.symmetric_difference_update(xb)
                if not za:
                    zf.pop(a, None)
            new_ops.append(op)
            continue

        if k == "Z":
            if cond is not None:
                if xf.get(w) or (ph.bits & target_bits) or (ph.sign_bits & target_bits):
                    return None
                new_ops.append(LMOp(k, w, "", ph, cond))
                continue
            xw = xf.get(w)
            cur_off = ph.offset
            cur_bits = set(ph.bits)
            cur_sbits = set(ph.sign_bits)
            if xw:
                # Push X^{xw} past Z(off, bits, sign_bits)
                if cur_off in (0, 1) and not cur_sbits:
                    # Pauli Z commutes with X up to classical global phase
                    pass
                elif cur_off in (Fraction(1, 2), Fraction(3, 2)) and not cur_sbits:
                    # Z(+-1/2) X^b = (+-i)^b X^b Z(+-1/2) Z^b
                    zw = zf.setdefault(w, set())
                    zw.symmetric_difference_update(xw)
                    if not zw:
                        zf.pop(w, None)
                else:
                    # Non-Clifford Z: X^b toggles sign_bits by b!
                    cur_sbits.symmetric_difference_update(xw)
                    if cur_sbits & target_bits:
                        # Would leave a target_bit stuck in sign_bits -> abort!
                        return None
            # Check no remaining target_bits in sign_bits
            if cur_sbits & target_bits:
                return None
            # Push Z^{zw} past Z(...) -> XOR into cur_bits, canceling any shared target_bits!
            zw = zf.get(w)
            if zw:
                shared = zw & cur_bits
                if shared:
                    cur_bits.difference_update(shared)
                    zw.difference_update(shared)
                    if not zw:
                        zf.pop(w, None)
            if cur_bits & target_bits:
                return None
            new_ph = AffinePhase(cur_off, frozenset(cur_bits), frozenset(cur_sbits))
            if not new_ph.is_zero():
                new_ops.append(LMOp("Z", w, "", new_ph, None))
            continue

        if k == "X":
            if cond is not None:
                if zf.get(w) or (ph.bits & target_bits) or (ph.sign_bits & target_bits):
                    return None
                new_ops.append(LMOp(k, w, "", ph, cond))
                continue
            zw = zf.get(w)
            cur_off = ph.offset
            cur_bits = set(ph.bits)
            cur_sbits = set(ph.sign_bits)
            if zw:
                if cur_off in (0, 1) and not cur_sbits:
                    pass
                elif cur_off in (Fraction(1, 2), Fraction(3, 2)) and not cur_sbits:
                    xw = xf.setdefault(w, set())
                    xw.symmetric_difference_update(zw)
                    if not xw:
                        xf.pop(w, None)
                else:
                    cur_sbits.symmetric_difference_update(zw)
                    if cur_sbits & target_bits:
                        return None
            if cur_sbits & target_bits:
                return None
            xw = xf.get(w)
            if xw:
                shared = xw & cur_bits
                if shared:
                    cur_bits.difference_update(shared)
                    xw.difference_update(shared)
                    if not xw:
                        xf.pop(w, None)
            if cur_bits & target_bits:
                return None
            new_ph = AffinePhase(cur_off, frozenset(cur_bits), frozenset(cur_sbits))
            if not new_ph.is_zero():
                new_ops.append(LMOp("X", w, "", new_ph, None))
            continue

        return None

    # Must have ZERO pending frames left on any live wire
    if zf or xf:
        return None
    return new_ops


def _collapse_postselect_wire_bends(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Collapse post-selected wire-bends WB-1, WB-2, WB-3 and post-selected Bell teleportation."""
    ops = list(circ.ops)
    outputs = circ.outputs
    scalar = circ.scalar
    overall_changed = False

    while True:
        wire_ops = _build_wire_ops_index(ops)
        ext_in = set(circ.inputs)
        fired = False

        for b, b_idxs in wire_ops.items():
            if b in ext_in or len(b_idxs) < 2:
                continue
            prep_b = ops[b_idxs[0]]
            if prep_b.kind not in ("PX", "PZ") or prep_b.cond is not None or not prep_b.phase.is_const():
                continue
            g2_idx = b_idxs[1]
            g2 = ops[g2_idx]
            if g2.cond is not None or g2.kind not in ("CZ", "CX"):
                continue

            # Determine partner wire `a`
            a = g2.other if g2.wire == b else g2.wire
            if a == b:
                continue
            a_idxs = wire_ops[a]
            pos_a = bisect_left(a_idxs, g2_idx)
            if pos_a >= len(a_idxs) or a_idxs[pos_a] != g2_idx:
                continue
            tail_a = a_idxs[pos_a + 1 :]
            if not tail_a:
                continue
            end_a = ops[tail_a[-1]]
            mid_a = tail_a[:-1]

            # WB-1: PX(b, beta); CZ(a, b); [Z(a, alpha)*]; POST_X(a, m)
            if (
                prep_b.kind == "PX"
                and g2.kind == "CZ"
                and end_a.kind == "POST_X"
                and end_a.phase.is_const()
                and all(ops[i].kind == "Z" and ops[i].cond is None and ops[i].phase.is_const() for i in mid_a)
            ):
                alpha = Fraction(0)
                for i in mid_a:
                    alpha = (alpha + ops[i].phase.offset) % 2
                beta = prep_b.phase.offset
                m = end_a.phase.offset
                rep: List[LMOp] = []
                p1 = (alpha + m) % 2
                if p1 != 0:
                    rep.append(LMOp("Z", a, "", AffinePhase(p1), None))
                rep.append(LMOp("H", a))
                if beta != 0:
                    rep.append(LMOp("Z", a, "", AffinePhase(beta), None))
                del_set = {b_idxs[0], g2_idx, *tail_a}
                rebuilt: List[LMOp] = []
                for i, op in enumerate(ops):
                    if i == g2_idx:
                        rebuilt.extend(rep)
                    if i in del_set:
                        continue
                    if i > g2_idx:
                        w0 = a if op.wire == b else op.wire
                        w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == b) else op.other
                        rebuilt.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                    else:
                        rebuilt.append(op)
                ops = rebuilt
                outputs = tuple(a if w == b else w for w in outputs)
                scalar = scalar.mul_power2(-1)
                _record_trace(trace, "g4_post_wire_bend_wb1", {"from": a, "to": b})
                fired = True
                overall_changed = True
                break

            # WB-2: PZ(b, beta); CX(a, b); [Z(a, alpha)*]; POST_X(a, m)
            if (
                prep_b.kind == "PZ"
                and g2.kind == "CX"
                and g2.wire == a
                and g2.other == b
                and end_a.kind == "POST_X"
                and end_a.phase.is_const()
                and all(ops[i].kind == "Z" and ops[i].cond is None and ops[i].phase.is_const() for i in mid_a)
            ):
                alpha = Fraction(0)
                for i in mid_a:
                    alpha = (alpha + ops[i].phase.offset) % 2
                beta = prep_b.phase.offset
                m = end_a.phase.offset
                rep = []
                p1 = (alpha + m) % 2
                if p1 != 0:
                    rep.append(LMOp("Z", a, "", AffinePhase(p1), None))
                if beta != 0:
                    rep.append(LMOp("X", a, "", AffinePhase(beta), None))
                del_set = {b_idxs[0], g2_idx, *tail_a}
                rebuilt = []
                for i, op in enumerate(ops):
                    if i == g2_idx:
                        rebuilt.extend(rep)
                    if i in del_set:
                        continue
                    if i > g2_idx:
                        w0 = a if op.wire == b else op.wire
                        w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == b) else op.other
                        rebuilt.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                    else:
                        rebuilt.append(op)
                ops = rebuilt
                outputs = tuple(a if w == b else w for w in outputs)
                scalar = scalar.mul_power2(-1)
                _record_trace(trace, "g4_post_wire_bend_wb2", {"from": a, "to": b})
                fired = True
                overall_changed = True
                break

            # WB-3: PX(b, beta); CX(b, a); [X(a, alpha)*]; POST_Z(a, m)
            if (
                prep_b.kind == "PX"
                and g2.kind == "CX"
                and g2.wire == b
                and g2.other == a
                and end_a.kind == "POST_Z"
                and end_a.phase.is_const()
                and all(ops[i].kind == "X" and ops[i].cond is None and ops[i].phase.is_const() for i in mid_a)
            ):
                alpha = Fraction(0)
                for i in mid_a:
                    alpha = (alpha + ops[i].phase.offset) % 2
                beta = prep_b.phase.offset
                m = end_a.phase.offset
                rep = []
                p1 = (alpha + m) % 2
                if p1 != 0:
                    rep.append(LMOp("X", a, "", AffinePhase(p1), None))
                if beta != 0:
                    rep.append(LMOp("Z", a, "", AffinePhase(beta), None))
                del_set = {b_idxs[0], g2_idx, *tail_a}
                rebuilt = []
                for i, op in enumerate(ops):
                    if i == g2_idx:
                        rebuilt.extend(rep)
                    if i in del_set:
                        continue
                    if i > g2_idx:
                        w0 = a if op.wire == b else op.wire
                        w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == b) else op.other
                        rebuilt.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                    else:
                        rebuilt.append(op)
                ops = rebuilt
                outputs = tuple(a if w == b else w for w in outputs)
                scalar = scalar.mul_power2(-1)
                _record_trace(trace, "g4_post_wire_bend_wb3", {"from": a, "to": b})
                fired = True
                overall_changed = True
                break

        if fired:
            continue

        # Post-selected Bell teleportation:
        # PX(e0, 0); PZ(e1, 0); CX(e0, e1); CX(a, e0); POST_X(a, m1); POST_Z(e0, m2)
        for e0, e0_idxs in wire_ops.items():
            if e0 in ext_in or len(e0_idxs) != 4:
                continue
            op0, op1, op2, op3 = (ops[i] for i in e0_idxs)
            if not (
                op0.kind == "PX" and op0.cond is None and op0.phase.is_zero()
                and op1.kind == "CX" and op1.cond is None and op1.wire == e0
                and op2.kind == "CX" and op2.cond is None and op2.other == e0
                and op3.kind == "POST_Z" and op3.phase.is_const()
            ):
                continue
            e1 = op1.other
            a = op2.wire
            if e1 == a or e1 in ext_in:
                continue
            e1_idxs = wire_ops[e1]
            if len(e1_idxs) < 2 or e1_idxs[1] != e0_idxs[1]:
                continue
            if not (ops[e1_idxs[0]].kind == "PZ" and ops[e1_idxs[0]].cond is None and ops[e1_idxs[0]].phase.is_zero()):
                continue
            a_idxs = wire_ops[a]
            pa = bisect_left(a_idxs, e0_idxs[2])
            if pa + 1 >= len(a_idxs):
                continue
            tail_a = a_idxs[pa + 1 :]
            end_a = ops[tail_a[-1]]
            mid_a = tail_a[:-1]
            if not (
                end_a.kind == "POST_X" and end_a.phase.is_const()
                and all(ops[i].kind == "Z" and ops[i].cond is None and ops[i].phase.is_const() for i in mid_a)
            ):
                continue
            # Ensure e1 is not touched between CX(e0, e1) and CX(a, e0)
            if len(e1_idxs) > 2 and e1_idxs[2] < e0_idxs[2]:
                continue

            alpha = Fraction(0)
            for i in mid_a:
                alpha = (alpha + ops[i].phase.offset) % 2
            m1 = (alpha + end_a.phase.offset) % 2
            m2 = op3.phase.offset
            # Exact Bell teleportation output: Z(m1) then X(m2), scalar 1/2
            rep = []
            if m1 != 0:
                rep.append(LMOp("Z", a, "", AffinePhase(m1), None))
            if m2 != 0:
                rep.append(LMOp("X", a, "", AffinePhase(m2), None))
            anchor = e0_idxs[2]  # CX(a, e0)
            del_set = {*e0_idxs, e1_idxs[0], *tail_a}
            rebuilt = []
            for i, op in enumerate(ops):
                if i == anchor:
                    rebuilt.extend(rep)
                if i in del_set:
                    continue
                if i > anchor:
                    w0 = a if op.wire == e1 else op.wire
                    w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == e1) else op.other
                    rebuilt.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                else:
                    rebuilt.append(op)
            ops = rebuilt
            outputs = tuple(a if w == e1 else w for w in outputs)
            scalar = scalar.mul_power2(-2)
            _record_trace(trace, "g4_post_bell_teleport", {"from": a, "to": e1})
            fired = True
            overall_changed = True
            break

        if not fired:
            break

    if not overall_changed:
        return circ, False
    return _rebuild_circuit(circ, ops, outputs=outputs, scalar=scalar), True


def _collapse_cptp_teleport_and_mbqc(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Collapse CPTP 1D/2D MBQC wire-bends, Bell teleportation, Bell-bridge CNOT, and magic-state injection."""
    if not any(op.kind in _MEAS_KINDS for op in circ.ops):
        return circ, False

    ops = list(circ.ops)
    outputs = circ.outputs
    pub_bits = _public_raw_bits(circ)
    ext_in = set(circ.inputs)
    overall_changed = False

    # Build helper to check for H+MZ == MX
    def _is_mx_tail(tail_idxs: Sequence[int]) -> Optional[Tuple[Fraction, str, FrozenSet[str], FrozenSet[str], int]]:
        """Match [Z(a, *)*] -> MX(a, m) OR [Z(a, *)*] -> H(a) -> MZ(a, m).
        Returns (offset, bit_name, phase_bits, sign_bits, end_idx) or None.
        """
        if not tail_idxs:
            return None
        last = ops[tail_idxs[-1]]
        if last.kind == "MX":
            mid = tail_idxs[:-1]
            bit_name = last.other
        elif last.kind == "MZ" and len(tail_idxs) >= 2 and ops[tail_idxs[-2]].kind == "H" and ops[tail_idxs[-2]].cond is None:
            mid = tail_idxs[:-2]
            bit_name = last.other
        else:
            return None
        if bit_name in pub_bits:
            return None
        acc_ph = AffinePhase(Fraction(0))
        for i in mid:
            g = ops[i]
            if g.kind != "Z" or g.cond is not None or not acc_ph.can_add(g.phase):
                return None
            acc_ph = acc_ph + g.phase
        return (acc_ph.offset, bit_name, acc_ph.bits, acc_ph.sign_bits, tail_idxs[-1])

    def _is_mz_x_tail(tail_idxs: Sequence[int]) -> Optional[Tuple[AffinePhase, str]]:
        """Match [X(a, *)*] -> MZ(a, m)."""
        if not tail_idxs:
            return None
        last = ops[tail_idxs[-1]]
        if last.kind != "MZ" or last.other in pub_bits:
            return None
        acc_ph = AffinePhase(Fraction(0))
        for i in tail_idxs[:-1]:
            g = ops[i]
            if g.kind != "X" or g.cond is not None or not acc_ph.can_add(g.phase):
                return None
            acc_ph = acc_ph + g.phase
        return acc_ph, last.other

    max_iters = len(ops) + 16
    for _ in range(max_iters):
        wire_ops = _build_wire_ops_index(ops)
        fired = False

        # (A) CPTP Magic-State Injection:
        # PX(m, theta); CX(d, m); MZ(m, b) where b is private and only consumed by cond(b): Z(d, 2*theta)
        bit_consumers: Dict[str, List[int]] = {}
        for i, op in enumerate(ops):
            for b in op.phase.bits:
                bit_consumers.setdefault(b, []).append(i)
            for b in op.phase.sign_bits:
                bit_consumers.setdefault(b, []).append(i)
            if op.cond is not None:
                for b in op.cond.bits:
                    bit_consumers.setdefault(b, []).append(i)

        for m_w, m_idxs in wire_ops.items():
            if m_w in ext_in or len(m_idxs) != 3:
                continue
            p_op, cx_op, mz_op = ops[m_idxs[0]], ops[m_idxs[1]], ops[m_idxs[2]]
            if not (
                p_op.kind == "PX" and p_op.cond is None and p_op.phase.is_const()
                and cx_op.kind == "CX" and cx_op.cond is None and cx_op.other == m_w
                and mz_op.kind == "MZ"
            ):
                continue
            b_name = mz_op.other
            if b_name in pub_bits:
                continue
            cons = bit_consumers.get(b_name, [])
            if len(cons) != 1:
                continue
            c_idx = cons[0]
            c_op = ops[c_idx]
            d_w = cx_op.wire
            theta = p_op.phase.offset % 2
            two_theta = (2 * theta) % 2
            if not (
                c_op.kind == "Z"
                and c_op.wire == d_w
                and c_op.cond == AffineBit(0, frozenset({b_name}))
                and c_op.phase.is_const()
                and c_op.phase.offset == two_theta
            ):
                continue
            # Check d_w only sees Z-diagonal ops between cx_op and c_op
            if not _wire_ops_commute_in_range(
                ops, wire_ops, d_w, m_idxs[1], c_idx,
                lambda g, dw=d_w: _is_z_diag_on_wire(g, dw),
                set(m_idxs) | {c_idx},
            ):
                continue
            del_set = {*m_idxs, c_idx}
            rebuilt: List[LMOp] = []
            for i, op in enumerate(ops):
                if i == m_idxs[1]:
                    if theta != 0:
                        rebuilt.append(LMOp("Z", d_w, "", AffinePhase(theta), None))
                if i not in del_set:
                    rebuilt.append(op)
            ops = rebuilt
            _record_trace(trace, "g4_cptp_magic_state_injection_collapse", {"ancilla": m_w, "wire": d_w, "theta": str(theta)})
            fired = True
            overall_changed = True
            break

        if fired:
            continue

        # (B) CPTP Wire-Bend WB-1 (MBQC CZ step), WB-2 (CX->MX), WB-3 (CX->MZ)
        bit_def = {op.other: idx for idx, op in enumerate(ops) if op.kind in ("MZ", "MX")}
        for b, b_idxs in wire_ops.items():
            if b in ext_in or len(b_idxs) < 2:
                continue
            prep_b = ops[b_idxs[0]]
            if prep_b.kind not in ("PX", "PZ") or prep_b.cond is not None or not prep_b.phase.is_const():
                continue
            g2_idx = b_idxs[1]
            g2 = ops[g2_idx]
            if g2.cond is not None or g2.kind not in ("CZ", "CX"):
                continue
            a = g2.other if g2.wire == b else g2.wire
            if a == b:
                continue
            a_idxs = wire_ops[a]
            pa = bisect_left(a_idxs, g2_idx)
            if pa >= len(a_idxs) or a_idxs[pa] != g2_idx:
                continue
            tail_a = a_idxs[pa + 1 :]

            # WB-1 CPTP: PX(b, beta); CZ(a, b); [Z(a, alpha)]; MX(a, m)
            if prep_b.kind == "PX" and g2.kind == "CZ":
                mx_info = _is_mx_tail(tail_a)
                if mx_info is not None:
                    alpha_off, m_bit, alpha_bits, alpha_sbits, _ = mx_info
                    beta = prep_b.phase.offset
                    alpha_ph = AffinePhase(alpha_off, alpha_bits, alpha_sbits)
                    if not all(bit_def.get(bt, 1 << 30) < g2_idx for bt in (alpha_ph.bits | alpha_ph.sign_bits)):
                        continue
                    # Replace with Z(a, alpha); H(a); [X(a, m) in frame]; Z(a, beta), rename b -> a
                    del_set = {b_idxs[0], g2_idx, *tail_a}
                    pre_emit: List[LMOp] = []
                    if not alpha_ph.is_zero():
                        pre_emit.append(LMOp("Z", a, "", alpha_ph, None))
                    pre_emit.append(LMOp("H", a))

                    cand_ops: List[LMOp] = []
                    split_pos = -1
                    for i, op in enumerate(ops):
                        if i == g2_idx:
                            cand_ops.extend(pre_emit)
                            split_pos = len(cand_ops)
                            if beta != 0:
                                cand_ops.append(LMOp("Z", a, "", AffinePhase(beta), None))
                        if i in del_set:
                            continue
                        if i > g2_idx:
                            w0 = a if op.wire == b else op.wire
                            w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == b) else op.other
                            cand_ops.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                        else:
                            cand_ops.append(op)
                    res_ops = _try_cancel_private_pauli_bits(
                        cand_ops,
                        split_pos,
                        init_z={},
                        init_x={a: frozenset({m_bit})},
                        target_bits=frozenset({m_bit}),
                        pub_bits=pub_bits,
                        classical_map=circ.classical_map,
                    )
                    if res_ops is not None:
                        ops = res_ops
                        outputs = tuple(a if w == b else w for w in outputs)
                        _record_trace(trace, "g4_cptp_mbqc_wire_bend_wb1", {"from": a, "to": b, "bit": m_bit})
                        fired = True
                        overall_changed = True
                        break

            # WB-2 CPTP: PZ(b, beta); CX(a, b); [Z(a, alpha)]; MX(a, m)
            if prep_b.kind == "PZ" and g2.kind == "CX" and g2.wire == a and g2.other == b:
                mx_info = _is_mx_tail(tail_a)
                if mx_info is not None:
                    alpha_off, m_bit, alpha_bits, alpha_sbits, _ = mx_info
                    beta = prep_b.phase.offset
                    alpha_ph = AffinePhase(alpha_off, alpha_bits, alpha_sbits)
                    if not all(bit_def.get(bt, 1 << 30) < g2_idx for bt in (alpha_ph.bits | alpha_ph.sign_bits)):
                        continue
                    del_set = {b_idxs[0], g2_idx, *tail_a}
                    cand_ops = []
                    split_pos = -1
                    for i, op in enumerate(ops):
                        if i == g2_idx:
                            if not alpha_ph.is_zero():
                                cand_ops.append(LMOp("Z", a, "", alpha_ph, None))
                            split_pos = len(cand_ops)
                            if beta != 0:
                                cand_ops.append(LMOp("X", a, "", AffinePhase(beta), None))
                        if i in del_set:
                            continue
                        if i > g2_idx:
                            w0 = a if op.wire == b else op.wire
                            w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == b) else op.other
                            cand_ops.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                        else:
                            cand_ops.append(op)
                    res_ops = _try_cancel_private_pauli_bits(
                        cand_ops,
                        split_pos,
                        init_z={a: frozenset({m_bit})},
                        init_x={},
                        target_bits=frozenset({m_bit}),
                        pub_bits=pub_bits,
                        classical_map=circ.classical_map,
                    )
                    if res_ops is not None:
                        ops = res_ops
                        outputs = tuple(a if w == b else w for w in outputs)
                        _record_trace(trace, "g4_cptp_wire_bend_wb2", {"from": a, "to": b, "bit": m_bit})
                        fired = True
                        overall_changed = True
                        break

            # WB-3 CPTP: PX(b, beta); CX(b, a); [X(a, alpha)]; MZ(a, m)
            if prep_b.kind == "PX" and g2.kind == "CX" and g2.wire == b and g2.other == a:
                mz_info = _is_mz_x_tail(tail_a)
                if mz_info is not None:
                    alpha_ph, m_bit = mz_info
                    if not all(bit_def.get(bt, 1 << 30) < g2_idx for bt in (alpha_ph.bits | alpha_ph.sign_bits)):
                        continue
                    beta = prep_b.phase.offset
                    del_set = {b_idxs[0], g2_idx, *tail_a}
                    cand_ops = []
                    split_pos = -1
                    for i, op in enumerate(ops):
                        if i == g2_idx:
                            if not alpha_ph.is_zero():
                                cand_ops.append(LMOp("X", a, "", alpha_ph, None))
                            split_pos = len(cand_ops)
                            if beta != 0:
                                cand_ops.append(LMOp("Z", a, "", AffinePhase(beta), None))
                        if i in del_set:
                            continue
                        if i > g2_idx:
                            w0 = a if op.wire == b else op.wire
                            w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == b) else op.other
                            cand_ops.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                        else:
                            cand_ops.append(op)
                    res_ops = _try_cancel_private_pauli_bits(
                        cand_ops,
                        split_pos,
                        init_z={},
                        init_x={a: frozenset({m_bit})},
                        target_bits=frozenset({m_bit}),
                        pub_bits=pub_bits,
                        classical_map=circ.classical_map,
                    )
                    if res_ops is not None:
                        ops = res_ops
                        outputs = tuple(a if w == b else w for w in outputs)
                        _record_trace(trace, "g4_cptp_wire_bend_wb3", {"from": a, "to": b, "bit": m_bit})
                        fired = True
                        overall_changed = True
                        break

        if fired:
            continue

        # (C) CPTP Bell Teleportation:
        # PX(e0, 0); PZ(e1, 0); CX(e0, e1); CX(a, e0); [H(a); MZ(a, bx) or MX(a, bx)]; MZ(e0, bz)
        for e0, e0_idxs in wire_ops.items():
            if e0 in ext_in or len(e0_idxs) != 4:
                continue
            op0, op1, op2, op3 = (ops[i] for i in e0_idxs)
            if not (
                op0.kind == "PX" and op0.cond is None and op0.phase.is_zero()
                and op1.kind == "CX" and op1.cond is None and op1.wire == e0
                and op2.kind == "CX" and op2.cond is None and op2.other == e0
                and op3.kind == "MZ"
            ):
                continue
            bz = op3.other
            if bz in pub_bits:
                continue
            e1 = op1.other
            a = op2.wire
            if e1 == a or e1 in ext_in:
                continue
            e1_idxs = wire_ops[e1]
            if len(e1_idxs) < 2 or e1_idxs[1] != e0_idxs[1]:
                continue
            if not (ops[e1_idxs[0]].kind == "PZ" and ops[e1_idxs[0]].cond is None and ops[e1_idxs[0]].phase.is_zero()):
                continue
            if len(e1_idxs) > 2 and e1_idxs[2] < e0_idxs[2]:
                continue
            a_idxs = wire_ops[a]
            pa = bisect_left(a_idxs, e0_idxs[2])
            if pa + 1 >= len(a_idxs):
                continue
            tail_a = a_idxs[pa + 1 :]
            mx_info = _is_mx_tail(tail_a)
            if mx_info is None:
                continue
            alpha_off, bx, alpha_bits, alpha_sbits, _ = mx_info
            if bx == bz:
                continue

            anchor = e0_idxs[2]
            del_set = {*e0_idxs, e1_idxs[0], *tail_a}
            alpha_ph = AffinePhase(alpha_off, alpha_bits, alpha_sbits)
            if not all(bit_def.get(bt, 1 << 30) < anchor for bt in (alpha_ph.bits | alpha_ph.sign_bits)):
                continue
            cand_ops = []
            split_pos = -1
            for i, op in enumerate(ops):
                if i == anchor:
                    if not alpha_ph.is_zero():
                        cand_ops.append(LMOp("Z", a, "", alpha_ph, None))
                    split_pos = len(cand_ops)
                if i in del_set:
                    continue
                if i > anchor:
                    w0 = a if op.wire == e1 else op.wire
                    w1 = a if (op.kind in ("CX", "CZ", "RESET_Z", "RESET_X") and op.other == e1) else op.other
                    cand_ops.append(LMOp(op.kind, w0, w1, op.phase, op.cond))
                else:
                    cand_ops.append(op)
            res_ops = _try_cancel_private_pauli_bits(
                cand_ops,
                split_pos,
                init_z={a: frozenset({bx})},
                init_x={a: frozenset({bz})},
                target_bits=frozenset({bx, bz}),
                pub_bits=pub_bits,
                classical_map=circ.classical_map,
            )
            if res_ops is not None:
                ops = res_ops
                outputs = tuple(a if w == e1 else w for w in outputs)
                _record_trace(trace, "g4_cptp_bell_teleport", {"from": a, "to": e1, "bits": [bx, bz]})
                fired = True
                overall_changed = True
                break

        if fired:
            continue

        # (D) CPTP Bell-Bridge Long-Range CNOT Collapse:
        # PX(e0, 0); PZ(e1, 0); CX(e0, e1); CX(u, e0); MZ(e0, z); CX(e1, v); MX(e1, x)
        # -> CX(u, v) + frame Z(u, x), X(v, z)
        for e0, e0_idxs in wire_ops.items():
            if e0 in ext_in or len(e0_idxs) != 4:
                continue
            op0, op1, op2, op3 = (ops[i] for i in e0_idxs)
            if not (
                op0.kind == "PX" and op0.cond is None and op0.phase.is_zero()
                and op1.kind == "CX" and op1.cond is None and op1.wire == e0
                and op2.kind == "CX" and op2.cond is None and op2.other == e0
                and op3.kind == "MZ"
            ):
                continue
            z_bit = op3.other
            if z_bit in pub_bits:
                continue
            e1 = op1.other
            u = op2.wire
            if e1 in ext_in or e1 == u:
                continue
            e1_idxs = wire_ops[e1]
            if len(e1_idxs) != 4 or e1_idxs[1] != e0_idxs[1]:
                continue
            e1_p, _, e1_cx, e1_mx = (ops[i] for i in e1_idxs)
            if not (
                e1_p.kind == "PZ" and e1_p.cond is None and e1_p.phase.is_zero()
                and e1_cx.kind == "CX" and e1_cx.cond is None and e1_cx.wire == e1
                and e1_mx.kind == "MX"
            ):
                continue
            x_bit = e1_mx.other
            if x_bit in pub_bits or x_bit == z_bit:
                continue
            v = e1_cx.other
            if v == u or v == e0 or v == e1:
                continue

            # Anchor CX(u, v) at max(idx(CX(u, e0)), idx(CX(e1, v)))
            iu = e0_idxs[2]
            iv = e1_idxs[2]
            anchor = max(iu, iv)
            skip_set = set(e0_idxs) | set(e1_idxs)
            if iu < iv:
                # Ensure u only sees Z-diagonal ops in (iu, iv) so CX(u, e0) slides to iv
                if not _wire_ops_commute_in_range(
                    ops, wire_ops, u, iu, iv,
                    lambda g, uu=u: _is_z_diag_on_wire(g, uu),
                    skip_set,
                ):
                    continue
            elif iv < iu:
                # Ensure v only sees X-diagonal ops in (iv, iu) so CX(e1, v) slides to iu
                if not _wire_ops_commute_in_range(
                    ops, wire_ops, v, iv, iu,
                    lambda g, vv=v: _is_x_diag_on_wire(g, vv),
                    skip_set,
                ):
                    continue

            cand_ops = []
            split_pos = -1
            for i, op in enumerate(ops):
                if i == anchor:
                    cand_ops.append(LMOp("CX", u, v))
                    split_pos = len(cand_ops)
                if i not in skip_set:
                    cand_ops.append(op)
            res_ops = _try_cancel_private_pauli_bits(
                cand_ops,
                split_pos,
                init_z={u: frozenset({x_bit})},
                init_x={v: frozenset({z_bit})},
                target_bits=frozenset({x_bit, z_bit}),
                pub_bits=pub_bits,
                classical_map=circ.classical_map,
            )
            if res_ops is not None:
                ops = res_ops
                _record_trace(trace, "g4_cptp_bell_bridge_cnot", {"u": u, "v": v, "ancillas": [e0, e1]})
                fired = True
                overall_changed = True
                break

        if not fired:
            break

    if not overall_changed:
        return circ, False
    return _rebuild_circuit(circ, ops, outputs=outputs), True


# ---------------------------------------------------------------------------
# G4 Sub-pass 4.5: Active Clean-Ancilla Toffoli-to-MBU (Alg 3C)
# ---------------------------------------------------------------------------

def _verify_3q_ccz_phase_poly(
    block_ops: Sequence[LMOp],
    wa: str,
    wb: str,
    wt: str,
    *,
    allow_target_z_phase: bool = False,
) -> bool:
    """Verify in O(1) (8 computational basis states) that a {CX, Z} block equals exact CCZ(wa, wb, wt).

    When ``allow_target_z_phase=True`` (used when `wt` is immediately discarded after the block,
    so any trailing `Z(wt, c)` + `H(wt)` may have been absorbed into `DISCARD(wt)`), verifies
    ``phi(x0, x1, 0) == 0`` and ``phi(x0, x1, 1) == (c + (x0 & x1)) mod 2`` for a constant ``c``.
    """
    wmap = {wa: 0, wb: 1, wt: 2}
    phases: List[Fraction] = [Fraction(0)] * 8
    for x in range(8):
        bits = [(x >> 0) & 1, (x >> 1) & 1, (x >> 2) & 1]
        ph = Fraction(0)
        for op in block_ops:
            if op.cond is not None or not op.phase.is_const():
                return False
            if op.kind == "CX":
                ic = wmap.get(op.wire)
                it = wmap.get(op.other)
                if ic is None or it is None:
                    return False
                bits[it] ^= bits[ic]
            elif op.kind == "Z":
                iw = wmap.get(op.wire)
                if iw is None:
                    return False
                if bits[iw]:
                    ph = (ph + op.phase.offset) % 2
            else:
                return False
        if bits[0] != ((x >> 0) & 1) or bits[1] != ((x >> 1) & 1) or bits[2] != ((x >> 2) & 1):
            return False
        phases[x] = ph

    c_t = phases[4] if allow_target_z_phase else Fraction(0)  # x=4 -> (0, 0, 1)
    for x in range(8):
        x0 = (x >> 0) & 1
        x1 = (x >> 1) & 1
        x2 = (x >> 2) & 1
        expected = ((c_t + (x0 & x1)) % 2) if x2 else Fraction(0)
        if phases[x] != expected:
            return False
    return True


def _verify_3q_compute_and_on_prep(
    prep_op: LMOp,
    block_ops: Sequence[LMOp],
    wa: str,
    wb: str,
    wt: str,
) -> bool:
    """Verify in O(1) (4 basis states |a, b>) that prep_op + block_ops maps |a, b> -> |a, b, a&b>."""
    if prep_op.kind not in ("PZ", "PX") or prep_op.cond is not None or not prep_op.phase.is_const():
        return False
    wmap = {wa: 0, wb: 1, wt: 2}
    p0, p1 = _prep_vec(prep_op.kind, prep_op.phase.offset)
    for ab in range(4):
        x0 = (ab >> 0) & 1
        x1 = (ab >> 1) & 1
        state = [0.0 + 0.0j] * 8
        state[(x0 << 2) | (x1 << 1) | 0] = p0
        state[(x0 << 2) | (x1 << 1) | 1] = p1
        for op in block_ops:
            if op.cond is not None or not op.phase.is_const():
                return False
            k = op.kind
            if k == "H":
                iw = wmap.get(op.wire)
                if iw is None:
                    return False
                bit = 1 << (2 - iw)
                for s in range(8):
                    if not (s & bit):
                        u0, u1 = state[s], state[s | bit]
                        state[s] = _INV_SQRT2 * (u0 + u1)
                        state[s | bit] = _INV_SQRT2 * (u0 - u1)
            elif k == "Z":
                iw = wmap.get(op.wire)
                if iw is None:
                    return False
                bit = 1 << (2 - iw)
                c = _exp_i_pi(op.phase.offset)
                for s in range(8):
                    if s & bit:
                        state[s] *= c
            elif k == "X":
                iw = wmap.get(op.wire)
                if iw is None:
                    return False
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
                    return False
                cb = 1 << (2 - ic)
                tb = 1 << (2 - it)
                for s in range(8):
                    if (s & cb) and not (s & tb):
                        state[s], state[s | tb] = state[s | tb], state[s]
            elif k == "CZ":
                ia = wmap.get(op.wire)
                ib = wmap.get(op.other)
                if ia is None or ib is None:
                    return False
                ba = 1 << (2 - ia)
                bb = 1 << (2 - ib)
                for s in range(8):
                    if (s & ba) and (s & bb):
                        state[s] = -state[s]
            else:
                return False
        want_idx = (x0 << 2) | (x1 << 1) | (x0 & x1)
        for s in range(8):
            target_val = (1.0 + 0.0j) if s == want_idx else (0.0 + 0.0j)
            if abs(state[s] - target_val) > 1e-11:
                return False
    return True


def _extract_ccx_block_at_h(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    anc: str,
    h_start_pos_in_anc: int,
    *,
    allow_truncated_before_discard: bool = False,
) -> Optional[Tuple[str, str, List[int], int]]:
    """Extract a 3-qubit CCX(a, b, anc) block starting at anc's H op at `h_start_pos_in_anc`.

    Handles `from_qiskit(qc.ccx)`, `_LMBuilder.toffoli`, `pyzx` Toffoli, AND (when
    `allow_truncated_before_discard=True`) an uncompute Toffoli whose trailing `H(anc)` and
    optional `Z(anc, c)` were already absorbed by `DISCARD(anc)`.

    Returns `(a, b, block_op_indices, end_pos_in_anc)` or None.
    """
    a_list = wire_ops[anc]
    if h_start_pos_in_anc >= len(a_list):
        return None
    h1_idx = a_list[h_start_pos_in_anc]
    if ops[h1_idx].kind != "H" or ops[h1_idx].cond is not None:
        return None

    # Walk along anc until the closing H(anc) (or end before DISCARD if truncated), collecting controls
    ctrls_seen: List[str] = []
    end_pos = -1
    has_closing_h = False
    limit = len(a_list) - 1 if allow_truncated_before_discard else len(a_list)
    for p in range(h_start_pos_in_anc + 1, min(limit, h_start_pos_in_anc + 16)):
        g = ops[a_list[p]]
        if g.cond is not None or not g.phase.is_const():
            return None
        if g.kind == "H":
            end_pos = p
            has_closing_h = True
            break
        if g.kind == "CX" and g.other == anc:
            if g.wire not in ctrls_seen:
                ctrls_seen.append(g.wire)
        elif g.kind == "Z":
            continue
        else:
            return None

    if not has_closing_h:
        if allow_truncated_before_discard and len(ctrls_seen) == 2 and limit - 1 > h_start_pos_in_anc:
            end_pos = limit - 1
        else:
            return None

    if end_pos < 0 or len(ctrls_seen) != 2:
        return None
    wa, wb = ctrls_seen[0], ctrls_seen[1]
    end_idx = a_list[end_pos]
    trio = {wa, wb, anc}

    def _collect_trio_indices(lo_idx: int, hi_idx: int) -> Optional[List[int]]:
        merged_set: Set[int] = set()
        for w in (wa, wb, anc):
            wl = wire_ops[w]
            i0 = bisect_left(wl, lo_idx)
            i1 = bisect_right(wl, hi_idx)
            for k in range(i0, i1):
                op_i = wl[k]
                g = ops[op_i]
                for ww in _op_wires(g):
                    if ww not in trio:
                        return None
                merged_set.add(op_i)
        return sorted(merged_set)

    core = _collect_trio_indices(h1_idx, end_idx)
    if core is None or len(core) > 20:
        return None

    want_h_count = 2 if has_closing_h else 1

    def _try_verify_ccx(indices: List[int]) -> bool:
        inner_ccz: List[LMOp] = []
        h_count = 0
        for idx in indices:
            g = ops[idx]
            if g.kind == "H" and g.wire == anc and g.cond is None:
                h_count += 1
            else:
                inner_ccz.append(g)
        if h_count != want_h_count:
            return False
        n_cx = sum(1 for g in inner_ccz if g.kind == "CX")
        if n_cx < 4:
            return False
        return _verify_3q_ccz_phase_poly(
            inner_ccz, wa, wb, anc, allow_target_z_phase=(not has_closing_h)
        )

    if _try_verify_ccx(core):
        return wa, wb, core, end_pos

    # Try extending right after end_idx on {wa, wb} only (handles `_LMBuilder.toffoli` & truncated CCX!)
    pa = bisect_right(wire_ops[wa], end_idx)
    pb = bisect_right(wire_ops[wb], end_idx)
    wl_a = wire_ops[wa]
    wl_b = wire_ops[wb]
    extra_right: List[int] = []
    seen_e: Set[int] = set()
    for _ in range(8):
        cand_a = wl_a[pa] if pa < len(wl_a) else None
        cand_b = wl_b[pb] if pb < len(wl_b) else None
        if cand_a is None and cand_b is None:
            break
        if cand_a is not None and (cand_b is None or cand_a <= cand_b):
            nxt_i = cand_a
            pa += 1
            if cand_b == cand_a:
                pb += 1
        else:
            nxt_i = cand_b  # type: ignore[assignment]
            pb += 1
        if nxt_i in seen_e:
            continue
        g = ops[nxt_i]
        if g.cond is not None or not g.phase.is_const():
            break
        if g.kind == "Z" and g.wire in (wa, wb):
            seen_e.add(nxt_i)
            extra_right.append(nxt_i)
        elif g.kind == "CX" and {g.wire, g.other} == {wa, wb}:
            seen_e.add(nxt_i)
            extra_right.append(nxt_i)
        else:
            break
        trial = core + extra_right
        if _try_verify_ccx(trial):
            return wa, wb, trial, end_pos

    return None


def _extract_compute_and_block(
    ops: Sequence[LMOp],
    wire_ops: Dict[str, List[int]],
    anc: str,
) -> Optional[Tuple[str, str, List[int], int]]:
    """Verify the compute block on clean PZ(anc, 0) or pre-folded PX(anc, phi) starting at wire_ops[anc][1].

    Supports standard 7-T CCX(a, b, anc), boundary-simplified CCX on PX(7/4), AND Gidney 4-T temp-AND.
    Returns `(a, b, block_indices, end_pos_in_anc)` or None.
    """
    a_list = wire_ops[anc]
    if len(a_list) < 6:
        return None
    prep = ops[a_list[0]]
    if prep.kind == "PZ" and prep.phase.is_zero():
        ccx_res = _extract_ccx_block_at_h(ops, wire_ops, anc, 1)
        if ccx_res is not None:
            return ccx_res

    # General exact verifier for Gidney temp-AND or boundary-folded PX(phi) compute Toffoli
    if prep.kind not in ("PZ", "PX") or prep.cond is not None or not prep.phase.is_const():
        return None
    start_pos = 1
    if prep.kind == "PZ":
        if ops[a_list[1]].kind != "H":
            return None
        scan_start = 2
    else:
        scan_start = 1

    ctrls: List[str] = []
    h2_pos = -1
    for p in range(scan_start, min(len(a_list), 16)):
        g = ops[a_list[p]]
        if g.cond is not None or not g.phase.is_const():
            return None
        if g.kind == "H":
            h2_pos = p
            break
        if g.kind == "CX" and g.other == anc:
            if g.wire not in ctrls:
                ctrls.append(g.wire)
        elif g.kind == "Z":
            continue
        else:
            return None
    if h2_pos < 0 or len(ctrls) != 2:
        return None

    wa, wb = ctrls[0], ctrls[1]
    trio = {wa, wb, anc}

    # Try end_pos = h2_pos (CCX) and end_pos = h2_pos + 1 if Z (Gidney temp-AND S gate),
    # plus optional trailing {CX(wa, wb), Z(wa/wb)} ops (boundary-folded Toffoli!)
    cand_end_positions = [h2_pos]
    if h2_pos + 1 < len(a_list) and ops[a_list[h2_pos + 1]].kind == "Z" and ops[a_list[h2_pos + 1]].cond is None:
        cand_end_positions.append(h2_pos + 1)

    for end_pos in cand_end_positions:
        lo_idx, hi_idx = a_list[start_pos], a_list[end_pos]
        merged: Set[int] = set()
        bad = False
        for w in (wa, wb, anc):
            wl = wire_ops[w]
            i0 = bisect_left(wl, lo_idx)
            i1 = bisect_right(wl, hi_idx)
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
        if _verify_3q_compute_and_on_prep(prep, [ops[i] for i in blk], wa, wb, anc):
            return wa, wb, blk, end_pos

        # Try extending right on {wa, wb}
        pa = bisect_right(wire_ops[wa], hi_idx)
        pb = bisect_right(wire_ops[wb], hi_idx)
        wl_a, wl_b = wire_ops[wa], wire_ops[wb]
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
                trial = blk + extra
                if _verify_3q_compute_and_on_prep(prep, [ops[i] for i in trial], wa, wb, anc):
                    return wa, wb, trial, end_pos
            else:
                break
    return None


def _rewrite_clean_toffoli_to_mbu(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    *,
    allow_active_mbu: bool = True,
) -> Tuple[LinearMapCircuit, bool]:
    """Alg 3C: Replace clean-ancilla uncompute CCX(a, b, anc) + DISCARD(anc) with Gidney MBU."""
    if not allow_active_mbu:
        return circ, False
    if circ.regime not in ("cptp", "dynamic_unitary", "auto"):
        return circ, False
    ops = circ.ops
    has_nonpure = any(op.kind in ("MZ", "MX", "DISCARD", "RESET_Z", "RESET_X") for op in ops)
    if not has_nonpure:
        return circ, False

    ext_wires = set(circ.inputs) | set(circ.outputs)
    pub_bits = _public_raw_bits(circ)
    used_bits_in_ops: Set[str] = set()
    for op in ops:
        if op.phase.bits:
            used_bits_in_ops.update(op.phase.bits)
        if op.phase.sign_bits:
            used_bits_in_ops.update(op.phase.sign_bits)
        if op.cond is not None and op.cond.bits:
            used_bits_in_ops.update(op.cond.bits)

    wire_ops = _build_wire_ops_index(ops)
    alloc = _NameAllocator(circ)

    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    locked_ops: Set[int] = set()
    changed = False

    for anc, a_idxs in wire_ops.items():
        if anc in ext_wires or len(a_idxs) < 10:
            continue
        if any(i in locked_ops for i in a_idxs):
            continue
        prep = ops[a_idxs[0]]
        end_op = ops[a_idxs[-1]]
        if prep.cond is not None or not prep.phase.is_const():
            continue
        if prep.kind == "PZ":
            if not prep.phase.is_zero():
                continue
        elif prep.kind != "PX":
            continue

        if end_op.kind == "DISCARD":
            pass
        elif end_op.kind == "MZ" and end_op.other not in pub_bits and end_op.other not in used_bits_in_ops:
            pass
        else:
            continue

        # 1. Verify compute block CCX_1(a, b, anc) (raw, boundary-folded, or Gidney temp_and)
        comp_info = _extract_compute_and_block(ops, wire_ops, anc)
        if comp_info is None:
            continue
        wa, wb, comp_blk, comp_end_pos = comp_info

        # 2. Find the uncompute CCX_2(a, b, anc) immediately before end_op on anc
        last_anc_pos = len(a_idxs) - 2
        if last_anc_pos <= comp_end_pos:
            continue
        uncomp_info = None
        for cand_h1_pos in range(last_anc_pos - 1, max(comp_end_pos, last_anc_pos - 15), -1):
            if ops[a_idxs[cand_h1_pos]].kind == "H":
                res2 = _extract_ccx_block_at_h(
                    ops, wire_ops, anc, cand_h1_pos, allow_truncated_before_discard=True
                )
                if res2 is not None and res2[3] == last_anc_pos:
                    uncomp_info = (cand_h1_pos, res2)
                    break
        if uncomp_info is None:
            continue
        _, (wa2, wb2, uncomp_blk, _) = uncomp_info
        if {wa2, wb2} != {wa, wb}:
            continue
        if set(comp_blk) & set(uncomp_blk):
            continue
        if any(i in locked_ops for i in uncomp_blk):
            continue

        # 3. Verify all intermediate ops on {anc, wa, wb} between comp_blk and uncomp_blk
        # preserve Z-basis computational values of anc, wa, wb!
        # Start from min(a_idxs[comp_end_pos], max(comp_blk)) so any ops on `anc` interleaved
        # during trailing {wa, wb} ops of `comp_blk` are also checked.
        comp_max = max(comp_blk)
        uncomp_min = min(uncomp_blk)
        if uncomp_min < comp_max:
            continue
        mid_lo = min(a_idxs[comp_end_pos], comp_max)
        mid_hi = uncomp_min
        skip_blk = set(comp_blk) | set(uncomp_blk)
        mid_ok = True
        for w_chk in (anc, wa, wb):
            if not _wire_ops_commute_in_range(
                ops, wire_ops, w_chk, mid_lo, mid_hi,
                lambda g, ww=w_chk: _is_z_diag_on_wire(g, ww),
                skip_blk,
            ):
                mid_ok = False
                break
        if not mid_ok:
            continue

        anchor = uncomp_blk[0]
        m_bit = alloc.fresh_bit("_mbu")
        del_set = set(uncomp_blk) | {a_idxs[-1]}
        delete_indices.update(del_set)
        locked_ops.update(del_set)
        locked_ops.update(comp_blk)
        insert_at[anchor] = [
            LMOp("MX", anc, m_bit, _ZERO_PHASE, None),
            LMOp("CZ", wa, wb, _ZERO_PHASE, AffineBit(0, frozenset({m_bit}))),
        ]
        changed = True
        _record_trace(
            trace,
            "g4_toffoli_to_gidney_mbu",
            {"ancilla": anc, "controls": [wa, wb], "bit": m_bit, "removed_ops": len(uncomp_blk)},
        )

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for i, op in enumerate(ops):
        if i in insert_at:
            new_ops.extend(insert_at[i])
        if i not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops), True


_PARITY_10: Tuple[int, ...] = tuple(bin(i).count("1") & 1 for i in range(1024))


def _int_parity(x: int) -> int:
    if x < 1024:
        return _PARITY_10[x]
    return bin(x).count("1") & 1


def _solve_f2_affine_space(
    eqs: Sequence[Tuple[int, int]],
    n_vars: int,
) -> Optional[Tuple[int, List[int]]]:
    """Solve ``row_mask . u = rhs (mod 2)`` for ``u in F_2^{n_vars}`` via RREF Gaussian elimination.

    Returns ``(particular_solution_mask, nullspace_basis_masks)``, or ``None`` if inconsistent.
    """
    basis: Dict[int, Tuple[int, int]] = {}
    for m, r in eqs:
        r &= 1
        while m:
            piv = m.bit_length() - 1
            entry = basis.get(piv)
            if entry is None:
                # Eliminate piv from all existing RREF basis rows
                for bp, (bm, br) in list(basis.items()):
                    if (bm >> piv) & 1:
                        basis[bp] = (bm ^ m, br ^ r)
                basis[piv] = (m, r)
                break
            bm, br = entry
            m ^= bm
            r ^= br
        else:
            if r:
                return None

    u_part = 0
    for piv, (_, br) in basis.items():
        if br:
            u_part |= 1 << piv

    null_vecs: List[int] = []
    for fc in range(n_vars):
        if fc in basis:
            continue
        v = 1 << fc
        for piv, (bm, _) in basis.items():
            if (bm >> fc) & 1:
                v |= 1 << piv
        null_vecs.append(v)
    return u_part, null_vecs


def _synth_1q_state_exact(
    out_w: str,
    c0: complex,
    c1: complex,
    base_power2: int,
) -> Optional[Tuple[List[LMOp], LinearMapScalar]]:
    """Synthesize exact 1Q state ops + LinearMapScalar for ``2^(base_power2/2) * (c0|0> + c1|1>)``."""
    m0 = abs(c0)
    m1 = abs(c1)
    r = math.hypot(m0, m1)
    if r <= 1e-13:
        return [LMOp("PZ", out_w, "", _ZERO_PHASE, None)], LinearMapScalar(is_zero=True)
    if m1 <= 1e-13 * r:
        return [LMOp("PZ", out_w, "", _ZERO_PHASE, None)], _complex_to_lm_scalar(c0).mul_power2(base_power2)
    if m0 <= 1e-13 * r:
        return [LMOp("PZ", out_w, "", _PI_PHASE, None)], _complex_to_lm_scalar(c1).mul_power2(base_power2)

    # Equatorial state (includes |+>, |->, |T>, |Tdg>, |+i>, ...): single PX(phi) op!
    if abs(m0 - m1) <= 1e-11 * r:
        ratio = c1 / c0
        phi = snap_angle_to_fraction(math.atan2(ratio.imag, ratio.real), max_denom=10000, tol=1e-10) % 2
        if abs(ratio - _exp_i_pi(phi)) <= 1e-10:
            sc_local = _complex_to_lm_scalar(c0).mul_power2(1)
            sc_val = sc_local.to_complex()
            v0, v1 = _prep_vec("PX", phi)
            if abs(sc_val * v0 - c0) <= 1e-11 * r and abs(sc_val * v1 - c1) <= 1e-11 * r:
                return [LMOp("PX", out_w, "", AffinePhase(phi), None)], sc_local.mul_power2(base_power2)

    # General 1-qubit pure state: PZ(alpha); [Z(beta)]
    alpha_rad = 2.0 * math.acos(max(0.0, min(1.0, m0 / r)))
    alpha = snap_angle_to_fraction(alpha_rad, max_denom=100000, tol=1e-11) % 2
    beta_rad = math.atan2(c1.imag, c1.real) - math.atan2(c0.imag, c0.real) + 0.5 * math.pi
    beta = snap_angle_to_fraction(beta_rad, max_denom=100000, tol=1e-11) % 2
    v0, v1 = _prep_vec("PZ", alpha)
    if beta != 0:
        v0, v1 = _apply_1q_vec(LMOp("Z", out_w, "", AffinePhase(beta), None), v0, v1)
    if abs(v0) <= 1e-13:
        return None
    scale_c = c0 / v0
    if abs(scale_c * v0 - c0) > 1e-11 * r or abs(scale_c * v1 - c1) > 1e-11 * r:
        return None
    sc_local = _complex_to_lm_scalar(scale_c)
    sc_val = sc_local.to_complex()
    if abs(sc_val * v0 - c0) > 1e-11 * r or abs(sc_val * v1 - c1) > 1e-11 * r:
        return None
    rep = [LMOp("PZ", out_w, "", AffinePhase(alpha), None)]
    if beta != 0:
        rep.append(LMOp("Z", out_w, "", AffinePhase(beta), None))
    return rep, sc_local.mul_power2(base_power2)


def _contract_f2_syndrome_projection(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    *,
    max_free_dim: int = 10,
    max_work: int = 65536,
) -> Tuple[LinearMapCircuit, bool]:
    """ZX_perp + hybrid F_2 syndrome-projection post-selection contraction.

    Contracts any connected monomial block ``{PZ/PX} -> {CX, CZ, Z, X(0/1)} -> {POST_Z/POST_X}``
    with 0 surviving wires (exact scalar) or 1 surviving output wire (exact 1Q state prep + scalar,
    e.g. Reed-Muller 15-to-1 magic-state distillation ``15q, 34 CX, 15 T, 14 POST -> 1q, 0 CX, 1 T, 0 POST``).
    Uses O(|block_ops|) reverse-walk F_2 affine tracing + RREF Gaussian elimination over PZ(0/1)
    constraints and factored ``power2`` arithmetic to avoid float underflow at any qubit count.
    """
    ops = circ.ops
    if not ops or not any(op.kind in _POST_KINDS for op in ops):
        return circ, False
    max_free_dim = min(max(0, int(max_free_dim)), 10)

    ext_in: Set[str] = set(circ.inputs)
    ext_out: Set[str] = set(circ.outputs)
    wire_ops = _build_wire_ops_index(ops)

    def _is_monomial_mid_op(op: LMOp) -> bool:
        if op.cond is not None or not op.phase.is_const():
            return False
        k = op.kind
        if k in ("CX", "CZ", "Z"):
            return True
        if k == "X" and op.phase.offset in (0, 1):
            return True
        return False

    # 1. Identify all internal post-selected monomial wires
    p_wires: Set[str] = set()
    for w, idxs in wire_ops.items():
        if w in ext_in or w in ext_out or len(idxs) < 2:
            continue
        p0 = ops[idxs[0]]
        pe = ops[idxs[-1]]
        if (
            p0.kind not in _PREP_KINDS
            or p0.cond is not None
            or not p0.phase.is_const()
            or pe.kind not in _POST_KINDS
            or not pe.phase.is_const()
        ):
            continue
        if all(_is_monomial_mid_op(ops[i]) for i in idxs[1:-1]):
            p_wires.add(w)

    if not p_wires:
        return circ, False

    # 2. Union-Find components within p_wires via shared 2Q ops
    parent: Dict[str, str] = {w: w for w in p_wires}

    def _find(x: str) -> str:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    for op in ops:
        if op.kind in ("CX", "CZ"):
            if op.wire in p_wires and op.other in p_wires:
                ra, rb = _find(op.wire), _find(op.other)
                if ra != rb:
                    parent[rb] = ra

    comp_p_map: Dict[str, Set[str]] = {}
    for w in p_wires:
        comp_p_map.setdefault(_find(w), set()).add(w)

    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    used_surviving: Set[str] = set()
    scalar = circ.scalar
    changed = False

    for comp_p in comp_p_map.values():
        # Collect external neighbor wires touching comp_p via 2Q ops
        nbrs: Set[str] = set()
        last_inter_idx = -1
        for w in comp_p:
            for idx in wire_ops[w]:
                op = ops[idx]
                if op.kind in ("CX", "CZ"):
                    other = op.other if op.wire == w else op.wire
                    if other not in comp_p:
                        nbrs.add(other)
                        if idx > last_inter_idx:
                            last_inter_idx = idx

        if len(nbrs) > 1:
            continue

        out_wire: Optional[str] = None
        block_op_idx_set: Set[int] = set()
        for w in comp_p:
            block_op_idx_set.update(wire_ops[w])

        if len(nbrs) == 1:
            w_out = next(iter(nbrs))
            if w_out in ext_in or w_out in used_surviving:
                continue
            w_idxs = wire_ops[w_out]
            if not w_idxs:
                continue
            p0 = ops[w_idxs[0]]
            if p0.kind not in _PREP_KINDS or p0.cond is not None or not p0.phase.is_const():
                continue
            cut = bisect_right(w_idxs, last_inter_idx)
            w_prefix = w_idxs[:cut]
            if len(w_prefix) < 2:
                continue
            # All ops on w_out in prefix[1:] must be monomial and stay inside comp_p | {w_out}
            prefix_ok = True
            for idx in w_prefix[1:]:
                op = ops[idx]
                if not _is_monomial_mid_op(op):
                    prefix_ok = False
                    break
                if op.kind in ("CX", "CZ"):
                    partner = op.other if op.wire == w_out else op.wire
                    if partner not in comp_p:
                        prefix_ok = False
                        break
            if not prefix_ok:
                continue
            out_wire = w_out
            block_op_idx_set.update(w_prefix)
            block_wires = sorted(comp_p | {w_out})
        else:
            # 0 surviving wires: closed scalar component (skip <= 2q already handled earlier, unless still present)
            block_wires = sorted(comp_p)

        block_op_idxs = sorted(block_op_idx_set)
        n = len(block_wires)
        if n < 2:
            continue

        w2i: Dict[str, int] = {w: i for i, w in enumerate(block_wires)}
        preps: Dict[int, Tuple[str, Fraction]] = {}
        posts: Dict[int, Tuple[str, Fraction]] = {}
        mid_ops: List[LMOp] = []

        valid_block = True
        for idx in block_op_idxs:
            op = ops[idx]
            if op.kind in _PREP_KINDS:
                preps[w2i[op.wire]] = (op.kind, op.phase.offset % 2)
            elif op.kind in _POST_KINDS:
                posts[w2i[op.wire]] = (op.kind, op.phase.offset % 2)
            else:
                mid_ops.append(op)

        if len(preps) != n:
            continue
        out_idx = w2i[out_wire] if out_wire is not None else -1
        if len(posts) != (n - 1 if out_idx >= 0 else n):
            continue

        # 3. O(|mid_ops|) reverse-walk to express initial bits x_j and intermediate Z/CZ phases in terms of final bits y
        var: List[int] = [1 << i for i in range(n)]
        const: List[int] = [0] * n
        z_terms: List[Tuple[int, int, float]] = []
        cz_terms: List[Tuple[int, int, int, int]] = []

        for op in reversed(mid_ops):
            k = op.kind
            if k == "CX":
                ic, it = w2i[op.wire], w2i[op.other]
                var[it] ^= var[ic]
                const[it] ^= const[ic]
            elif k == "X":
                if op.phase.offset == 1:
                    const[w2i[op.wire]] ^= 1
            elif k == "Z":
                ph = op.phase.offset % 2
                if ph != 0:
                    iw = w2i[op.wire]
                    z_terms.append((var[iw], const[iw], float(ph)))
            elif k == "CZ":
                ia, ib = w2i[op.wire], w2i[op.other]
                cz_terms.append((var[ia], const[ia], var[ib], const[ib]))
            else:
                valid_block = False
                break
        if not valid_block:
            continue

        # 4. Classify post-selections and preparations, factoring out power2 = -(#PX) - (#POST_X)
        base_power2 = 0
        fixed_y_mask = 0
        free_y: List[int] = []
        free_post_phase: List[Optional[float]] = []  # float phase for POST_X, None for general POST_Z
        free_post_bra: List[Tuple[complex, complex]] = []

        for i in range(n):
            if i == out_idx:
                continue
            pk, ph = posts[i]
            if pk == "POST_Z" and ph == 0:
                continue
            if pk == "POST_Z" and ph == 1:
                fixed_y_mask |= 1 << i
                continue
            free_y.append(i)
            if pk == "POST_X":
                base_power2 -= 1
                free_post_phase.append(float(ph))
                free_post_bra.append((1.0 + 0.0j, _exp_i_pi(ph)))
            else:
                free_post_phase.append(None)
                free_post_bra.append(_post_bra(pk, ph))

        pz_constraints: List[Tuple[int, int]] = []  # (full_y_mask, target_rhs_before_ybase)
        px_terms: List[Tuple[int, int, float]] = []
        gen_prep_terms: List[Tuple[int, int, Tuple[complex, complex]]] = []

        for j in range(n):
            pk, ph = preps[j]
            if pk == "PX":
                base_power2 -= 1
                if ph != 0:
                    px_terms.append((var[j], const[j], float(ph)))
            elif pk == "PZ" and ph in (0, 1):
                pz_constraints.append((var[j], const[j] ^ int(ph)))
            else:
                gen_prep_terms.append((var[j], const[j], _prep_vec(pk, ph)))

        # Build reduced constraint matrix on free_y variables
        n_free = len(free_y)
        eq_free_masks: List[int] = []
        for full_m, _ in pz_constraints:
            rm = 0
            for fi, wi in enumerate(free_y):
                if (full_m >> wi) & 1:
                    rm |= 1 << fi
            eq_free_masks.append(rm)

        def _eval_amplitude(out_val: int) -> Optional[complex]:
            y_base = fixed_y_mask | ((out_val << out_idx) if out_idx >= 0 else 0)
            eqs: List[Tuple[int, int]] = []
            for rm, (full_m, base_rhs) in zip(eq_free_masks, pz_constraints):
                rhs = base_rhs ^ _int_parity(full_m & y_base)
                eqs.append((rm, rhs))
            sol = _solve_f2_affine_space(eqs, n_free)
            if sol is None:
                return 0.0 + 0.0j
            u_part, null_vecs = sol
            d = len(null_vecs)
            if d > max_free_dim or n * (1 << d) > max_work:
                return None

            # Lift u_part and null_vecs from free_y coordinates back to full n-bit y masks
            y0 = y_base
            for fi, wi in enumerate(free_y):
                if (u_part >> fi) & 1:
                    y0 |= 1 << wi
            v_full: List[int] = []
            for nv in null_vecs:
                vm = 0
                for fi, wi in enumerate(free_y):
                    if (nv >> fi) & 1:
                        vm |= 1 << wi
                v_full.append(vm)

            def _reduce_mask(full_m: int, c0_bit: int) -> Tuple[int, int]:
                b0 = _int_parity(full_m & y0) ^ c0_bit
                sm = 0
                for bi, vm in enumerate(v_full):
                    if _int_parity(full_m & vm):
                        sm |= 1 << bi
                return sm, b0

            # Pre-reduce all linear/quadratic phase terms onto d-bit index s in [0, 2^d)
            red_phase_terms: List[Tuple[int, int, float]] = []
            for fm, fc, ph_f in px_terms:
                red_phase_terms.append((*_reduce_mask(fm, fc), ph_f))
            for fm, fc, ph_f in z_terms:
                red_phase_terms.append((*_reduce_mask(fm, fc), ph_f))
            red_gen_factors: List[Tuple[int, int, complex, complex]] = []
            for fm, fc, (a0, a1) in gen_prep_terms:
                sm, b0 = _reduce_mask(fm, fc)
                red_gen_factors.append((sm, b0, a0, a1))
            for fi, wi in enumerate(free_y):
                pph = free_post_phase[fi]
                if pph is not None:
                    if pph != 0.0:
                        red_phase_terms.append((*_reduce_mask(1 << wi, 0), pph))
                else:
                    sm, b0 = _reduce_mask(1 << wi, 0)
                    b_0, b_1 = free_post_bra[fi]
                    red_gen_factors.append((sm, b0, b_0, b_1))
            red_cz_terms: List[Tuple[int, int, int, int]] = []
            for m1, c1, m2, c2 in cz_terms:
                sm1, b1 = _reduce_mask(m1, c1)
                sm2, b2 = _reduce_mask(m2, c2)
                red_cz_terms.append((sm1, b1, sm2, b2))

            total = 0.0 + 0.0j
            p10 = _PARITY_10
            pi = math.pi
            for s in range(1 << d):
                ph_acc = 0.0
                for sm, b0, ph_f in red_phase_terms:
                    if p10[sm & s] ^ b0:
                        ph_acc += ph_f
                if red_cz_terms:
                    cz_par = 0
                    for sm1, b1, sm2, b2 in red_cz_terms:
                        if (p10[sm1 & s] ^ b1) and (p10[sm2 & s] ^ b2):
                            cz_par ^= 1
                    if cz_par:
                        ph_acc += 1.0
                ang = pi * (ph_acc % 2.0)
                amp = complex(math.cos(ang), math.sin(ang))
                if red_gen_factors:
                    for sm, b0, a0, a1 in red_gen_factors:
                        amp *= a1 if (p10[sm & s] ^ b0) else a0
                total += amp
            return total

        if out_wire is None:
            amp0 = _eval_amplitude(0)
            if amp0 is None:
                continue
            sc_comp = _complex_to_lm_scalar(amp0).mul_power2(base_power2)
            scalar = scalar.mul(sc_comp)
            delete_indices.update(block_op_idxs)
            changed = True
            _record_trace(
                trace,
                "g4_f2_syndrome_closed_contraction",
                {"wires": n, "ops_removed": len(block_op_idxs), "scalar": repr(sc_comp)},
            )
        else:
            c0 = _eval_amplitude(0)
            if c0 is None:
                continue
            c1 = _eval_amplitude(1)
            if c1 is None:
                continue
            synth = _synth_1q_state_exact(out_wire, c0, c1, base_power2)
            if synth is None:
                continue
            rep_ops, sc_comp = synth
            if len(rep_ops) >= len(block_op_idxs):
                continue
            scalar = scalar.mul(sc_comp)
            delete_indices.update(block_op_idxs)
            insert_at[last_inter_idx] = rep_ops
            used_surviving.add(out_wire)
            changed = True
            _record_trace(
                trace,
                "g4_f2_syndrome_projection_contraction",
                {
                    "wires": n,
                    "out_wire": out_wire,
                    "ops_removed": len(block_op_idxs),
                    "ops_emitted": len(rep_ops),
                    "scalar": repr(sc_comp),
                },
            )

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for i, op in enumerate(ops):
        if i in insert_at:
            new_ops.extend(insert_at[i])
        if i not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops, scalar=scalar), True


def _collapse_cz_h_cz_triangles(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """ZX_perp + hybrid local-complementation triangle collapse:
    ``CZ(a, b); [Z(a, alpha)*]; H(a); [Z(a, beta)*]; CZ(a, b)``
    (with all intervening ops on ``b`` Z-diagonal)
    ``-> Z(a, alpha - 1/2); Z(b, 3/2); CX(b, a); Z(a, 1/2); H(a); [Z(a, beta)]``.

    Strictly reduces 2Q count by 1 per match, preserves T-count and exact scalar (0 global phase),
    and runs in O(|ops|) time with bounded lookahead.
    """
    ops = circ.ops
    if len(ops) < 3 or not any(op.kind == "CZ" for op in ops):
        return circ, False

    wire_ops = _build_wire_ops_index(ops)
    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    locked_ops: Set[int] = set()
    changed = False

    for i1, op1 in enumerate(ops):
        if i1 in locked_ops or op1.kind != "CZ" or op1.cond is not None:
            continue
        w0, w1 = op1.wire, op1.other
        matched = False
        for a, b in ((w0, w1), (w1, w0)):
            a_list = wire_ops[a]
            pa = bisect_left(a_list, i1)
            if pa >= len(a_list) or a_list[pa] != i1:
                continue
            # Scan at most 6 ops ahead on wire `a`: Z(a)* -> H(a) -> Z(a)* -> CZ(a, b)
            alpha = Fraction(0)
            beta = Fraction(0)
            h_idx = -1
            i2 = -1
            mid_a_idxs: List[int] = []
            valid = True
            for p in range(pa + 1, min(len(a_list), pa + 8)):
                idx = a_list[p]
                if idx in locked_ops:
                    valid = False
                    break
                g = ops[idx]
                if g.cond is not None or not g.phase.is_const():
                    valid = False
                    break
                if g.kind == "Z":
                    mid_a_idxs.append(idx)
                    if h_idx < 0:
                        alpha = (alpha + g.phase.offset) % 2
                    else:
                        beta = (beta + g.phase.offset) % 2
                elif g.kind == "H" and h_idx < 0:
                    h_idx = idx
                    mid_a_idxs.append(idx)
                elif g.kind == "CZ" and h_idx >= 0 and {g.wire, g.other} == {a, b}:
                    i2 = idx
                    break
                else:
                    valid = False
                    break
            if not valid or h_idx < 0 or i2 < 0:
                continue

            # Verify all ops on `b` strictly in (i1, i2) are unconditional Z-diagonal not touching `a`
            b_list = wire_ops[b]
            pb0 = bisect_right(b_list, i1)
            pb1 = bisect_left(b_list, i2)
            if pb1 - pb0 > 64:
                continue
            b_ok = True
            b_span_idxs: List[int] = [i1, i2]
            for k in range(pb0, pb1):
                b_idx = b_list[k]
                if b_idx in locked_ops:
                    b_ok = False
                    break
                gb = ops[b_idx]
                if gb.cond is not None or not _is_z_diag_on_wire(gb, b):
                    b_ok = False
                    break
                if a in _op_wires(gb):
                    b_ok = False
                    break
                b_span_idxs.append(b_idx)
            if not b_ok:
                continue

            rep: List[LMOp] = []
            pre_a = (alpha - Fraction(1, 2)) % 2
            if pre_a != 0:
                rep.append(LMOp("Z", a, "", AffinePhase(pre_a), None))
            rep.append(LMOp("Z", b, "", AffinePhase(Fraction(3, 2)), None))
            rep.append(LMOp("CX", b, a))
            rep.append(LMOp("Z", a, "", AffinePhase(Fraction(1, 2)), None))
            rep.append(LMOp("H", a))
            if beta != 0:
                rep.append(LMOp("Z", a, "", AffinePhase(beta), None))

            del_here = {i1, i2, *mid_a_idxs}
            delete_indices.update(del_here)
            locked_ops.update(del_here)
            locked_ops.update(b_span_idxs)
            insert_at[h_idx] = rep
            changed = True
            matched = True
            _record_trace(
                trace,
                "g4_cz_h_cz_local_comp",
                {"a": a, "b": b, "alpha": str(alpha), "beta": str(beta)},
            )
            break
        if matched:
            continue

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for i, op in enumerate(ops):
        if i in insert_at:
            new_ops.extend(insert_at[i])
        if i not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops), True


# ---------------------------------------------------------------------------
# Public Entry Point 1: G4
# ---------------------------------------------------------------------------

def pass_postselect_lcu_and_teleport(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    allow_active_mbu: bool = True,
) -> Tuple[LinearMapCircuit, bool]:
    """G4: Closed scalar contraction, F_2 syndrome contraction, boundary COPY, LCU, MBQC/teleport, and Toffoli-to-MBU."""
    cur = circ
    any_changed = False

    for _round in range(16):
        round_changed = False

        if allow_active_mbu:
            cur, ch = _rewrite_clean_toffoli_to_mbu(cur, trace, allow_active_mbu=True)
            round_changed = round_changed or ch

        cur, ch = _local_boundary_and_cancel(cur, trace)
        round_changed = round_changed or ch

        cur, ch = _contract_closed_components(cur, trace)
        round_changed = round_changed or ch

        cur, ch = _contract_f2_syndrome_projection(cur, trace)
        round_changed = round_changed or ch

        cur, ch = _contract_ancilla_phase_gadgets(cur, trace)
        round_changed = round_changed or ch

        cur, ch = _contract_single_ancilla_lcu(cur, trace)
        round_changed = round_changed or ch

        cur, ch = _collapse_postselect_wire_bends(cur, trace)
        round_changed = round_changed or ch

        cur, ch = _collapse_cz_h_cz_triangles(cur, trace)
        round_changed = round_changed or ch

        cur, ch = _collapse_cptp_teleport_and_mbqc(cur, trace)
        round_changed = round_changed or ch

        if round_changed:
            any_changed = True
        else:
            break

    return cur, any_changed


# ---------------------------------------------------------------------------
# Public Entry Point 2: G5 - Unitary Island LuWu (G33) Co-Optimization
# ---------------------------------------------------------------------------

def _island_cost_key(st: Dict[str, Any]) -> Tuple[int, int, int, int]:
    return (
        int(st["t_count"]),
        int(st["two_qubit"]),
        int(st["depth_2q"]),
        int(st["total_quantum_gates"]),
    )


def _optimize_pure_unitary_island(
    sub_ops: Sequence[LMOp],
    island_wires: Tuple[str, ...],
    *,
    gen_id: int,
    regime: str,
) -> Optional[Tuple[Tuple[LMOp, ...], Fraction, str]]:
    """Compile a pure unitary island via native LuWu (G33) (or PyZX fallback) with strict acceptance guard.

    Returns `(new_ops, global_phase_correction_pi, backend_tag)` if accepted, else None.
    """
    sub_circ = LinearMapCircuit(
        inputs=island_wires,
        ops=tuple(sub_ops),
        outputs=island_wires,
        regime="isometry",
    )
    st_old = compute_stats(sub_circ)
    if st_old["two_qubit"] < 1:
        return None

    try:
        pyzx_c = to_pyzx_circuit(sub_circ)
    except Exception:
        return None

    opt_pyzx: Optional[zx.Circuit] = None
    backend_tag = ""

    if HAS_NATIVE_BACKEND and compile_unitary is not None:
        try:
            res = compile_unitary(pyzx_c, gen=gen_id, return_trace=False, require_native=True)
            if (
                res.get("verified", False)
                and res.get("exact_phases", True)
                and res.get("circuit") is not None
            ):
                opt_pyzx = res["circuit"]
                backend_tag = f"luwu_g{gen_id}"
        except Exception:
            opt_pyzx = None

    if opt_pyzx is None:
        # Graceful pure-Python fallback when native .so is not compiled (e.g. Windows).
        # Note: PyZX's `basic_optimization` has a known bug on XPhase gates, so we lower
        # XPhase(q, p) -> HAD(q); ZPhase(q, p); HAD(q) before invoking it with do_swaps=False.
        if len(sub_ops) > 2000:
            return None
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
            return None

    try:
        opt_sub = from_pyzx_circuit(opt_pyzx, wire_names=island_wires, initial_zero=False)
        # Re-fold any H-Z(p)-H back into X(p) cleanly before cost comparison
        opt_sub, _ = _local_boundary_and_cancel(opt_sub, None)
    except Exception:
        return None

    st_new = compute_stats(opt_sub)
    key_old = _island_cost_key(st_old)
    key_new = _island_cost_key(st_new)

    if not (key_new < key_old):
        return None
    # Guard against T-count reduction causing excessive 2Q explosion
    if st_new["t_count"] > st_old["t_count"]:
        return None
    if st_new["t_count"] == st_old["t_count"] and st_new["two_qubit"] > st_old["two_qubit"]:
        return None
    if st_new["t_count"] < st_old["t_count"] and st_new["two_qubit"] > st_old["two_qubit"] + 4 * (st_old["t_count"] - st_new["t_count"]):
        return None

    # Exact global-phase alignment on islands up to 14q so exact_scalar=True is preserved
    # (<=5q uses full matrix verify_linear_map_exact; 6..14q uses O(n*2^n) single-ket alignment)
    gp_corr = Fraction(0)
    if len(island_wires) <= 5 and regime in ("postselect", "isometry", "auto"):
        try:
            ver = verify_linear_map_exact(sub_circ, opt_sub, exact_scalar=False, atol=1e-10)
            if not ver["equivalent"]:
                return None
            gp_rad = float(ver["global_phase_rad"])
            if abs(gp_rad) > 1e-12:
                snapped = snap_angle_to_fraction(gp_rad, max_denom=10**12, tol=1e-13)
                if abs(float(snapped) * math.pi - gp_rad) > 1e-10:
                    return None
                gp_corr = (-snapped) % 2
        except Exception:
            return None
    elif len(island_wires) <= 14 and regime in ("postselect", "isometry", "auto"):
        try:
            from ._evo_f5_unitary_alg import _align_global_phase_ket

            gp_aligned = _align_global_phase_ket(island_wires, sub_ops, opt_sub.ops)
            if gp_aligned is None:
                return None
            gp_corr = gp_aligned
        except Exception:
            return None

    return opt_sub.ops, gp_corr, backend_tag


def pass_unitary_island(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    gen_id: int = 33,
    max_island_qubits: int = 256,
) -> Tuple[LinearMapCircuit, bool]:
    """G5: Maximal DAG-convex pure unitary island extraction & LuWu (G33) co-optimization."""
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

        # Maximal contiguous pure-unitary run [start, end)
        start = i
        while i < n_ops and _is_pure_unitary_op(ops[i]):
            i += 1
        end = i
        run = ops[start:end]

        if len(run) < 4:
            new_ops.extend(run)
            continue

        # Split contiguous unitary run into wire-connected components via Union-Find (O(|run| alpha(n)))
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
                new_ops.extend(c_ops)
                continue
            if not any(o.kind in _UNITARY_2Q_KINDS for o in c_ops):
                new_ops.extend(c_ops)
                continue

            opt_res = _optimize_pure_unitary_island(
                c_ops,
                c_wires,
                gen_id=gen_id,
                regime=circ.regime,
            )
            if opt_res is not None:
                opt_ops, gp_corr, backend_tag = opt_res
                new_ops.extend(opt_ops)
                if gp_corr != 0:
                    scalar = scalar.add_phase(gp_corr)
                changed = True
                _record_trace(
                    trace,
                    "g5_unitary_island_opt",
                    {
                        "backend": backend_tag,
                        "qubits": len(c_wires),
                        "ops_before": len(c_ops),
                        "ops_after": len(opt_ops),
                    },
                )
            else:
                new_ops.extend(c_ops)

    if not changed:
        return circ, False
    return _rebuild_circuit(circ, new_ops, scalar=scalar), True


# ---------------------------------------------------------------------------
# Public Entry Point 3: G6 - Active Constant-Depth Dynamic Compression
# ---------------------------------------------------------------------------

def _emit_const_depth_ghz_prep(
    wires: Sequence[str],
    alloc: _NameAllocator,
) -> List[LMOp]:
    """Alg 4A-1: Exact 2Q-depth = 2, peak_qubits = k streaming GHZ preparation on `wires` (k >= 4).

    Uses only (k - 3) bridge ancillas closed immediately one-by-one so peak live qubits == k!
    """
    k = len(wires)
    assert k >= 4
    out: List[LMOp] = []
    # Left Bell pair (q_0, q_1): L1 CX(q_0, q_1) -> w_2q[q_0]=1, w_2q[q_1]=1
    out.append(LMOp("PX", wires[0], "", _ZERO_PHASE, None))
    out.append(LMOp("PZ", wires[1], "", _ZERO_PHASE, None))
    out.append(LMOp("CX", wires[0], wires[1]))

    r_bits: List[str] = []
    # Stream (k - 3) bridge ancillas a_0 .. a_{k-4}:
    #   L1: CX(q_{j+2}, a_j) -> w_2q[q_{j+2}]=1, w_2q[a_j]=1
    #   L2: CX(q_{j+1}, a_j) -> w_2q[q_{j+1}]=2, w_2q[a_j]=2
    #   MZ(a_j, r_j) -> immediately closes a_j!
    for j in range(k - 3):
        qj1 = wires[j + 1]
        qj2 = wires[j + 2]
        aj = alloc.fresh_wire("_ghz_a")
        rj = alloc.fresh_bit("_ghz_r")
        out.append(LMOp("PX", qj2, "", _ZERO_PHASE, None))
        out.append(LMOp("PZ", aj, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", qj2, aj))
        out.append(LMOp("CX", qj1, aj))
        out.append(LMOp("MZ", aj, rj))
        r_bits.append(rj)

    # Right end q_{k-1}: L2 CX(q_{k-2}, q_{k-1}) -> w_2q[q_{k-2}]=2, w_2q[q_{k-1}]=2
    out.append(LMOp("PZ", wires[k - 1], "", _ZERO_PHASE, None))
    out.append(LMOp("CX", wires[k - 2], wires[k - 1]))

    # Parallel prefix-XOR Pauli-X corrections
    prefix_bits: List[str] = []
    for j in range(k - 3):
        prefix_bits.append(r_bits[j])
        fset = frozenset(prefix_bits)
        out.append(LMOp("X", wires[j + 2], "", AffinePhase(Fraction(0), fset), None))
    out.append(LMOp("X", wires[k - 1], "", AffinePhase(Fraction(0), frozenset(prefix_bits)), None))
    return out


def _emit_const_depth_phase_gadget(
    wires: Sequence[str],
    theta: Fraction,
    alloc: _NameAllocator,
) -> List[LMOp]:
    r"""Alg 4B: Exact 2Q-depth = 3, 0-extra-T, peak_qubits = n + 4 streaming Z^{\otimes n}(theta) (n >= 4)."""
    n = len(wires)
    assert n >= 4
    out: List[LMOp] = []

    u0 = alloc.fresh_wire("_pg_u")
    u_prev = alloc.fresh_wire("_pg_u")  # u_1
    out.append(LMOp("PX", u0, "", _ZERO_PHASE, None))
    out.append(LMOp("PZ", u_prev, "", _ZERO_PHASE, None))
    out.append(LMOp("CX", u0, u_prev))  # u0:1, u_1:1

    g_bits: List[str] = []
    m_bits: List[str] = []

    # Stream j = 0 .. n - 4: bridge u_{j+1} (u_prev) and u_{j+2} (u_next) via a_j,
    # then immediately finish and measure u_{j+1} with q_{j+1}!
    for j in range(n - 3):
        u_next = alloc.fresh_wire("_pg_u")  # u_{j+2}
        aj = alloc.fresh_wire("_pg_a")
        gj = alloc.fresh_bit("_pg_g")
        out.append(LMOp("PX", u_next, "", _ZERO_PHASE, None))
        out.append(LMOp("PZ", aj, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u_next, aj))   # u_{j+2}:1, aj:1
        out.append(LMOp("CX", u_prev, aj))   # u_{j+1}:2, aj:2
        out.append(LMOp("MZ", aj, gj))       # closes aj immediately!

        # Finish u_{j+1}: apply GHZ prefix correction g_0^...^g_{j-1} (none for j==0!), H, CX(q_{j+1}, u_{j+1}), MZ
        if g_bits:
            out.append(LMOp("X", u_prev, "", AffinePhase(Fraction(0), frozenset(g_bits)), None))
        out.append(LMOp("H", u_prev))
        out.append(LMOp("CX", wires[j + 1], u_prev))  # depth_2q = 3!
        mj = alloc.fresh_bit("_pg_m")
        out.append(LMOp("MZ", u_prev, mj))            # closes u_{j+1} immediately!
        m_bits.append(mj)

        g_bits.append(gj)
        u_prev = u_next

    # Right end: u_{n-2} (u_prev) paired with u_{n-1} (u_last) in L2
    u_last = alloc.fresh_wire("_pg_u")
    out.append(LMOp("PZ", u_last, "", _ZERO_PHASE, None))
    out.append(LMOp("CX", u_prev, u_last))  # u_{n-2}:2, u_{n-1}:2

    g_fset = frozenset(g_bits)
    # Finish u_{n-2}
    if g_fset:
        out.append(LMOp("X", u_prev, "", AffinePhase(Fraction(0), g_fset), None))
    out.append(LMOp("H", u_prev))
    out.append(LMOp("CX", wires[n - 2], u_prev))
    m_prev = alloc.fresh_bit("_pg_m")
    out.append(LMOp("MZ", u_prev, m_prev))
    m_bits.append(m_prev)

    # Finish u_{n-1}
    if g_fset:
        out.append(LMOp("X", u_last, "", AffinePhase(Fraction(0), g_fset), None))
    out.append(LMOp("H", u_last))
    out.append(LMOp("CX", wires[n - 1], u_last))
    m_last = alloc.fresh_bit("_pg_m")
    out.append(LMOp("MZ", u_last, m_last))
    m_bits.append(m_last)

    # Hub u_0: H(u_0); CX(q_0, u_0); X(u_0, XOR(m_1..m_{n-1})); Z(u_0, theta); MX(u_0, r); Z(q_j, r)
    out.append(LMOp("H", u0))
    out.append(LMOp("CX", wires[0], u0))
    out.append(LMOp("X", u0, "", AffinePhase(Fraction(0), frozenset(m_bits)), None))
    out.append(LMOp("Z", u0, "", AffinePhase(theta % 2), None))
    r_bit = alloc.fresh_bit("_pg_r")
    out.append(LMOp("MX", u0, r_bit))
    r_ph = AffinePhase(Fraction(0), frozenset({r_bit}))
    for w in wires:
        out.append(LMOp("Z", w, "", r_ph, None))

    return out


def _emit_const_depth_star_fanout(
    ctrl: str,
    targets: Sequence[str],
    gate_kind: str,
    alloc: _NameAllocator,
) -> List[LMOp]:
    """Alg 4A-2: Exact 2Q-depth = 3, peak_qubits = n_live + 3 streaming CNOT-star or CZ-star (k >= 3)."""
    k = len(targets)
    assert k >= 3 and gate_kind in ("CX", "CZ")
    out: List[LMOp] = []

    # Step j = 0: bridge ctrl and u_1 via a_0
    u_prev = alloc.fresh_wire("_st_u")  # u_1
    a0 = alloc.fresh_wire("_st_a")
    r0 = alloc.fresh_bit("_st_r")
    out.append(LMOp("PX", u_prev, "", _ZERO_PHASE, None))
    out.append(LMOp("PZ", a0, "", _ZERO_PHASE, None))
    out.append(LMOp("CX", u_prev, a0))  # u_1:1, a0:1
    out.append(LMOp("CX", ctrl, a0))    # ctrl:2, a0:2
    out.append(LMOp("MZ", a0, r0))      # closes a0!

    # ctrl is now done with bridges; apply its target gate immediately (depth_2q = 3!)
    out.append(LMOp(gate_kind, ctrl, targets[0]))

    r_bits: List[str] = [r0]
    s_bits: List[str] = []

    # Stream j = 1 .. k - 3: bridge u_j (u_prev) and u_{j+1} (u_next) via a_j,
    # then sync, apply target gate, and MX-close u_j immediately!
    for j in range(1, k - 2):
        u_next = alloc.fresh_wire("_st_u")  # u_{j+1}
        aj = alloc.fresh_wire("_st_a")
        rj = alloc.fresh_bit("_st_r")
        out.append(LMOp("PX", u_next, "", _ZERO_PHASE, None))
        out.append(LMOp("PZ", aj, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u_next, aj))  # u_{j+1}:1, aj:1
        out.append(LMOp("CX", u_prev, aj))  # u_j:2, aj:2
        out.append(LMOp("MZ", aj, rj))      # closes aj!

        # Sync u_j with r_0^...^r_{j-1}, apply CX/CZ(u_j, targets[j]), close via MX
        out.append(LMOp("X", u_prev, "", AffinePhase(Fraction(0), frozenset(r_bits)), None))
        out.append(LMOp(gate_kind, u_prev, targets[j]))
        sj = alloc.fresh_bit("_st_s")
        out.append(LMOp("MX", u_prev, sj))
        s_bits.append(sj)

        r_bits.append(rj)
        u_prev = u_next

    # Right end: pair u_{k-2} (u_prev) with u_{k-1} (u_last) in L2
    u_last = alloc.fresh_wire("_st_u")
    out.append(LMOp("PZ", u_last, "", _ZERO_PHASE, None))
    out.append(LMOp("CX", u_prev, u_last))  # u_{k-2}:2, u_{k-1}:2

    r_fset = frozenset(r_bits)
    # Finish u_{k-2}
    out.append(LMOp("X", u_prev, "", AffinePhase(Fraction(0), r_fset), None))
    out.append(LMOp(gate_kind, u_prev, targets[k - 2]))
    s_prev = alloc.fresh_bit("_st_s")
    out.append(LMOp("MX", u_prev, s_prev))
    s_bits.append(s_prev)

    # Finish u_{k-1}
    out.append(LMOp("X", u_last, "", AffinePhase(Fraction(0), r_fset), None))
    out.append(LMOp(gate_kind, u_last, targets[k - 1]))
    s_last = alloc.fresh_bit("_st_s")
    out.append(LMOp("MX", u_last, s_last))
    s_bits.append(s_last)

    # Single parallel Z correction on ctrl
    out.append(LMOp("Z", ctrl, "", AffinePhase(Fraction(0), frozenset(s_bits)), None))
    return out


def _emit_const_depth_cnot_staircase(
    wires: Sequence[str],
    alloc: _NameAllocator,
) -> List[LMOp]:
    """Alg 4A-3: Exact 2Q-depth = 3, peak_qubits = n_live + 2 streaming unitary CNOT staircase."""
    n = len(wires)
    assert n >= 4
    out: List[LMOp] = []
    m_bits: List[str] = []
    r_bits: List[str] = []

    for j in range(n - 1):
        aj = alloc.fresh_wire("_sc_a")
        bj = alloc.fresh_wire("_sc_b")
        rj = alloc.fresh_bit("_sc_r")
        mj = alloc.fresh_bit("_sc_m")
        out.append(LMOp("PX", aj, "", _ZERO_PHASE, None))
        out.append(LMOp("PZ", bj, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", aj, bj))          # L1: aj=1, bj=1
        out.append(LMOp("CX", bj, wires[j + 1]))  # L2: bj=2, q_{j+1}=2
        out.append(LMOp("MX", bj, rj))          # closes bj immediately!
        out.append(LMOp("CX", wires[j], aj))    # L3: q_j=2/3, aj=2/3
        out.append(LMOp("MZ", aj, mj))          # closes aj immediately!
        r_bits.append(rj)
        m_bits.append(mj)

    # Prefix-XOR Pauli-X corrections on q_1..q_{n-1}
    prefix: List[str] = []
    for j in range(n - 1):
        prefix.append(m_bits[j])
        out.append(LMOp("X", wires[j + 1], "", AffinePhase(Fraction(0), frozenset(prefix)), None))

    # Local Pauli-Z corrections on q_0..q_{n-2}
    for j in range(n - 1):
        out.append(LMOp("Z", wires[j], "", AffinePhase(Fraction(0), frozenset({r_bits[j]})), None))

    return out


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


def _pass_active_ghz_prep(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    min_fanout: int,
) -> Tuple[LinearMapCircuit, bool]:
    """Alg 4A-1: Detect |0>-rooted GHZ prep trees (size >= min_fanout, depth_2q > 2) -> 2Q-depth = 2."""
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < min_fanout:
        return circ, False

    threshold = max(min_fanout, 4)

    # Track wires currently in fresh clean state:
    #   "Z0": freshly prepared PZ(w, 0) with no subsequent ops
    #   "X0": freshly prepared PX(w, 0) or PZ(w, 0); H(w) with no subsequent ops (GHZ root candidate)
    #   "GHZ": belongs to a GHZ tree rooted at root_of[w]
    state: Dict[str, str] = {}
    prep_idx: Dict[str, int] = {}
    root_of: Dict[str, str] = {}
    tree_wires: Dict[str, List[str]] = {}
    tree_ops: Dict[str, List[int]] = {}
    tree_frozen: Set[str] = set()

    for i, op in enumerate(ops):
        k = op.kind
        if k == "PZ" and op.cond is None and op.phase.is_zero():
            state[op.wire] = "Z0"
            prep_idx[op.wire] = i
            continue
        if k == "PX" and op.cond is None and op.phase.is_zero():
            state[op.wire] = "X0"
            prep_idx[op.wire] = i
            root_of[op.wire] = op.wire
            tree_wires[op.wire] = [op.wire]
            tree_ops[op.wire] = [i]
            continue
        if k == "H" and op.cond is None and state.get(op.wire) == "Z0":
            state[op.wire] = "X0"
            root_of[op.wire] = op.wire
            tree_wires[op.wire] = [op.wire]
            tree_ops[op.wire] = [prep_idx[op.wire], i]
            continue
        if k == "CX" and op.cond is None:
            c, t = op.wire, op.other
            sc = state.get(c)
            st = state.get(t)
            if sc in ("X0", "GHZ") and st == "Z0":
                r = root_of[c]
                if r not in tree_frozen:
                    state[c] = "GHZ"
                    state[t] = "GHZ"
                    root_of[t] = r
                    tree_wires[r].append(t)
                    tree_ops[r].append(prep_idx[t])
                    tree_ops[r].append(i)
                    continue
        # Any other op touches its wires -> freeze any associated GHZ tree!
        for w in _op_wires(op):
            r = root_of.get(w)
            if r is not None:
                tree_frozen.add(r)
            state[w] = "DIRTY"

    # Collect qualifying trees
    alloc = _NameAllocator(circ)
    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    changed = False

    for r, ws in tree_wires.items():
        if len(ws) < threshold:
            continue
        t_idxs = sorted(set(tree_ops[r]))
        orig_d2q = _local_2q_depth([ops[i] for i in t_idxs])
        if orig_d2q <= 2:
            continue
        # Anchor at the last op of the tree: since no other ops touched ws before t_idxs[-1],
        # all ws are cleanly prepared right here before any downstream ops!
        anchor = t_idxs[-1]
        rep = _emit_const_depth_ghz_prep(ws, alloc)
        delete_indices.update(t_idxs)
        insert_at[anchor] = rep
        changed = True
        _record_trace(
            trace,
            "g6_const_depth_ghz_prep",
            {"size": len(ws), "orig_depth_2q": orig_d2q, "new_depth_2q": 2},
        )

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for i, op in enumerate(ops):
        if i in insert_at:
            new_ops.extend(insert_at[i])
        if i not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops), True


def _pass_active_phase_gadgets(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    min_fanout: int,
) -> Tuple[LinearMapCircuit, bool]:
    """Alg 4B: Detect weight-n Z phase gadgets (ladders, stars, trees; n >= min_fanout) -> 2Q-depth = 3."""
    ops = circ.ops
    n_ops = len(ops)
    threshold = max(min_fanout, 4)
    if n_ops < 2 * (threshold - 1) + 1:
        return circ, False

    alloc = _NameAllocator(circ)
    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    claimed: List[bool] = [False] * n_ops
    changed = False

    i = 0
    while i < n_ops:
        op = ops[i]
        if (
            claimed[i]
            or op.kind != "Z"
            or op.cond is not None
            or not op.phase.is_const()
            or op.phase.offset == 0
        ):
            i += 1
            continue

        hub = op.wire
        theta = op.phase.offset

        # Mode 1: Exact mirror expansion around i: ops[left] == ops[right] is unconditional CX(c, t)
        parity_set: Set[str] = {hub}
        parity_order: List[str] = [hub]
        left = i - 1
        right = i + 1
        while left >= 0 and right < n_ops and not claimed[left] and not claimed[right]:
            gl = ops[left]
            gr = ops[right]
            if (
                gl.kind == "CX"
                and gr.kind == "CX"
                and gl.cond is None
                and gr.cond is None
                and gl.wire == gr.wire
                and gl.other == gr.other
            ):
                if gl.other in parity_set:
                    if gl.wire in parity_set:
                        parity_set.remove(gl.wire)
                    else:
                        parity_set.add(gl.wire)
                        parity_order.append(gl.wire)
                    left -= 1
                    right += 1
                    continue
            break

        best_l = left + 1
        best_r = right - 1
        best_parity = list(dict.fromkeys(w for w in reversed(parity_order) if w in parity_set))

        # Mode 2: Star-ordered CX(*, hub) where compute and uncompute may be in ANY order
        if len(best_parity) < threshold:
            l_star = i - 1
            l_ctrls: List[str] = []
            l_seen: Set[str] = set()
            while l_star >= 0 and not claimed[l_star]:
                gl = ops[l_star]
                if gl.kind == "CX" and gl.cond is None and gl.other == hub and gl.wire not in l_seen:
                    l_seen.add(gl.wire)
                    l_ctrls.append(gl.wire)
                    l_star -= 1
                else:
                    break
            r_star = i + 1
            r_seen: Set[str] = set()
            while r_star < n_ops and not claimed[r_star] and len(r_seen) < len(l_seen):
                gr = ops[r_star]
                if gr.kind == "CX" and gr.cond is None and gr.other == hub and gr.wire in l_seen and gr.wire not in r_seen:
                    r_seen.add(gr.wire)
                    r_star += 1
                else:
                    break
            if len(r_seen) == len(l_seen) and (len(l_seen) + 1) >= threshold:
                best_l = l_star + 1
                best_r = r_star - 1
                best_parity = list(reversed(l_ctrls)) + [hub]

        if len(best_parity) >= threshold:
            span = ops[best_l : best_r + 1]
            orig_d2q = _local_2q_depth(span)
            if orig_d2q > 3:
                rep = _emit_const_depth_phase_gadget(best_parity, theta, alloc)
                for k in range(best_l, best_r + 1):
                    claimed[k] = True
                    delete_indices.add(k)
                insert_at[best_l] = rep
                changed = True
                _record_trace(
                    trace,
                    "g6_const_depth_phase_gadget",
                    {"weight": len(best_parity), "theta": str(theta), "orig_depth_2q": orig_d2q, "new_depth_2q": 3},
                )
                i = best_r + 1
                continue
        i += 1

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in insert_at:
            new_ops.extend(insert_at[idx])
        if idx not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops), True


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


def _emit_const_depth_cp_star(
    hub: str,
    target_angles: Sequence[Tuple[str, Fraction]],
    alloc: _NameAllocator,
    hub_depth: int = 0,
) -> List[LMOp]:
    """Alg 4C: Constant-2Q-depth (local D2Q = 4, pipelined +2 on t_0..t_{k-2}) CP/ZZ-phase star.

    Replaces ``k`` 2-qubit ZZ-phase gadgets ``CX(hub, t_j); Z(t_j, phi_j); CX(hub, t_j)``
    (unitary 2Q-depth ``2k``) with exact constant-depth parallel execution, ZERO extra T gates,
    and streaming peak ancillas ``<= n_live + 3`` for arbitrary ``k >= 3``.
    """
    k = len(target_angles)
    assert k >= 3
    out: List[LMOp] = []
    s_bits: List[str] = []

    def _finish_copy(u: str, targ: str, phi: Fraction, sync_bits: Sequence[str]) -> None:
        if sync_bits:
            out.append(LMOp("X", u, "", AffinePhase(Fraction(0), frozenset(sync_bits)), None))
        out.append(LMOp("CX", targ, u))
        out.append(LMOp("Z", u, "", AffinePhase(phi % 2), None))
        sj = alloc.fresh_bit("_cp_s")
        out.append(LMOp("MX", u, sj))
        out.append(LMOp("Z", targ, "", AffinePhase(Fraction(0), frozenset({sj})), None))
        s_bits.append(sj)

    def _finish_hub(targ: str, phi: Fraction) -> None:
        out.append(LMOp("CX", hub, targ))
        out.append(LMOp("Z", targ, "", AffinePhase(phi % 2), None))
        out.append(LMOp("CX", hub, targ))

    # Last target executes directly on `hub` (saves 1 ancilla + 1 measurement, keeps +2 pipeline on t_0..t_{k-2})
    hub_t, hub_phi = target_angles[k - 1]
    m = k - 1  # ancilla copies u_0 .. u_{m-1} needed (m >= 2)

    if hub_depth == 0 and m == 2:
        # k = 3, hd = 0: 0 bridges, 2 meas, peak +1, D2Q = 4
        u0 = alloc.fresh_wire("_cp_u")
        out.append(LMOp("PZ", u0, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", hub, u0))
        _finish_copy(u0, target_angles[0][0], target_angles[0][1], ())
        u1 = alloc.fresh_wire("_cp_u")
        out.append(LMOp("PZ", u1, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", hub, u1))
        _finish_copy(u1, target_angles[1][0], target_angles[1][1], ())
        _finish_hub(hub_t, hub_phi)
        out.append(LMOp("Z", hub, "", AffinePhase(Fraction(0), frozenset(s_bits)), None))
        return out

    if hub_depth == 0 and m == 3:
        # k = 4, hd = 0: 0 bridges, 3 meas, peak +2, D2Q = 4
        u0 = alloc.fresh_wire("_cp_u")
        u1 = alloc.fresh_wire("_cp_u")
        out.append(LMOp("PZ", u0, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", hub, u0))
        out.append(LMOp("PZ", u1, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", hub, u1))
        _finish_copy(u1, target_angles[1][0], target_angles[1][1], ())
        u2 = alloc.fresh_wire("_cp_u")
        out.append(LMOp("PZ", u2, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u0, u2))
        _finish_copy(u0, target_angles[0][0], target_angles[0][1], ())
        _finish_copy(u2, target_angles[2][0], target_angles[2][1], ())
        _finish_hub(hub_t, hub_phi)
        out.append(LMOp("Z", hub, "", AffinePhase(Fraction(0), frozenset(s_bits)), None))
        return out

    if hub_depth == 0 and m == 4:
        # k = 5, hd = 0: 1 bridge, 5 meas, peak +2, D2Q = 4 (t_0..t_3 at d=3, t_4 at d=4)
        u0 = alloc.fresh_wire("_cp_u")
        u2 = alloc.fresh_wire("_cp_u")
        out.append(LMOp("PZ", u0, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", hub, u0))
        out.append(LMOp("PZ", u2, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u0, u2))
        _finish_copy(u0, target_angles[0][0], target_angles[0][1], ())
        _finish_copy(u2, target_angles[1][0], target_angles[1][1], ())
        u1 = alloc.fresh_wire("_cp_u")
        a0 = alloc.fresh_wire("_cp_a")
        r0 = alloc.fresh_bit("_cp_r")
        out.append(LMOp("PX", u1, "", _ZERO_PHASE, None))
        out.append(LMOp("PZ", a0, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u1, a0))
        out.append(LMOp("CX", hub, a0))
        out.append(LMOp("MZ", a0, r0))
        u3 = alloc.fresh_wire("_cp_u")
        out.append(LMOp("PZ", u3, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u1, u3))
        _finish_copy(u1, target_angles[2][0], target_angles[2][1], (r0,))
        _finish_copy(u3, target_angles[3][0], target_angles[3][1], (r0,))
        _finish_hub(hub_t, hub_phi)
        out.append(LMOp("Z", hub, "", AffinePhase(Fraction(0), frozenset(s_bits)), None))
        return out

    if (hub_depth >= 1 and m == 2) or (hub_depth >= 2 and m in (3, 4)):
        # Single-bridge binary-tree clone (peak +2, 1+m meas, pipelined +2 on t_0..t_{m-1})
        u0 = alloc.fresh_wire("_cp_u")
        a0 = alloc.fresh_wire("_cp_a")
        r0 = alloc.fresh_bit("_cp_r")
        out.append(LMOp("PX", u0, "", _ZERO_PHASE, None))
        out.append(LMOp("PZ", a0, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u0, a0))
        out.append(LMOp("CX", hub, a0))
        out.append(LMOp("MZ", a0, r0))
        rb = (r0,)
        if m == 2:
            u1 = alloc.fresh_wire("_cp_u")
            out.append(LMOp("PZ", u1, "", _ZERO_PHASE, None))
            out.append(LMOp("CX", u0, u1))
            _finish_copy(u0, target_angles[0][0], target_angles[0][1], rb)
            _finish_copy(u1, target_angles[1][0], target_angles[1][1], rb)
        elif m == 3:
            u1 = alloc.fresh_wire("_cp_u")
            out.append(LMOp("PZ", u1, "", _ZERO_PHASE, None))
            out.append(LMOp("CX", u0, u1))
            _finish_copy(u1, target_angles[1][0], target_angles[1][1], rb)
            u2 = alloc.fresh_wire("_cp_u")
            out.append(LMOp("PZ", u2, "", _ZERO_PHASE, None))
            out.append(LMOp("CX", u0, u2))
            _finish_copy(u0, target_angles[0][0], target_angles[0][1], rb)
            _finish_copy(u2, target_angles[2][0], target_angles[2][1], rb)
        else:  # m == 4
            u1 = alloc.fresh_wire("_cp_u")
            out.append(LMOp("PZ", u1, "", _ZERO_PHASE, None))
            out.append(LMOp("CX", u0, u1))
            u2 = alloc.fresh_wire("_cp_u")
            out.append(LMOp("PZ", u2, "", _ZERO_PHASE, None))
            out.append(LMOp("CX", u0, u2))
            _finish_copy(u0, target_angles[0][0], target_angles[0][1], rb)
            _finish_copy(u2, target_angles[2][0], target_angles[2][1], rb)
            u3 = alloc.fresh_wire("_cp_u")
            out.append(LMOp("PZ", u3, "", _ZERO_PHASE, None))
            out.append(LMOp("CX", u1, u3))
            _finish_copy(u1, target_angles[1][0], target_angles[1][1], rb)
            _finish_copy(u3, target_angles[3][0], target_angles[3][1], rb)
        _finish_hub(hub_t, hub_phi)
        out.append(LMOp("Z", hub, "", AffinePhase(Fraction(0), frozenset(s_bits)), None))
        return out

    # General streaming parity-stitch for arbitrary m >= 2 (k up to 1024+): peak +3, local D2Q = 4
    u_prev = alloc.fresh_wire("_cp_u")
    a0 = alloc.fresh_wire("_cp_a")
    r0 = alloc.fresh_bit("_cp_r")
    out.append(LMOp("PX", u_prev, "", _ZERO_PHASE, None))
    out.append(LMOp("PZ", a0, "", _ZERO_PHASE, None))
    out.append(LMOp("CX", u_prev, a0))
    out.append(LMOp("CX", hub, a0))
    out.append(LMOp("MZ", a0, r0))
    r_bits: List[str] = [r0]

    for j in range(0, m - 2):
        u_next = alloc.fresh_wire("_cp_u")
        aj = alloc.fresh_wire("_cp_a")
        rj = alloc.fresh_bit("_cp_r")
        out.append(LMOp("PX", u_next, "", _ZERO_PHASE, None))
        out.append(LMOp("PZ", aj, "", _ZERO_PHASE, None))
        out.append(LMOp("CX", u_next, aj))
        out.append(LMOp("CX", u_prev, aj))
        out.append(LMOp("MZ", aj, rj))
        _finish_copy(u_prev, target_angles[j][0], target_angles[j][1], r_bits)
        r_bits.append(rj)
        u_prev = u_next

    u_last = alloc.fresh_wire("_cp_u")
    out.append(LMOp("PZ", u_last, "", _ZERO_PHASE, None))
    out.append(LMOp("CX", u_prev, u_last))
    _finish_copy(u_prev, target_angles[m - 2][0], target_angles[m - 2][1], r_bits)
    _finish_copy(u_last, target_angles[m - 1][0], target_angles[m - 1][1], r_bits)
    _finish_hub(hub_t, hub_phi)
    out.append(LMOp("Z", hub, "", AffinePhase(Fraction(0), frozenset(s_bits)), None))
    return out


def _pass_active_cp_star(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    min_fanout: int,
) -> Tuple[LinearMapCircuit, bool]:
    """Alg 4C: Detect DAG-aware interleaved controlled-phase / ZZ-phase stars -> constant 2Q-depth."""
    ops = circ.ops
    n_ops = len(ops)
    cp_threshold = max(3, min_fanout - 1)
    if n_ops < 3 * cp_threshold:
        return circ, False

    wire_ops = _build_wire_ops_index(ops)

    # 1. Extract non-overlapping 2-qubit ZZ-phase gadgets: CX(u, v); Z(v, phi); CX(u, v)
    #    (with only Z-diagonal ops on u in (i1, i2) not touching v).
    gadgets: List[Tuple[int, int, int, str, str, Fraction]] = []
    op_to_gid: Dict[int, int] = {}
    used_g_ops: Set[int] = set()

    for i1, op1 in enumerate(ops):
        if i1 in used_g_ops or op1.kind != "CX" or op1.cond is not None:
            continue
        u, v = op1.wire, op1.other
        v_list = wire_ops[v]
        pv = bisect_left(v_list, i1)
        if pv + 2 >= len(v_list):
            continue
        im = v_list[pv + 1]
        i2 = v_list[pv + 2]
        if im in used_g_ops or i2 in used_g_ops:
            continue
        opm = ops[im]
        op2 = ops[i2]
        if not (
            opm.kind == "Z"
            and opm.cond is None
            and opm.phase.is_const()
            and opm.phase.offset != 0
            and op2.kind == "CX"
            and op2.cond is None
            and op2.wire == u
            and op2.other == v
        ):
            continue
        # Verify u only sees unconditional Z-diag ops not touching v in (i1, i2)
        u_list = wire_ops[u]
        pu0 = bisect_right(u_list, i1)
        pu1 = bisect_left(u_list, i2)
        if pu1 - pu0 > 32:
            continue
        u_ok = True
        for k in range(pu0, pu1):
            gu = ops[u_list[k]]
            if gu.cond is not None or not _is_z_diag_on_wire(gu, u) or v in _op_wires(gu):
                u_ok = False
                break
        if not u_ok:
            continue
        gid = len(gadgets)
        gadgets.append((i1, im, i2, u, v, opm.phase.offset % 2))
        op_to_gid[i1] = gid
        op_to_gid[im] = gid
        op_to_gid[i2] = gid
        used_g_ops.update((i1, im, i2))

    if len(gadgets) < cp_threshold:
        return circ, False

    claimed_g: List[bool] = [False] * len(gadgets)
    locked_ops: Set[int] = set()
    delete_indices: Set[int] = set()
    star_plans: Dict[int, Tuple[str, List[Tuple[str, Fraction]], int]] = {}
    changed = False

    def _target_z_commutes(t: str, lo_ex: int, hi_ex: int, hub: str, skip_ops: Set[int]) -> bool:
        wlist = wire_ops[t]
        p0 = bisect_right(wlist, lo_ex)
        p1 = bisect_left(wlist, hi_ex)
        if p1 - p0 > 128:
            return False
        for k in range(p0, p1):
            idx = wlist[k]
            if idx in skip_ops:
                continue
            g = ops[idx]
            if g.cond is not None or not _is_z_diag_on_wire(g, t) or hub in _op_wires(g):
                return False
        return True

    for g0_id, (g0_i1, _, _, g0_u, g0_v, _) in enumerate(gadgets):
        if claimed_g[g0_id]:
            continue
        best_hub = ""
        best_anchor = -1
        best_kept: List[Tuple[int, str, Fraction]] = []

        for cand_hub in (g0_u, g0_v):
            h_list = wire_ops[cand_hub]
            ph0 = bisect_left(h_list, g0_i1)
            if ph0 >= len(h_list) or h_list[ph0] != g0_i1:
                continue
            cand_list: List[Tuple[int, str, Fraction]] = []
            cand_gids: Set[int] = set()
            seen_targs: Set[str] = set()
            p = ph0
            while p < len(h_list):
                idx = h_list[p]
                if idx in locked_ops:
                    break
                gid = op_to_gid.get(idx)
                if gid is not None:
                    if gid in cand_gids:
                        p += 1
                        continue
                    if claimed_g[gid]:
                        break
                    gi1, gim, gi2, gu, gv, gphi = gadgets[gid]
                    if gi1 in locked_ops or gim in locked_ops or gi2 in locked_ops:
                        break
                    targ = gv if gu == cand_hub else gu
                    if targ in seen_targs or targ == cand_hub:
                        break
                    cand_gids.add(gid)
                    seen_targs.add(targ)
                    cand_list.append((gid, targ, gphi))
                    p += 1
                    continue
                g = ops[idx]
                if g.kind == "Z" and g.cond is None:
                    p += 1
                    continue
                break

            if len(cand_list) < cp_threshold:
                continue

            # Evaluate BOTH backward anchor (first gadget i1) and forward anchor (last gadget i2)
            all_cand_ops: Set[int] = set()
            for gid, _, _ in cand_list:
                gi1, gim, gi2, _, _, _ = gadgets[gid]
                all_cand_ops.update((gi1, gim, gi2))

            # Option A: anchor at first gadget's i1 (slide later gadgets backward)
            anch_first = gadgets[cand_list[0][0]][0]
            kept_first: List[Tuple[int, str, Fraction]] = [cand_list[0]]
            for gid, targ, gphi in cand_list[1:]:
                gi1 = gadgets[gid][0]
                if _target_z_commutes(targ, anch_first, gi1, cand_hub, all_cand_ops):
                    kept_first.append((gid, targ, gphi))

            # Option B: anchor at last gadget's i2 (slide earlier gadgets forward)
            anch_last = gadgets[cand_list[-1][0]][2]
            kept_last: List[Tuple[int, str, Fraction]] = []
            for gid, targ, gphi in cand_list[:-1]:
                gi2 = gadgets[gid][2]
                if _target_z_commutes(targ, gi2, anch_last, cand_hub, all_cand_ops):
                    kept_last.append((gid, targ, gphi))
            kept_last.append(cand_list[-1])

            # Ensure no dropped gadget in cand_list straddles the chosen anchor
            def _anchor_clean(anch: int, kept_gids: Set[int]) -> bool:
                if anch in star_plans:
                    return False
                for gid, _, _ in cand_list:
                    if gid not in kept_gids:
                        gi1, _, gi2, _, _, _ = gadgets[gid]
                        if gi1 <= anch <= gi2:
                            return False
                return True

            if len(kept_first) >= cp_threshold and _anchor_clean(anch_first, {x[0] for x in kept_first}):
                if len(kept_first) > len(best_kept):
                    best_hub, best_anchor, best_kept = cand_hub, anch_first, kept_first
            if len(kept_last) >= cp_threshold and _anchor_clean(anch_last, {x[0] for x in kept_last}):
                if len(kept_last) > len(best_kept):
                    best_hub, best_anchor, best_kept = cand_hub, anch_last, kept_last

        if len(best_kept) < cp_threshold:
            continue

        # Finalize star plan and lock spanned indices on hub and kept targets
        min_i = min(gadgets[gid][0] for gid, _, _ in best_kept)
        max_i = max(gadgets[gid][2] for gid, _, _ in best_kept)
        target_angles: List[Tuple[str, Fraction]] = []
        for gid, targ, gphi in best_kept:
            claimed_g[gid] = True
            gi1, gim, gi2, _, _, _ = gadgets[gid]
            delete_indices.update((gi1, gim, gi2))
            locked_ops.update((gi1, gim, gi2))
            target_angles.append((targ, gphi))
        for w_lk in (best_hub, *(t for _, t, _ in best_kept)):
            wl = wire_ops[w_lk]
            p0 = bisect_left(wl, min_i)
            p1 = bisect_right(wl, max_i)
            for k in range(p0, p1):
                locked_ops.add(wl[k])

        star_plans[best_anchor] = (best_hub, target_angles, 2 * len(target_angles))
        changed = True

    if not changed:
        return circ, False

    # 2. Single O(|ops|) emission pass tracking live causal 2Q-depth `w_2q` for optimal hub_depth
    alloc = _NameAllocator(circ)
    w_2q: Dict[str, int] = {w: 0 for w in circ.inputs}
    bit_2q: Dict[str, int] = {}
    new_ops: List[LMOp] = []

    for idx, op in enumerate(ops):
        plan = star_plans.get(idx)
        if plan is not None:
            hub, target_angles, orig_d2q = plan
            hd = w_2q.get(hub, 0)
            rep = _emit_const_depth_cp_star(hub, target_angles, alloc, hub_depth=hd)
            for rop in rep:
                new_ops.append(rop)
                _advance_w2q(rop, w_2q, bit_2q)
            _record_trace(
                trace,
                "g6_const_depth_cp_star",
                {"hub": hub, "fanout": len(target_angles), "orig_depth_2q": orig_d2q, "new_depth_2q": 4},
            )
        if idx not in delete_indices:
            new_ops.append(op)
            _advance_w2q(op, w_2q, bit_2q)

    return _rebuild_circuit(circ, new_ops), True


def _pass_active_star_fanout(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    min_fanout: int,
) -> Tuple[LinearMapCircuit, bool]:
    """Alg 4A-2: Detect DAG-aware interleaved CNOT-star, CZ-star, and CNOT-fanin stars -> 2Q-depth = 3."""
    ops = circ.ops
    n_ops = len(ops)
    threshold = max(min_fanout, 4)
    if n_ops < threshold:
        return circ, False

    wire_ops = _build_wire_ops_index(ops)
    alloc = _NameAllocator(circ)
    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    claimed: List[bool] = [False] * n_ops
    locked_ops: Set[int] = set()
    changed = False

    def _wire_commutes_bounded(
        w: str,
        lo_ex: int,
        hi_ex: int,
        hub: str,
        pred: Callable[[LMOp], bool],
        skip_ops: Set[int],
    ) -> bool:
        wlist = wire_ops[w]
        p0 = bisect_right(wlist, lo_ex)
        p1 = bisect_left(wlist, hi_ex)
        if p1 - p0 > 128:
            return False
        for k in range(p0, p1):
            idx = wlist[k]
            if idx in skip_ops:
                continue
            g = ops[idx]
            if g.cond is not None or not pred(g) or hub in _op_wires(g):
                return False
        return True

    def _select_best_anchor(
        cands: Sequence[Tuple[int, str]],
        hub: str,
        partner_pred: Callable[[LMOp, str], bool],
    ) -> Tuple[int, List[Tuple[int, str]]]:
        cand_set = {idx for idx, _ in cands}
        # Option A: slide backward to first op
        anch_first = cands[0][0]
        kept_first: List[Tuple[int, str]] = [cands[0]]
        for idx, w in cands[1:]:
            if _wire_commutes_bounded(w, anch_first, idx, hub, lambda g, ww=w: partner_pred(g, ww), cand_set):
                kept_first.append((idx, w))
        # Option B: slide forward to last op
        anch_last = cands[-1][0]
        kept_last: List[Tuple[int, str]] = []
        for idx, w in cands[:-1]:
            if _wire_commutes_bounded(w, idx, anch_last, hub, lambda g, ww=w: partner_pred(g, ww), cand_set):
                kept_last.append((idx, w))
        kept_last.append(cands[-1])

        best_anch, best_kept = -1, []
        if len(kept_first) >= threshold and anch_first not in insert_at:
            best_anch, best_kept = anch_first, kept_first
        if len(kept_last) >= threshold and anch_last not in insert_at and len(kept_last) > len(best_kept):
            best_anch, best_kept = anch_last, kept_last
        return best_anch, best_kept

    def _lock_star(hub: str, kept: Sequence[Tuple[int, str]]) -> None:
        min_i = kept[0][0]
        max_i = kept[-1][0]
        for idx, _ in kept:
            claimed[idx] = True
            delete_indices.add(idx)
            locked_ops.add(idx)
        for w_lk in (hub, *(w for _, w in kept)):
            wl = wire_ops[w_lk]
            p0 = bisect_left(wl, min_i)
            p1 = bisect_right(wl, max_i)
            for k in range(p0, p1):
                locked_ops.add(wl[k])

    for i in range(n_ops):
        if claimed[i] or i in locked_ops:
            continue
        op = ops[i]
        if op.cond is not None or op.kind not in ("CX", "CZ"):
            continue

        if op.kind == "CX":
            # 1. DAG-aware CNOT-star: CX(c, t_1), CX(c, t_2), ... (commuting Z(c) skipped)
            ctrl = op.wire
            c_list = wire_ops[ctrl]
            pc = bisect_left(c_list, i)
            cands: List[Tuple[int, str]] = []
            t_set: Set[str] = set()
            for p in range(pc, len(c_list)):
                idx = c_list[p]
                if claimed[idx] or idx in locked_ops:
                    break
                gj = ops[idx]
                if gj.cond is not None:
                    break
                if gj.kind == "CX" and gj.wire == ctrl and gj.other not in t_set:
                    cands.append((idx, gj.other))
                    t_set.add(gj.other)
                elif gj.kind == "Z":
                    continue
                else:
                    break
            if len(cands) >= threshold:
                anch, kept = _select_best_anchor(cands, ctrl, _is_x_diag_on_wire)
                if len(kept) >= threshold:
                    targets = [w for _, w in kept]
                    rep = _emit_const_depth_star_fanout(ctrl, targets, "CX", alloc)
                    _lock_star(ctrl, kept)
                    insert_at[anch] = rep
                    changed = True
                    _record_trace(
                        trace,
                        "g6_const_depth_cnot_star",
                        {"ctrl": ctrl, "fanout": len(targets), "orig_depth_2q": len(targets), "new_depth_2q": 3},
                    )
                    continue

            # 2. DAG-aware CNOT-fanin star: CX(q_1, t), CX(q_2, t), ... (commuting X(t) skipped)
            targ = op.other
            t_list = wire_ops[targ]
            pt = bisect_left(t_list, i)
            fcands: List[Tuple[int, str]] = []
            c_set: Set[str] = set()
            for p in range(pt, len(t_list)):
                idx = t_list[p]
                if claimed[idx] or idx in locked_ops:
                    break
                gj = ops[idx]
                if gj.cond is not None:
                    break
                if gj.kind == "CX" and gj.other == targ and gj.wire not in c_set:
                    fcands.append((idx, gj.wire))
                    c_set.add(gj.wire)
                elif gj.kind == "X":
                    continue
                else:
                    break
            if len(fcands) >= threshold:
                anch, kept = _select_best_anchor(fcands, targ, _is_z_diag_on_wire)
                if len(kept) >= threshold:
                    ctrls = [w for _, w in kept]
                    rep = [LMOp("H", targ)] + [LMOp("H", w) for w in ctrls]
                    rep.extend(_emit_const_depth_star_fanout(targ, ctrls, "CX", alloc))
                    rep.extend([LMOp("H", targ)] + [LMOp("H", w) for w in ctrls])
                    _lock_star(targ, kept)
                    insert_at[anch] = rep
                    changed = True
                    _record_trace(
                        trace,
                        "g6_const_depth_cnot_fanin",
                        {"target": targ, "fanin": len(ctrls), "orig_depth_2q": len(ctrls), "new_depth_2q": 3},
                    )
                    continue

        if op.kind == "CZ":
            # 3. DAG-aware CZ-star: CZ(hub, t_1), CZ(hub, t_2), ... (commuting Z(hub) skipped)
            best_hub = ""
            best_anch = -1
            best_kept: List[Tuple[int, str]] = []
            for cand_hub in (op.wire, op.other):
                h_list = wire_ops[cand_hub]
                ph = bisect_left(h_list, i)
                zcands: List[Tuple[int, str]] = []
                t_set = set()
                for p in range(ph, len(h_list)):
                    idx = h_list[p]
                    if claimed[idx] or idx in locked_ops:
                        break
                    gj = ops[idx]
                    if gj.cond is not None:
                        break
                    if gj.kind == "CZ":
                        other_w = gj.other if gj.wire == cand_hub else gj.wire
                        if other_w not in t_set:
                            zcands.append((idx, other_w))
                            t_set.add(other_w)
                        else:
                            break
                    elif gj.kind == "Z":
                        continue
                    else:
                        break
                if len(zcands) >= threshold:
                    anch, kept = _select_best_anchor(zcands, cand_hub, _is_z_diag_on_wire)
                    if len(kept) > len(best_kept):
                        best_hub, best_anch, best_kept = cand_hub, anch, kept

            if len(best_kept) >= threshold:
                targs = [w for _, w in best_kept]
                rep = _emit_const_depth_star_fanout(best_hub, targs, "CZ", alloc)
                _lock_star(best_hub, best_kept)
                insert_at[best_anch] = rep
                changed = True
                _record_trace(
                    trace,
                    "g6_const_depth_cz_star",
                    {"hub": best_hub, "fanout": len(targs), "orig_depth_2q": len(targs), "new_depth_2q": 3},
                )
                continue

    if not changed:
        return circ, False

    new_ops: List[LMOp] = []
    for idx, op in enumerate(ops):
        if idx in insert_at:
            new_ops.extend(insert_at[idx])
        if idx not in delete_indices:
            new_ops.append(op)
    return _rebuild_circuit(circ, new_ops), True


def _pass_active_cnot_staircase(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
    min_fanout: int,
) -> Tuple[LinearMapCircuit, bool]:
    """Alg 4A-3: Detect DAG-aware general unitary CNOT staircases CX(q_0,q_1)..CX(q_{n-2},q_{n-1}) -> 2Q-depth = 3."""
    ops = circ.ops
    n_ops = len(ops)
    threshold = max(min_fanout, 4)
    if n_ops < threshold:
        return circ, False

    wire_ops = _build_wire_ops_index(ops)
    alloc = _NameAllocator(circ)
    delete_indices: Set[int] = set()
    insert_at: Dict[int, List[LMOp]] = {}
    claimed: List[bool] = [False] * n_ops
    locked_ops: Set[int] = set()
    changed = False

    for i in range(n_ops):
        if claimed[i] or i in locked_ops:
            continue
        op = ops[i]
        if op.kind != "CX" or op.cond is not None:
            continue

        # Follow immediate successor along wire_ops[chain_wires[-1]] (allows disjoint-wire interleaving)
        chain_idxs: List[int] = [i]
        chain_wires: List[str] = [op.wire, op.other]
        seen: Set[str] = {op.wire, op.other}
        cur_idx = i
        cur_w = op.other
        while True:
            wl = wire_ops[cur_w]
            p = bisect_left(wl, cur_idx)
            if p + 1 >= len(wl):
                break
            nxt_idx = wl[p + 1]
            if claimed[nxt_idx] or nxt_idx in locked_ops:
                break
            gj = ops[nxt_idx]
            if gj.kind == "CX" and gj.cond is None and gj.wire == cur_w and gj.other not in seen:
                chain_idxs.append(nxt_idx)
                chain_wires.append(gj.other)
                seen.add(gj.other)
                cur_idx = nxt_idx
                cur_w = gj.other
            else:
                break

        if len(chain_wires) < threshold or (len(chain_wires) - 1) <= 3:
            continue

        # Check backward anchor at chain_idxs[0] (no ops on q_{k+1} in [idx_0, idx_k))
        anch = -1
        idx0 = chain_idxs[0]
        idx_last = chain_idxs[-1]
        if idx0 not in insert_at:
            bwd_ok = True
            for k in range(1, len(chain_idxs)):
                wk = chain_wires[k + 1]
                wl = wire_ops[wk]
                if bisect_left(wl, idx0) != bisect_left(wl, chain_idxs[k]):
                    bwd_ok = False
                    break
            if bwd_ok:
                anch = idx0

        # Otherwise check forward anchor at chain_idxs[-1] (no ops on q_k in (idx_k, idx_last])
        if anch < 0 and idx_last not in insert_at:
            fwd_ok = True
            for k in range(len(chain_idxs) - 1):
                wk = chain_wires[k]
                wl = wire_ops[wk]
                if bisect_right(wl, chain_idxs[k]) != bisect_right(wl, idx_last):
                    fwd_ok = False
                    break
            if fwd_ok:
                anch = idx_last

        if anch < 0:
            continue

        rep = _emit_const_depth_cnot_staircase(chain_wires, alloc)
        for idx in chain_idxs:
            claimed[idx] = True
            delete_indices.add(idx)
            locked_ops.add(idx)
        for w_lk in chain_wires:
            wl = wire_ops[w_lk]
            p0 = bisect_left(wl, idx0)
            p1 = bisect_right(wl, idx_last)
            for k in range(p0, p1):
                locked_ops.add(wl[k])
        insert_at[anch] = rep
        changed = True
        _record_trace(
            trace,
            "g6_const_depth_cnot_staircase",
            {"qubits": len(chain_wires), "orig_depth_2q": len(chain_wires) - 1, "new_depth_2q": 3},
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


def _pass_commuting_cz_schedule(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Zero-ancilla exact parallel edge-coloring scheduler for contiguous commuting {CZ, Z} blocks.

    Compresses serial CZ chains/grids (e.g., ``CZ(q_{n-1}, q_{n-2})..CZ(q_1, q_0)``) from
    ``O(n)`` 2Q-depth down to ``O(Delta) = 2`` with ZERO ancillas and ZERO measurements.
    """
    ops = circ.ops
    n_ops = len(ops)
    if n_ops < 3:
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

        if len(cz_ops) < 3:
            new_ops.extend(ops[start:i])
            continue

        orig_d2q = _local_2q_depth(cz_ops)
        if orig_d2q <= 2:
            new_ops.extend(ops[start:i])
            continue

        # Greedy matching-layer edge coloring (exact O(|E| * layers) for bounded-degree graphs)
        layers: List[Tuple[Set[str], List[LMOp]]] = []
        for cop in cz_ops:
            u, v = cop.wire, cop.other
            placed = False
            for used_w, l_ops in layers:
                if u not in used_w and v not in used_w:
                    used_w.add(u)
                    used_w.add(v)
                    l_ops.append(cop)
                    placed = True
                    break
            if not placed:
                layers.append(({u, v}, [cop]))

        if len(layers) < orig_d2q:
            new_ops.extend(z_ops)
            for _, l_ops in layers:
                new_ops.extend(l_ops)
            changed = True
            _record_trace(
                trace,
                "g6_commuting_cz_edge_color",
                {"cz_count": len(cz_ops), "orig_depth_2q": orig_d2q, "new_depth_2q": len(layers)},
            )
        else:
            new_ops.extend(ops[start:i])

    if not changed:
        return circ, False
    return _rebuild_circuit(circ, new_ops), True


def pass_active_constant_depth(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    min_fanout: int = 4,
) -> Tuple[LinearMapCircuit, bool]:
    """G6: Active measurement-assisted O(1)-depth compression (Alg 4A-1, 4B, 4C, 4A-2, 4A-3 + CZ edge coloring)."""
    orig_d2q = int(compute_stats(circ)["depth_2q"])
    cur = circ
    local_trace: Optional[List[Dict[str, Any]]] = [] if trace is not None else None
    any_changed = False

    # Order matters:
    #   1. Alg 4A-1 (|0>-rooted GHZ prep -> 2Q-depth = 2)
    #   2. Alg 4B   (Phase gadget ladder/star -> 2Q-depth = 3; MUST run before Alg 4C & 4A-3!)
    #   3. Alg 4C   (Controlled-phase / ZZ-phase star -> 2Q-depth = 4, pipelined +2)
    #   4. Alg 4A-2 (DAG-aware interleaved CNOT-star / CZ-star / CNOT-fanin -> 2Q-depth = 3)
    #   5. Alg 4A-3 (DAG-aware interleaved general unitary CNOT staircase -> 2Q-depth = 3)
    #   6. Exact 0-ancilla commuting CZ layer edge-coloring (CZ chains/grids -> depth Delta = 2)
    cur, ch = _pass_active_ghz_prep(cur, local_trace, min_fanout=min_fanout)
    any_changed = any_changed or ch

    cur, ch = _pass_active_phase_gadgets(cur, local_trace, min_fanout=min_fanout)
    any_changed = any_changed or ch

    cur, ch = _pass_active_cp_star(cur, local_trace, min_fanout=min_fanout)
    any_changed = any_changed or ch

    cur, ch = _pass_active_star_fanout(cur, local_trace, min_fanout=min_fanout)
    any_changed = any_changed or ch

    cur, ch = _pass_active_cnot_staircase(cur, local_trace, min_fanout=min_fanout)
    any_changed = any_changed or ch

    cur, ch = _pass_commuting_cz_schedule(cur, local_trace)
    any_changed = any_changed or ch

    if not any_changed:
        return circ, False

    # Strict depth_2q improvement guard: never introduce active ancillas/measurements without dropping depth_2q!
    new_d2q = int(compute_stats(cur)["depth_2q"])
    if new_d2q >= orig_d2q:
        return circ, False

    if trace is not None and local_trace is not None:
        trace.extend(local_trace)
    return cur, True


# ---------------------------------------------------------------------------
# Optional Standalone / Cumulative Generation Drivers (Zero Circular Dependency)
# ---------------------------------------------------------------------------

def _resolve_core_pass_fn(
    core_pass_fn: Optional[Callable[[LinearMapCircuit, Optional[List[Dict[str, Any]]]], Tuple[LinearMapCircuit, Any]]],
) -> Optional[Callable[[LinearMapCircuit, Optional[List[Dict[str, Any]]]], Tuple[LinearMapCircuit, Any]]]:
    if core_pass_fn is not None:
        return core_pass_fn
    try:
        from .linear_map_passes_core import run_linear_map_g3  # type: ignore[import-not-found]
        return run_linear_map_g3
    except Exception:
        return None


def _invoke_core_pass(
    core_fn: Callable[[LinearMapCircuit, Optional[List[Dict[str, Any]]]], Tuple[LinearMapCircuit, Any]],
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]],
) -> Tuple[LinearMapCircuit, bool]:
    """Invoke a core pass callback returning either ``(circ, bool)`` or ``(circ, List[Dict])``."""
    prev_trace_len = len(trace) if trace is not None else 0
    res = core_fn(circ, trace)
    if not isinstance(res, tuple) or len(res) != 2:
        raise TypeError(
            f"core_pass_fn must return a 2-tuple (LinearMapCircuit, bool | List[Dict]), got {type(res).__name__}"
        )
    new_circ, second = res
    if isinstance(second, bool):
        return new_circ, second
    if isinstance(second, list):
        if trace is not None and second is not trace and second and len(trace) == prev_trace_len:
            trace.extend(second)
        circ_changed = (
            new_circ is not circ
            and (
                new_circ.ops != circ.ops
                or new_circ.scalar != circ.scalar
                or new_circ.outputs != circ.outputs
                or new_circ.classical_map != circ.classical_map
            )
        )
        return new_circ, bool(circ_changed)
    return new_circ, bool(second)


def run_linear_map_g4(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    allow_active_mbu: bool = True,
    core_pass_fn: Optional[Callable[[LinearMapCircuit, Optional[List[Dict[str, Any]]]], Tuple[LinearMapCircuit, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Run G0..3 (if available) + G4."""
    cur = circ
    changed = False
    core_fn = _resolve_core_pass_fn(core_pass_fn)
    if core_fn is not None:
        cur, ch = _invoke_core_pass(core_fn, cur, trace)
        changed = changed or bool(ch)
    cur, ch = pass_postselect_lcu_and_teleport(cur, trace, allow_active_mbu=allow_active_mbu)
    changed = changed or bool(ch)
    return cur, bool(changed)


def run_linear_map_g5(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    gen_id: int = 33,
    max_island_qubits: int = 256,
    allow_active_mbu: bool = True,
    max_outer_rounds: int = 3,
    core_pass_fn: Optional[Callable[[LinearMapCircuit, Optional[List[Dict[str, Any]]]], Tuple[LinearMapCircuit, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Legacy pre-G5-insertion internal helper (G0..4 <-> 256q unitary islands).

    Superseded by ``luwu.compile_linear_map(..., gen_id=6)`` which includes G5
    multi-controlled algebraic factoring and the 2,048-qubit G6 unitary bridge.
    """
    cur = circ
    any_changed = False
    core_fn = _resolve_core_pass_fn(core_pass_fn)

    for _ in range(max(1, max_outer_rounds)):
        r_changed = False
        if core_fn is not None:
            cur, ch = _invoke_core_pass(core_fn, cur, trace)
            r_changed = r_changed or bool(ch)
        cur, ch = pass_postselect_lcu_and_teleport(cur, trace, allow_active_mbu=allow_active_mbu)
        r_changed = r_changed or bool(ch)
        cur, ch = pass_unitary_island(
            cur, trace, gen_id=gen_id, max_island_qubits=max_island_qubits
        )
        r_changed = r_changed or bool(ch)
        if r_changed:
            any_changed = True
        else:
            break

    return cur, bool(any_changed)


def run_linear_map_g6(
    circ: LinearMapCircuit,
    trace: Optional[List[Dict[str, Any]]] = None,
    *,
    min_fanout: int = 4,
    allow_active_dynamic: Optional[bool] = None,
    gen_id: int = 33,
    max_island_qubits: int = 256,
    allow_active_mbu: bool = True,
    core_pass_fn: Optional[Callable[[LinearMapCircuit, Optional[List[Dict[str, Any]]]], Tuple[LinearMapCircuit, Any]]] = None,
) -> Tuple[LinearMapCircuit, bool]:
    """Legacy pre-G5-insertion internal helper (256q islands + active O(1)-depth dynamic compression).

    Superseded by ``luwu.compile_linear_map(..., gen_id=7)``.
    """
    do_active = (
        allow_active_dynamic
        if allow_active_dynamic is not None
        else (circ.regime == "dynamic_unitary" or bool(circ.metadata.get("allow_active_dynamic", False)))
    )
    if not do_active:
        return run_linear_map_g5(
            circ,
            trace,
            gen_id=gen_id,
            max_island_qubits=max_island_qubits,
            allow_active_mbu=allow_active_mbu,
            core_pass_fn=core_pass_fn,
        )

    # Path A: G5 first (cancels redundant global gadgets / Cliffords), then G6
    tr_a: Optional[List[Dict[str, Any]]] = [] if trace is not None else None
    cand_a, ch_a = run_linear_map_g5(
        circ,
        tr_a,
        gen_id=gen_id,
        max_island_qubits=max_island_qubits,
        allow_active_mbu=allow_active_mbu,
        core_pass_fn=core_pass_fn,
    )
    cand_a, ch_a2 = pass_active_constant_depth(cand_a, tr_a, min_fanout=min_fanout)
    ch_a = bool(ch_a) or bool(ch_a2)

    # Path B: Active constant-depth compression BEFORE unitary island reordering so multi-gadget
    # mirror symmetry is preserved (e.g. Z^n + X^n + Z^{n/2} drops to depth_2q = 4..5!),
    # followed by G5 polish on residual unitary islands.
    tr_b: Optional[List[Dict[str, Any]]] = [] if trace is not None else None
    cand_b, ch_b1 = pass_active_constant_depth(circ, tr_b, min_fanout=min_fanout)
    if ch_b1:
        cand_b, ch_b2 = pass_unitary_island(
            cand_b, tr_b, gen_id=gen_id, max_island_qubits=max_island_qubits
        )
        st_a = compute_stats(cand_a)
        st_b = compute_stats(cand_b)
        key_a = (int(st_a["depth_2q"]), int(st_a["t_count"]), int(st_a["two_qubit"]))
        key_b = (int(st_b["depth_2q"]), int(st_b["t_count"]), int(st_b["two_qubit"]))
        if key_b < key_a:
            if trace is not None and tr_b is not None:
                trace.extend(tr_b)
            return cand_b, True

    if trace is not None and tr_a is not None:
        trace.extend(tr_a)
    return cand_a, bool(ch_a)
