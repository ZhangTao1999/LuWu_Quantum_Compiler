"""64-Circuit, 5-Family General Linear-Map Benchmark Suite (LuWu).

Provides:
  - `list_linear_map_benchmarks(family=None, max_qubits=None)`:
    Metadata-only catalog of the 64 deterministic (`SEED_BASE = 20261200`), zero-padding
    benchmark circuits spanning 4--1,024 qubits across 5 Families:
      - Family 1 (14 circuits, 5q--1,024q):
        State Preparation & Isometries (`regime="isometry"`).
        (Four small state-prep instances synthesize initial circuits via optional `qiskit`.)
      - Family 2 (12 circuits, 5q--1,024q):
        Mid-Circuit Measurement, Reset & Discard, NO Classical Feedforward (`regime="cptp"`).
      - Family 3 (14 circuits, 4q--1,024q):
        Dynamic Feedforward & Measurement-Based Uncomputation (`regime="cptp"`).
      - Family 4 (12 circuits, 6q--265q):
        Non-Unitary Post-Selected Linear Maps (`regime="postselect"`).
      - Family 5 (12 circuits, 6q--1,024q):
        Unitary References / Optional Active Dynamic Depth Compression (`regime="dynamic_unitary"`).
  - `build_linear_map_suite(family=None, names=None, max_qubits=None)`
  - `build_linear_map_benchmark(name)`
"""

from __future__ import annotations

from fractions import Fraction
import itertools
import math
import random
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from luwu.linear_map_ir import (
    AffineBit,
    AffinePhase,
    LinearMapCircuit,
    LinearMapScalar,
    LMOp,
    from_qiskit,
)


SEED_BASE: int = 20261200

_ZERO_PHASE = AffinePhase(Fraction(0))
_PI_PHASE = AffinePhase(Fraction(1))
_S_PHASE = AffinePhase(Fraction(1, 2))
_SDG_PHASE = AffinePhase(Fraction(3, 2))
_T_PHASE = AffinePhase(Fraction(1, 4))
_TDG_PHASE = AffinePhase(Fraction(7, 4))


# ===========================================================================
# 1. SSA Circuit Builder & Verified Gate / Linear-Algebra Primitives
# ===========================================================================

class _LMBuilder:
    """Fast, strictly SSA-compliant builder for LinearMapCircuit."""

    def __init__(self) -> None:
        self.inputs: List[str] = []
        self.live: List[str] = []
        self._live_set: Set[str] = set()
        self._used_wires: Set[str] = set()
        self._defined_bits: Set[str] = set()
        self.ops: List[LMOp] = []
        self.classical_outputs: List[str] = []
        self.classical_map: Dict[str, AffineBit] = {}
        self._wire_counter: int = 0
        self._bit_counter: int = 0

    def _alloc_wire_name(self, prefix: str = "w") -> str:
        while True:
            cand = f"{prefix}{self._wire_counter}"
            self._wire_counter += 1
            if cand not in self._used_wires:
                return cand

    def _alloc_bit_name(self, prefix: str = "m") -> str:
        while True:
            cand = f"{prefix}{self._bit_counter}"
            self._bit_counter += 1
            if cand not in self._defined_bits:
                return cand

    def add_input(self, name: str) -> str:
        if name in self._used_wires:
            raise ValueError(f"Duplicate wire {name!r}")
        self._used_wires.add(name)
        self._live_set.add(name)
        self.inputs.append(name)
        self.live.append(name)
        return name

    def add_inputs(self, n: int, prefix: str = "q") -> List[str]:
        return [self.add_input(f"{prefix}{i}") for i in range(n)]

    def pz(
        self,
        name: Optional[str] = None,
        phase: Fraction = Fraction(0),
        bits: FrozenSet[str] = frozenset(),
    ) -> str:
        w = self._alloc_wire_name("a") if name is None else name
        if w in self._used_wires:
            raise ValueError(f"SSA wire collision: {w!r}")
        self._used_wires.add(w)
        self._live_set.add(w)
        self.live.append(w)
        ph = _ZERO_PHASE if (phase == 0 and not bits) else AffinePhase(phase % 2, bits)
        self.ops.append(LMOp("PZ", w, "", ph, None))
        return w

    def px(
        self,
        name: Optional[str] = None,
        phase: Fraction = Fraction(0),
        bits: FrozenSet[str] = frozenset(),
    ) -> str:
        w = self._alloc_wire_name("p") if name is None else name
        if w in self._used_wires:
            raise ValueError(f"SSA wire collision: {w!r}")
        self._used_wires.add(w)
        self._live_set.add(w)
        self.live.append(w)
        ph = _ZERO_PHASE if (phase == 0 and not bits) else AffinePhase(phase % 2, bits)
        self.ops.append(LMOp("PX", w, "", ph, None))
        return w

    def h(self, w: str, cond: Optional[AffineBit] = None) -> None:
        self.ops.append(LMOp("H", w, "", _ZERO_PHASE, cond))

    def z(
        self,
        w: str,
        phase: Fraction = Fraction(1),
        bits: FrozenSet[str] = frozenset(),
        sign_bits: FrozenSet[str] = frozenset(),
        cond: Optional[AffineBit] = None,
    ) -> None:
        p = phase % 2
        if p == 0 and not bits and not sign_bits:
            return
        self.ops.append(LMOp("Z", w, "", AffinePhase(p, bits, sign_bits), cond))

    def x(
        self,
        w: str,
        phase: Fraction = Fraction(1),
        bits: FrozenSet[str] = frozenset(),
        sign_bits: FrozenSet[str] = frozenset(),
        cond: Optional[AffineBit] = None,
    ) -> None:
        p = phase % 2
        if p == 0 and not bits and not sign_bits:
            return
        self.ops.append(LMOp("X", w, "", AffinePhase(p, bits, sign_bits), cond))

    def s(self, w: str, cond: Optional[AffineBit] = None) -> None:
        self.ops.append(LMOp("Z", w, "", _S_PHASE, cond))

    def sdg(self, w: str, cond: Optional[AffineBit] = None) -> None:
        self.ops.append(LMOp("Z", w, "", _SDG_PHASE, cond))

    def t(self, w: str, cond: Optional[AffineBit] = None) -> None:
        self.ops.append(LMOp("Z", w, "", _T_PHASE, cond))

    def tdg(self, w: str, cond: Optional[AffineBit] = None) -> None:
        self.ops.append(LMOp("Z", w, "", _TDG_PHASE, cond))

    def ry(self, w: str, phase_pi: Fraction, cond: Optional[AffineBit] = None) -> None:
        """Exact Ry(pi * phase_pi) up to global phase exp(-i*pi*phase_pi/2): Sdg -> X(p) -> S."""
        p = phase_pi % 2
        if p == 0:
            return
        self.sdg(w)
        self.x(w, p, cond=cond)
        self.s(w)

    def cx(self, c: str, t: str, cond: Optional[AffineBit] = None) -> None:
        self.ops.append(LMOp("CX", c, t, _ZERO_PHASE, cond))

    def cz(self, a: str, b: str, cond: Optional[AffineBit] = None) -> None:
        self.ops.append(LMOp("CZ", a, b, _ZERO_PHASE, cond))

    def mz(self, w: str, bit_name: Optional[str] = None, *, expose: bool = True) -> str:
        b = self._alloc_bit_name("mz") if bit_name is None else bit_name
        if b in self._defined_bits:
            raise ValueError(f"Duplicate measurement bit: {b!r}")
        self._defined_bits.add(b)
        self._live_set.remove(w)
        self.live.remove(w)
        self.ops.append(LMOp("MZ", w, b, _ZERO_PHASE, None))
        if expose:
            self.classical_outputs.append(b)
            self.classical_map[b] = AffineBit(0, frozenset({b}))
        return b

    def mx(self, w: str, bit_name: Optional[str] = None, *, expose: bool = True) -> str:
        b = self._alloc_bit_name("mx") if bit_name is None else bit_name
        if b in self._defined_bits:
            raise ValueError(f"Duplicate measurement bit: {b!r}")
        self._defined_bits.add(b)
        self._live_set.remove(w)
        self.live.remove(w)
        self.ops.append(LMOp("MX", w, b, _ZERO_PHASE, None))
        if expose:
            self.classical_outputs.append(b)
            self.classical_map[b] = AffineBit(0, frozenset({b}))
        return b

    def post_z(self, w: str, phase: Fraction = Fraction(0)) -> None:
        self._live_set.remove(w)
        self.live.remove(w)
        ph = _ZERO_PHASE if phase == 0 else AffinePhase(phase % 2)
        self.ops.append(LMOp("POST_Z", w, "", ph, None))

    def post_x(self, w: str, phase: Fraction = Fraction(0)) -> None:
        self._live_set.remove(w)
        self.live.remove(w)
        ph = _ZERO_PHASE if phase == 0 else AffinePhase(phase % 2)
        self.ops.append(LMOp("POST_X", w, "", ph, None))

    def discard(self, w: str) -> None:
        self._live_set.remove(w)
        self.live.remove(w)
        self.ops.append(LMOp("DISCARD", w, "", _ZERO_PHASE, None))

    def reset_z(self, w: str, new_name: Optional[str] = None) -> str:
        w_new = self._alloc_wire_name("r") if new_name is None else new_name
        if w_new in self._used_wires:
            raise ValueError(f"SSA wire collision: {w_new!r}")
        idx = self.live.index(w)
        self._live_set.remove(w)
        self._used_wires.add(w_new)
        self._live_set.add(w_new)
        self.live[idx] = w_new
        self.ops.append(LMOp("RESET_Z", w, w_new, _ZERO_PHASE, None))
        return w_new

    def reset_x(self, w: str, new_name: Optional[str] = None) -> str:
        w_new = self._alloc_wire_name("rx") if new_name is None else new_name
        if w_new in self._used_wires:
            raise ValueError(f"SSA wire collision: {w_new!r}")
        idx = self.live.index(w)
        self._live_set.remove(w)
        self._used_wires.add(w_new)
        self._live_set.add(w_new)
        self.live[idx] = w_new
        self.ops.append(LMOp("RESET_X", w, w_new, _ZERO_PHASE, None))
        return w_new

    # --- Exact Composite Gate Macros ---

    def toffoli(self, c1: str, c2: str, t: str) -> None:
        """Exact 7-T, 6-CNOT Clifford+T Toffoli."""
        self.h(t)
        self.cx(c2, t)
        self.tdg(t)
        self.cx(c1, t)
        self.t(t)
        self.cx(c2, t)
        self.tdg(t)
        self.cx(c1, t)
        self.t(c2)
        self.t(t)
        self.h(t)
        self.cx(c1, c2)
        self.t(c1)
        self.tdg(c2)
        self.cx(c1, c2)

    def gidney_temp_and(self, a: str, b: str, t: str) -> None:
        """Exact 4-T, 4-CNOT Gidney (2018) temporary logical-AND: |a, b, 0> -> |a, b, a&b>."""
        self.h(t)
        self.t(t)
        self.cx(a, t)
        self.tdg(t)
        self.cx(b, t)
        self.t(t)
        self.cx(a, t)
        self.tdg(t)
        self.cx(b, t)
        self.h(t)
        self.s(t)

    def gidney_mbu_uncompute(self, a: str, b: str, t: str, bit_name: Optional[str] = None) -> str:
        """Exact 0-T Gidney (2018) measurement-based uncomputation of |a, b, a&b> -> |a, b>."""
        mb = self.mx(t, bit_name=bit_name, expose=False)
        self.cz(a, b, cond=AffineBit(0, frozenset({mb})))
        return mb

    def cphase(self, c: str, t: str, phase_pi: Fraction) -> None:
        """Exact CPhase(pi * phase_pi) = diag(1, 1, 1, exp(i*pi*phase_pi))."""
        p = phase_pi % 2
        if p == 0:
            return
        if p == 1:
            self.cz(c, t)
            return
        half = p / 2
        self.z(c, half)
        self.z(t, half)
        self.cx(c, t)
        self.z(t, -half)
        self.cx(c, t)

    def rzz(self, a: str, b: str, phase_pi: Fraction) -> None:
        """ZZ phase gadget CX(a,b) Z(b, phase_pi) CX(a,b)."""
        p = phase_pi % 2
        if p == 0:
            return
        self.cx(a, b)
        self.z(b, p)
        self.cx(a, b)

    def rxx(self, a: str, b: str, phase_pi: Fraction) -> None:
        """XX phase gadget."""
        p = phase_pi % 2
        if p == 0:
            return
        self.h(a)
        self.h(b)
        self.cx(a, b)
        self.z(b, p)
        self.cx(a, b)
        self.h(a)
        self.h(b)

    def pauli_gadget(self, paulis: Sequence[Tuple[str, str]], phase_pi: Fraction) -> None:
        """Exact multi-qubit Pauli exponential exp(-i*(pi*phase_pi/2) * P) up to global phase."""
        if not paulis:
            return
        p = phase_pi % 2
        if p == 0:
            return
        for axis, w in paulis:
            if axis == "X":
                self.h(w)
            elif axis == "Y":
                self.sdg(w)
                self.h(w)
        for i in range(len(paulis) - 1):
            self.cx(paulis[i][1], paulis[i + 1][1])
        self.z(paulis[-1][1], p)
        for i in range(len(paulis) - 2, -1, -1):
            self.cx(paulis[i][1], paulis[i + 1][1])
        for axis, w in paulis:
            if axis == "X":
                self.h(w)
            elif axis == "Y":
                self.h(w)
                self.s(w)

    def mc_z_gray(self, wires: Sequence[str]) -> None:
        """Exact 0-ancilla Gray-code phase-polynomial C^(m-1)Z for m >= 2 wires."""
        m = len(wires)
        if m == 1:
            self.z(wires[0], Fraction(1))
            return
        if m == 2:
            self.cz(wires[0], wires[1])
            return
        alpha = Fraction(1, 1 << (m - 1))
        for k in range(m):
            wk = wires[k]
            self.z(wk, alpha)
            for step in range(1, 1 << k):
                gp = (step - 1) ^ ((step - 1) >> 1)
                gc = step ^ (step >> 1)
                bit = (gp ^ gc).bit_length() - 1
                self.cx(wires[bit], wk)
                pop = 1 + bin(gc).count("1")
                self.z(wk, alpha if (pop & 1) else -alpha)
            if k > 0:
                self.cx(wires[k - 1], wk)

    def mcx_dirty(self, ctrls: Sequence[str], target: str, dirty: Sequence[str]) -> None:
        """Exact Barenco Lemma 7.2 double V-chain C^k X using (k - 2) dirty borrowed ancillas.

        Restores every dirty ancilla identically to its arbitrary input quantum state.
        """
        k = len(ctrls)
        if k == 0:
            self.x(target)
            return
        if k == 1:
            self.cx(ctrls[0], target)
            return
        if k == 2:
            self.toffoli(ctrls[0], ctrls[1], target)
            return
        if len(dirty) < k - 2:
            raise ValueError(f"mcx_dirty requires {k - 2} dirty ancillas for {k} controls, got {len(dirty)}")
        d = list(dirty[: k - 2])

        def _half_v() -> None:
            self.toffoli(ctrls[k - 1], d[k - 3], target)
            for i in range(k - 3, 0, -1):
                self.toffoli(ctrls[i + 1], d[i - 1], d[i])
            self.toffoli(ctrls[0], ctrls[1], d[0])
            for i in range(1, k - 2):
                self.toffoli(ctrls[i + 1], d[i - 1], d[i])

        _half_v()
        _half_v()

    def mc_pauli_gray(self, ctrls: Sequence[str], paulis: Sequence[Tuple[str, str]]) -> None:
        """Exact 0-ancilla controlled Pauli string using Gray-code C^k Z (best for len(ctrls) <= 3)."""
        if not paulis:
            return
        for axis, w in paulis:
            if axis == "X":
                self.h(w)
            elif axis == "Y":
                self.sdg(w)
                self.h(w)
        targ = paulis[-1][1]
        for i in range(len(paulis) - 1):
            self.cx(paulis[i][1], targ)
        self.mc_z_gray(list(ctrls) + [targ])
        for i in range(len(paulis) - 2, -1, -1):
            self.cx(paulis[i][1], targ)
        for axis, w in paulis:
            if axis == "X":
                self.h(w)
            elif axis == "Y":
                self.h(w)
                self.s(w)

    def mc_pauli_dirty(
        self,
        ctrls: Sequence[str],
        paulis: Sequence[Tuple[str, str]],
        dirty_pool: Sequence[str],
    ) -> None:
        """Exact controlled Pauli string using Barenco dirty-ancilla C^k X."""
        if not paulis:
            return
        for axis, w in paulis:
            if axis == "X":
                self.h(w)
            elif axis == "Y":
                self.sdg(w)
                self.h(w)
        targ = paulis[-1][1]
        for i in range(len(paulis) - 1):
            self.cx(paulis[i][1], targ)
        self.h(targ)
        self.mcx_dirty(ctrls, targ, dirty_pool)
        self.h(targ)
        for i in range(len(paulis) - 2, -1, -1):
            self.cx(paulis[i][1], targ)
        for axis, w in paulis:
            if axis == "X":
                self.h(w)
            elif axis == "Y":
                self.h(w)
                self.s(w)

    def build(
        self,
        *,
        regime: str,
        outputs: Optional[Tuple[str, ...]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LinearMapCircuit:
        outs = tuple(self.live) if outputs is None else outputs
        return LinearMapCircuit(
            inputs=tuple(self.inputs),
            ops=tuple(self.ops),
            outputs=outs,
            classical_outputs=tuple(self.classical_outputs),
            classical_map=dict(self.classical_map),
            scalar=LinearMapScalar(),
            regime=regime,
            metadata=dict(metadata) if metadata else {},
        )


# ===========================================================================
# 2. Exact QEC / CSS / Stabilizer / LCU Mathematical Helpers
# ===========================================================================

def _gf2_rref(rows: Sequence[Sequence[int]]) -> Tuple[List[List[int]], List[int]]:
    """Compute exact Reduced Row Echelon Form over GF(2) and return (rref_rows, pivot_cols)."""
    mat = [list(int(x) & 1 for x in r) for r in rows]
    if not mat:
        return [], []
    n_rows, n_cols = len(mat), len(mat[0])
    pivots: List[int] = []
    r = 0
    for c in range(n_cols):
        piv = None
        for i in range(r, n_rows):
            if mat[i][c]:
                piv = i
                break
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        for i in range(n_rows):
            if i != r and mat[i][c]:
                mat[i] = [a ^ b for a, b in zip(mat[i], mat[r])]
        pivots.append(c)
        r += 1
        if r == n_rows:
            break
    return mat[:r], pivots


def _build_css_encoder_ops(
    hx_rows: Sequence[Sequence[int]],
    lx_vec: Sequence[int],
    n_qubits: int,
) -> Tuple[int, List[Tuple[str, int, int]]]:
    """Synthesize exact unitary CSS encoder for 1 logical qubit + (n-1) |0> ancillas.

    Returns (logical_input_idx, gate_list) where each gate is ("H", q, -1) or ("CX", c, t).
    Guaranteed:
      - maps |0_L> = (1/sqrt(2^r)) sum_{c in rowspace(Hx)} |c>
      - maps |1_L> = (1/sqrt(2^r)) sum_{c in rowspace(Hx)} |c ^ lx_red>
      - stabilizes all X-stabilizers in Hx and all Z-stabilizers orthogonal to Hx and lx.
    """
    rref_hx, pivots = _gf2_rref(hx_rows)
    lx_red = [int(x) & 1 for x in lx_vec]
    for row, p in zip(rref_hx, pivots):
        if lx_red[p]:
            lx_red = [a ^ b for a, b in zip(lx_red, row)]
    pivot_set = set(pivots)
    q_in = -1
    for j in range(n_qubits):
        if lx_red[j] and j not in pivot_set:
            q_in = j
            break
    if q_in < 0:
        raise ValueError("Logical X vector lies in rowspace(Hx); invalid CSS code")

    gates: List[Tuple[str, int, int]] = []
    # Step 1: Fanout logical qubit into lx_red support (all pivots have lx_red[p] == 0!)
    for j in range(n_qubits):
        if j != q_in and lx_red[j]:
            gates.append(("CX", q_in, j))
    # Step 2: Prepare uniform superposition over rowspace(Hx) using RREF pivots
    for row, p in zip(rref_hx, pivots):
        gates.append(("H", p, -1))
        for j in range(n_qubits):
            if j != p and row[j]:
                gates.append(("CX", p, j))
    return q_in, gates


def _steane_hx_hz() -> Tuple[List[List[int]], List[List[int]], List[int]]:
    """Exact [[7,1,3]] Steane CSS code parity-check matrices and logical X."""
    h_hamming = [
        [0, 0, 0, 1, 1, 1, 1],
        [0, 1, 1, 0, 0, 1, 1],
        [1, 0, 1, 0, 1, 0, 1],
    ]
    lx = [1] * 7
    return h_hamming, h_hamming, lx


def _rm15_hx_hz() -> Tuple[List[List[int]], List[List[int]], List[int]]:
    """Exact [[15,1,3]] punctured Quantum Reed-Muller code (transversal T)."""
    # Column j in 0..14 corresponds to nonzero 4-bit vector v = j + 1 in 1..15.
    hx: List[List[int]] = []
    for b in range(4):
        hx.append([((v >> b) & 1) for v in range(1, 16)])
    hz: List[List[int]] = [list(r) for r in hx]
    for a in range(4):
        for b in range(a + 1, 4):
            hz.append([(((v >> a) & 1) & ((v >> b) & 1)) for v in range(1, 16)])
    lx = [1] * 15
    return hx, hz, lx


def _rotated_surface_code_plaquettes(d: int) -> Tuple[List[List[int]], List[List[int]], List[int]]:
    """Exact rotated surface code of odd distance d >= 3 on d^2 data qubits.

    Returns (x_plaquettes_indices, z_plaquettes_indices, lx_indices).
    """
    if d < 3 or d % 2 == 0:
        raise ValueError(f"Rotated surface code requires odd d >= 3, got {d}")

    def idx(r: int, c: int) -> int:
        return r * d + c

    x_plaqs: List[List[int]] = []
    z_plaqs: List[List[int]] = []

    # Bulk weight-4 plaquettes
    for r in range(d - 1):
        for c in range(d - 1):
            qs = [idx(r, c), idx(r, c + 1), idx(r + 1, c), idx(r + 1, c + 1)]
            if (r + c) % 2 == 0:
                x_plaqs.append(qs)
            else:
                z_plaqs.append(qs)

    # Top & bottom weight-2 X-plaquettes
    for c in range(d - 1):
        if c % 2 == 1:
            x_plaqs.append([idx(0, c), idx(0, c + 1)])
        else:
            x_plaqs.append([idx(d - 1, c), idx(d - 1, c + 1)])

    # Left & right weight-2 Z-plaquettes
    for r in range(d - 1):
        if r % 2 == 0:
            z_plaqs.append([idx(r, 0), idx(r + 1, 0)])
        else:
            z_plaqs.append([idx(r, d - 1), idx(r + 1, d - 1)])

    lx_indices = [idx(r, 0) for r in range(d)]
    return x_plaqs, z_plaqs, lx_indices


def _plaquettes_to_matrix(plaqs: Sequence[Sequence[int]], n: int) -> List[List[int]]:
    rows: List[List[int]] = []
    for pl in plaqs:
        r = [0] * n
        for q in pl:
            r[q] = 1
        rows.append(r)
    return rows


def _bivariate_bicycle_72_12_6() -> Tuple[List[List[int]], List[List[int]]]:
    """Exact IBM [[72, 12, 6]] Gross-family Bivariate Bicycle qLDPC code (Bravyi et al., Nature 2024).

    l = 6, m = 6 -> 36 L-qubits + 36 R-qubits = 72 data qubits,
    A = x^3 + y + y^2, B = y^3 + x + x^2.
    H_X = [A | B] (36 weight-6 checks), H_Z = [B^T | A^T] (36 weight-6 checks).
    """
    l, m = 6, 6

    def q_id(block: int, i: int, j: int) -> int:
        return block * (l * m) + (i % l) * m + (j % m)

    x_checks: List[List[int]] = []
    z_checks: List[List[int]] = []
    for i in range(l):
        for j in range(m):
            # A * e_(i,j) has terms at (i+3, j), (i, j+1), (i, j+2)
            # B * e_(i,j) has terms at (i, j+3), (i+1, j), (i+2, j)
            x_supp = [
                q_id(0, i + 3, j),
                q_id(0, i, j + 1),
                q_id(0, i, j + 2),
                q_id(1, i, j + 3),
                q_id(1, i + 1, j),
                q_id(1, i + 2, j),
            ]
            # B^T shifts negatively: (i, j-3), (i-1, j), (i-2, j)
            # A^T shifts negatively: (i-3, j), (i, j-1), (i, j-2)
            z_supp = [
                q_id(0, i, j - 3),
                q_id(0, i - 1, j),
                q_id(0, i - 2, j),
                q_id(1, i - 3, j),
                q_id(1, i, j - 1),
                q_id(1, i, j - 2),
            ]
            x_checks.append(x_supp)
            z_checks.append(z_supp)
    return x_checks, z_checks


def _paulis_commute(p1: Sequence[Tuple[str, str]], p2: Sequence[Tuple[str, str]]) -> bool:
    d1 = {w: ax for ax, w in p1}
    anti = 0
    for ax, w in p2:
        if w in d1 and d1[w] != ax:
            anti += 1
    return (anti % 2) == 0


def _emit_lcu_select_commuting_sweep(
    b: _LMBuilder,
    anc: Sequence[str],
    sys: Sequence[str],
    terms: Sequence[Tuple[int, List[Tuple[str, str]]]],
) -> None:
    """Emit exact 0-extra-ancilla SELECT for a sweep of mutually commuting Pauli terms.

    Uses:
      - `mc_pauli_gray` directly for m <= 3 ancillas (0 extra ancillas)
      - `mc_pauli_dirty` directly for m == 4 ancillas (using 2 borrowed idle system qubits)
      - Exact 2-level Dirty-Ancilla Block-SELECT for m >= 5 ancillas:
        splits anc into hi = anc[:-2] and lo = anc[-2:], using a borrowed idle system
        qubit q_dirty outside each 4-term block so every leaf is a fast C^3 Gray gate
        and every dirty qubit is 100% identically restored.
    """
    m = len(anc)
    if not terms:
        return

    def _flip_mask(wires: Sequence[str], val: int) -> None:
        k = len(wires)
        for bit_i, w in enumerate(wires):
            if not ((val >> (k - 1 - bit_i)) & 1):
                b.x(w)

    if m <= 3:
        for idx, paulis in terms:
            _flip_mask(anc, idx)
            b.mc_pauli_gray(anc, paulis)
            _flip_mask(anc, idx)
        return

    if m == 4:
        for idx, paulis in terms:
            touched = {w for _, w in paulis}
            dirty = [w for w in sys if w not in touched]
            _flip_mask(anc, idx)
            b.mc_pauli_dirty(anc, paulis, dirty[:2])
            _flip_mask(anc, idx)
        return

    # m >= 5: 2-level Dirty-Ancilla Block-SELECT (hi = m-2 bits, lo = 2 bits)
    hi_anc = list(anc[:-2])
    lo_anc = list(anc[-2:])
    blocks: Dict[int, List[Tuple[int, List[Tuple[str, str]]]]] = {}
    for idx, paulis in terms:
        hi_val = idx >> 2
        lo_val = idx & 3
        blocks.setdefault(hi_val, []).append((lo_val, paulis))

    k_hi = len(hi_anc)
    for hi_val, leaves in sorted(blocks.items()):
        # Verify mutual commutation within block (required for P^2 = I cancellation!)
        for i in range(len(leaves)):
            for j in range(i + 1, len(leaves)):
                if not _paulis_commute(leaves[i][1], leaves[j][1]):
                    raise ValueError("Non-commuting terms placed in the same Block-SELECT sweep")

        block_touched: Set[str] = set()
        for _, paulis in leaves:
            for _, w in paulis:
                block_touched.add(w)
        q_dirty = next(w for w in sys if w not in block_touched)
        dirty_pool = [w for w in sys if w != q_dirty][: max(0, k_hi - 2)]

        def _run_leaves() -> None:
            for lo_val, paulis in leaves:
                _flip_mask(lo_anc, lo_val)
                b.mc_pauli_gray([q_dirty, lo_anc[0], lo_anc[1]], paulis)
                _flip_mask(lo_anc, lo_val)

        def _toggle_hi() -> None:
            _flip_mask(hi_anc, hi_val)
            b.mcx_dirty(hi_anc, q_dirty, dirty_pool)
            _flip_mask(hi_anc, hi_val)

        _run_leaves()
        _toggle_hi()
        _run_leaves()
        _toggle_hi()


def _qiskit_stateprep_to_lm(statevector: np.ndarray, name: str, description: str) -> LinearMapCircuit:
    """Synthesize an exact 0 -> n Qiskit StatePreparation circuit into LinearMapCircuit."""
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import StatePreparation

    vec = np.asarray(statevector, dtype=complex).reshape(-1)
    n = int(round(math.log2(len(vec))))
    assert (1 << n) == len(vec)
    vec = vec / np.linalg.norm(vec)

    qc = QuantumCircuit(n)
    qc.append(StatePreparation(vec), list(range(n)))
    qc_dec = transpile(
        qc,
        basis_gates=["cx", "rz", "sx", "x", "h"],
        optimization_level=0,
        seed_transpiler=SEED_BASE,
    )
    circ = from_qiskit(qc_dec, initial_zero_qubits=tuple(range(n)), regime="isometry")
    return LinearMapCircuit(
        inputs=circ.inputs,
        ops=circ.ops,
        outputs=circ.outputs,
        classical_outputs=circ.classical_outputs,
        classical_map=circ.classical_map,
        scalar=circ.scalar,
        regime="isometry",
        metadata={"benchmark": name, "description": description},
    )


# ===========================================================================
# 3. Family 1 - State Preparation & Isometries (14 Circuits)
# ===========================================================================

def _build_f1_sp_w_6q() -> LinearMapCircuit:
    vec = np.zeros(1 << 6, dtype=complex)
    for i in range(6):
        vec[1 << i] = 1.0 / math.sqrt(6.0)
    return _qiskit_stateprep_to_lm(vec, "f1_sp_w_6q", "0->6 Qiskit StatePreparation of |W_6>")


def _build_f1_sp_dicke_6q() -> LinearMapCircuit:
    vec = np.zeros(1 << 6, dtype=complex)
    indices = [sum(1 << q for q in comb) for comb in itertools.combinations(range(6), 3)]
    amp = 1.0 / math.sqrt(len(indices))
    for idx in indices:
        vec[idx] = amp
    return _qiskit_stateprep_to_lm(vec, "f1_sp_dicke_6q", "0->6 Qiskit StatePreparation of Dicke |D_6^3>")


def _build_f1_sp_aklt_6q() -> LinearMapCircuit:
    """Exact 3-site periodic spin-1 AKLT MPS ground state in 6-qubit Schwinger triplet encoding."""
    psi = np.zeros((2,) * 6, dtype=complex)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                amp = ((-1) ** a) * ((-1) ** b) * ((-1) ** c) / (2.0 * math.sqrt(2.0))
                psi[1 - c, a, 1 - a, b, 1 - b, c] += amp
    for p, q in ((0, 1), (2, 3), (4, 5)):
        psi = 0.5 * (psi + np.swapaxes(psi, p, q))
    vec = psi.reshape(-1)
    vec = vec / np.linalg.norm(vec)
    return _qiskit_stateprep_to_lm(vec, "f1_sp_aklt_6q", "0->6 Qiskit StatePreparation of 6q AKLT MPS ground state")


def _build_f1_sp_chem_sparse_8q() -> LinearMapCircuit:
    """0->8 Qiskit StatePreparation of 16-determinant sparse CI (4e in 8 spin-orbitals, Sz=0) state."""
    rng = random.Random(SEED_BASE + 104)
    # 2 alpha electrons in even spin-orbitals {0,2,4,6}, 2 beta in odd {1,3,5,7}
    alpha_confs = list(itertools.combinations((0, 2, 4, 6), 2))
    beta_confs = list(itertools.combinations((1, 3, 5, 7), 2))
    hf_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
    all_dets = []
    for ac in alpha_confs:
        for bc in beta_confs:
            m = sum(1 << q for q in ac) | sum(1 << q for q in bc)
            if m != hf_mask:
                all_dets.append(m)
    chosen = [hf_mask] + rng.sample(all_dets, 15)
    vec = np.zeros(1 << 8, dtype=complex)
    vec[hf_mask] = 0.85
    for idx in chosen[1:]:
        vec[idx] = rng.uniform(-0.22, 0.22)
    vec = vec / np.linalg.norm(vec)
    return _qiskit_stateprep_to_lm(
        vec,
        "f1_sp_chem_sparse_8q",
        "0->8 Qiskit StatePreparation of 16-determinant sparse CI chemistry state",
    )


def _build_f1_qec_enc_513_5q() -> LinearMapCircuit:
    """Exact 1->5 [[5,1,3]] Laflamme five-qubit perfect code encoder (stabilizers XZZXI cyclic)."""
    b = _LMBuilder()
    q0 = b.add_input("q0")
    qs = [q0] + [b.pz(f"q{i}") for i in range(1, 5)]
    # Verified exact graph-state C5 encoder:
    # maps |0> -> |0_L>, |1> -> |1_L> with g0..g3 = +1, Zbar=ZZZZZ, Xbar=XXXXX
    b.z(qs[0])
    b.h(qs[0])
    for t in range(1, 5):
        b.cx(qs[0], qs[t])
    for q in qs:
        b.h(q)
    for u, v in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0)):
        b.cz(qs[u], qs[v])
    return b.build(regime="isometry", metadata={"benchmark": "f1_qec_enc_513_5q", "code": "[[5,1,3]]"})


def _build_css_encoder_circuit(
    name: str,
    hx: Sequence[Sequence[int]],
    lx: Sequence[int],
    n: int,
    code_label: str,
) -> LinearMapCircuit:
    q_in, gates = _build_css_encoder_ops(hx, lx, n)
    b = _LMBuilder()
    wires: List[str] = [""] * n
    wires[q_in] = b.add_input("q_in")
    for i in range(n):
        if i != q_in:
            wires[i] = b.pz(f"q{i}")
    for gkind, u, v in gates:
        if gkind == "H":
            b.h(wires[u])
        else:
            b.cx(wires[u], wires[v])
    return b.build(
        regime="isometry",
        outputs=tuple(wires),
        metadata={"benchmark": name, "code": code_label, "logical_input_pos": q_in},
    )


def _build_f1_qec_enc_steane_7q() -> LinearMapCircuit:
    hx, _, lx = _steane_hx_hz()
    return _build_css_encoder_circuit("f1_qec_enc_steane_7q", hx, lx, 7, "[[7,1,3]] Steane")


def _build_f1_anc_toffoli_ladder_10q() -> LinearMapCircuit:
    """4->10 4-bit clean-ancilla Toffoli/AND cascade."""
    b = _LMBuilder()
    xs = b.add_inputs(4, "x")
    anc = [b.pz(f"a{i}") for i in range(6)]
    b.toffoli(xs[0], xs[1], anc[0])
    b.toffoli(anc[0], xs[2], anc[1])
    b.toffoli(anc[1], xs[3], anc[2])
    b.toffoli(xs[1], xs[2], anc[3])
    b.toffoli(anc[3], xs[3], anc[4])
    b.toffoli(xs[0], anc[3], anc[5])
    b.cx(anc[2], anc[5])
    b.cx(anc[4], anc[5])
    return b.build(regime="isometry", metadata={"benchmark": "f1_anc_toffoli_ladder_10q"})


def _build_f1_qec_enc_rm15_15q() -> LinearMapCircuit:
    hx, _, lx = _rm15_hx_hz()
    return _build_css_encoder_circuit("f1_qec_enc_rm15_15q", hx, lx, 15, "[[15,1,3]] Reed-Muller")


def _build_f1_qec_enc_surf_d5_25q() -> LinearMapCircuit:
    x_pl, _, lx_idx = _rotated_surface_code_plaquettes(5)
    hx = _plaquettes_to_matrix(x_pl, 25)
    lx = [1 if i in lx_idx else 0 for i in range(25)]
    return _build_css_encoder_circuit("f1_qec_enc_surf_d5_25q", hx, lx, 25, "Rotated Surface d=5")


def _build_f1_qec_enc_surf_d7_49q() -> LinearMapCircuit:
    x_pl, _, lx_idx = _rotated_surface_code_plaquettes(7)
    hx = _plaquettes_to_matrix(x_pl, 49)
    lx = [1 if i in lx_idx else 0 for i in range(49)]
    return _build_css_encoder_circuit("f1_qec_enc_surf_d7_49q", hx, lx, 49, "Rotated Surface d=7")


def _build_f1_cluster2d_prep_64q() -> LinearMapCircuit:
    """0->64 8x8 2D Cluster state from stabilizer-generator circuit."""
    b = _LMBuilder()
    qs = [b.pz(f"q{i}") for i in range(64)]
    for q in qs:
        b.h(q)
    for r in range(8):
        for c in range(8):
            u = r * 8 + c
            if c + 1 < 8:
                b.cz(qs[u], qs[u + 1])
            if r + 1 < 8:
                b.cz(qs[u], qs[u + 8])
    return b.build(regime="isometry", metadata={"benchmark": "f1_cluster2d_prep_64q", "grid": "8x8"})


def _build_f1_anc_cuccaro_adder_129q() -> LinearMapCircuit:
    """65->129 64-bit Cuccaro MAJ/UMA ripple-carry adder with 64 clean |0> constant-operand ancillas."""
    rng = random.Random(SEED_BASE + 112)
    n_bits = 64
    b = _LMBuilder()
    cin = b.add_input("cin")
    a = b.add_inputs(n_bits, "a")
    # Constant classical addend K prepared on 64 clean |0> ancillas
    k_bits = [rng.randint(0, 1) for _ in range(n_bits)]
    b_reg = [b.pz(f"b{i}") for i in range(n_bits)]
    for i, bit in enumerate(k_bits):
        if bit:
            b.x(b_reg[i])

    def maj(x: str, y: str, z: str) -> None:
        b.cx(z, y)
        b.cx(z, x)
        b.toffoli(x, y, z)

    def uma(x: str, y: str, z: str) -> None:
        b.toffoli(x, y, z)
        b.cx(z, x)
        b.cx(x, y)

    maj(cin, b_reg[0], a[0])
    for i in range(1, n_bits):
        maj(a[i - 1], b_reg[i], a[i])
    for i in range(n_bits - 1, 0, -1):
        uma(a[i - 1], b_reg[i], a[i])
    uma(cin, b_reg[0], a[0])
    return b.build(regime="isometry", metadata={"benchmark": "f1_anc_cuccaro_adder_129q", "bits": 64})


def _build_f1_anc_toffoli_ladder_512q() -> LinearMapCircuit:
    """256->512 256-bit clean-ancilla Toffoli ladder."""
    n = 256
    b = _LMBuilder()
    xs = b.add_inputs(n, "x")
    anc = [b.pz(f"a{i}") for i in range(n)]
    b.toffoli(xs[0], xs[1], anc[0])
    for i in range(1, n - 1):
        b.toffoli(anc[i - 1], xs[i + 1], anc[i])
    b.toffoli(anc[n - 2], xs[0], anc[n - 1])
    return b.build(regime="isometry", metadata={"benchmark": "f1_anc_toffoli_ladder_512q"})


def _build_f1_ghz_stabilizer_1024q() -> LinearMapCircuit:
    """0->1024 1,024-qubit GHZ stabilizer state preparation."""
    n = 1024
    b = _LMBuilder()
    qs = [b.pz(f"q{i}") for i in range(n)]
    b.h(qs[0])
    for i in range(n - 1):
        b.cx(qs[i], qs[i + 1])
    return b.build(regime="isometry", metadata={"benchmark": "f1_ghz_stabilizer_1024q"})


# ===========================================================================
# 4. Family 2 - Mid-Circuit Meas, Reset & Discard, NO Feedforward (12 Circuits)
# ===========================================================================

def _build_qec_rep_syndrome(d: int, rounds: int, name: str) -> LinearMapCircuit:
    """Distance-d repetition code with `rounds` of Z_i Z_{i+1} syndrome extraction (d + d-1 peak qubits)."""
    b = _LMBuilder()
    data = b.add_inputs(d, "d")
    for r in range(rounds):
        anc = [b.pz(f"a_r{r}_{i}") for i in range(d - 1)]
        for i in range(d - 1):
            b.cx(data[i], anc[i])
        for i in range(d - 1):
            b.cx(data[i + 1], anc[i])
        for i in range(d - 1):
            b.mz(anc[i], f"s_r{r}_{i}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": name, "distance": d, "rounds": rounds})


def _build_f2_qec_rep_d3_r2_5q() -> LinearMapCircuit:
    return _build_qec_rep_syndrome(3, 2, "f2_qec_rep_d3_r2_5q")


def _build_f2_qec_steane_synd_r1_8q() -> LinearMapCircuit:
    """[[7,1,3]] Steane code 1 round of all 6 X/Z stabilizer checks using 1 recycled ancilla (8 peak qubits)."""
    hx, hz, _ = _steane_hx_hz()
    b = _LMBuilder()
    data = b.add_inputs(7, "d")
    for k, row in enumerate(hz):
        a = b.pz(f"az_{k}")
        for q, bit in enumerate(row):
            if bit:
                b.cx(data[q], a)
        b.mz(a, f"sz_{k}", expose=True)
    for k, row in enumerate(hx):
        a = b.pz(f"ax_{k}")
        b.h(a)
        for q, bit in enumerate(row):
            if bit:
                b.cx(a, data[q])
        b.h(a)
        b.mz(a, f"sx_{k}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": "f2_qec_steane_synd_r1_8q"})


def _build_f2_qubit_reuse_bv_6q() -> LinearMapCircuit:
    """10-bit Bernstein-Vazirani compiled onto 6 peak qubits via 2 waves of mid-circuit measure + reuse."""
    rng = random.Random(SEED_BASE + 203)
    secret = [rng.randint(0, 1) for _ in range(10)]
    if sum(secret) == 0:
        secret[0] = 1
    b = _LMBuilder()
    # Kickback target wire in |-> (kept as quantum output 0->1 so Qiskit-compatible)
    targ = b.pz("targ")
    b.x(targ)
    b.h(targ)
    # 2 waves of 5 reused input wires -> peak_qubits = 1 + 5 = 6
    for wave in range(2):
        lane = [b.pz(f"q_w{wave}_{i}") for i in range(5)]
        for w in lane:
            b.h(w)
        for i, w in enumerate(lane):
            if secret[wave * 5 + i]:
                b.cx(w, targ)
        for w in lane:
            b.h(w)
        for i, w in enumerate(lane):
            b.mz(w, f"b_{wave * 5 + i}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": "f2_qubit_reuse_bv_6q", "secret": secret})


def _build_f2_open_stinespring_ampdamp_6q() -> LinearMapCircuit:
    """Exact Stinespring dilation of amplitude-damping noise on 3 system qubits + 3 discarded env ancillas."""
    b = _LMBuilder()
    sys = b.add_inputs(3, "s")
    # Pre-noise entangling layer
    b.h(sys[0])
    b.rzz(sys[0], sys[1], Fraction(1, 4))
    b.rzz(sys[1], sys[2], Fraction(1, 4))
    # Exact Stinespring amplitude damping (theta = pi/4 -> gamma = sin^2(pi/8)) on all 3 system qubits
    envs = [b.pz(f"env_{i}") for i in range(3)]
    for s_w, e_w in zip(sys, envs):
        # Controlled-Ry(pi/4) from s_w to e_w: Ry(pi/8) -> CX -> Ry(-pi/8) -> CX
        b.ry(e_w, Fraction(1, 8))
        b.cx(s_w, e_w)
        b.ry(e_w, Fraction(-1, 8))
        b.cx(s_w, e_w)
        # Swap excitation back to environment
        b.cx(e_w, s_w)
    for e_w in envs:
        b.discard(e_w)
    # Post-noise system rotation layer
    for s_w in sys:
        b.x(s_w, Fraction(1, 4))
    return b.build(regime="cptp", metadata={"benchmark": "f2_open_stinespring_ampdamp_6q"})


def _build_f2_open_thermal_bath_vqe_6q() -> LinearMapCircuit:
    """4-qubit system + 2 reset/discarded thermal bath ancillas (2 dissipative cooling cycles)."""
    b = _LMBuilder()
    sys = b.add_inputs(4, "s")
    bath = [b.pz("bath0_0"), b.pz("bath1_0")]
    for cycle in range(2):
        # System variational Heisenberg layer
        for i in range(3):
            b.rzz(sys[i], sys[i + 1], Fraction(1, 4))
            b.rxx(sys[i], sys[i + 1], Fraction(1, 4))
        # Couple bath qubits to edge system qubits via partial-SWAP cooling interaction
        for k, s_idx in enumerate((0, 3)):
            b.ry(bath[k], Fraction(1, 4))
            b.cx(sys[s_idx], bath[k])
            b.ry(bath[k], Fraction(-1, 4))
            b.cx(bath[k], sys[s_idx])
        if cycle == 0:
            bath[0] = b.reset_z(bath[0], "bath0_1")
            bath[1] = b.reset_z(bath[1], "bath1_1")
        else:
            b.discard(bath[0])
            b.discard(bath[1])
    return b.build(regime="cptp", metadata={"benchmark": "f2_open_thermal_bath_vqe_6q"})


def _build_f2_diag_before_meas_reset_6q() -> LinearMapCircuit:
    """6q dynamic QAOA/diagonal circuit with initial RESET_Z on |0> and diagonal Z/CZ/RZZ before MZ."""
    b = _LMBuilder()
    qs = [b.pz(f"q{i}_0") for i in range(6)]
    # Explicit RESET_Z on already-|0> qubits (tests RemoveResetInZeroState in both Qiskit O3+ and LuWu)
    qs = [b.reset_z(w, f"q{i}_1") for i, w in enumerate(qs)]
    for w in qs:
        b.h(w)
    # Layer 1 (active before mixer)
    for i in range(5):
        b.rzz(qs[i], qs[i + 1], Fraction(1, 4))
    for w in qs:
        b.x(w, Fraction(1, 2))
    # Final purely diagonal layer right before Z-basis measurement (exact dead diagonal ops!)
    for i in range(0, 6, 2):
        b.rzz(qs[i], qs[i + 1], Fraction(3, 8))
    for i in range(5):
        b.cz(qs[i], qs[i + 1])
    for i, w in enumerate(qs):
        b.z(w, Fraction(1 + (i % 3), 4))
    for i, w in enumerate(qs):
        b.mz(w, f"m{i}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": "f2_diag_before_meas_reset_6q"})


def _build_qec_surface_syndrome(d: int, rounds: int, name: str) -> LinearMapCircuit:
    """Rotated surface code distance d with `rounds` of simultaneous X & Z plaquette syndrome extraction."""
    x_plaqs, z_plaqs, _ = _rotated_surface_code_plaquettes(d)
    b = _LMBuilder()
    data = b.add_inputs(d * d, "d")
    for r in range(rounds):
        x_anc = [b.pz(f"ax_r{r}_{k}") for k in range(len(x_plaqs))]
        z_anc = [b.pz(f"az_r{r}_{k}") for k in range(len(z_plaqs))]
        for a in x_anc:
            b.h(a)
        for k, pl in enumerate(x_plaqs):
            for q in pl:
                b.cx(x_anc[k], data[q])
        for k, pl in enumerate(z_plaqs):
            for q in pl:
                b.cx(data[q], z_anc[k])
        for a in x_anc:
            b.h(a)
        for k, a in enumerate(x_anc):
            b.mz(a, f"sx_r{r}_{k}", expose=True)
        for k, a in enumerate(z_anc):
            b.mz(a, f"sz_r{r}_{k}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": name, "distance": d, "rounds": rounds})


def _build_f2_qec_surf_d3_r3_17q() -> LinearMapCircuit:
    return _build_qec_surface_syndrome(3, 3, "f2_qec_surf_d3_r3_17q")


def _build_f2_qec_surf_d5_r5_49q() -> LinearMapCircuit:
    return _build_qec_surface_syndrome(5, 5, "f2_qec_surf_d5_r5_49q")


def _build_f2_qec_rep_d65_r4_129q() -> LinearMapCircuit:
    return _build_qec_rep_syndrome(65, 4, "f2_qec_rep_d65_r4_129q")


def _build_f2_qec_ldpc_bb_r3_144q() -> LinearMapCircuit:
    """IBM [[72,12,6]] Bivariate Bicycle qLDPC code (72 data + 72 checks = 144q), 3 syndrome rounds."""
    x_checks, z_checks = _bivariate_bicycle_72_12_6()
    b = _LMBuilder()
    data = b.add_inputs(72, "d")
    for r in range(3):
        x_anc = [b.pz(f"ax_r{r}_{k}") for k in range(36)]
        z_anc = [b.pz(f"az_r{r}_{k}") for k in range(36)]
        for a in x_anc:
            b.h(a)
        for k, supp in enumerate(x_checks):
            for q in supp:
                b.cx(x_anc[k], data[q])
        for k, supp in enumerate(z_checks):
            for q in supp:
                b.cx(data[q], z_anc[k])
        for a in x_anc:
            b.h(a)
        for k, a in enumerate(x_anc):
            b.mz(a, f"sx_r{r}_{k}", expose=True)
        for k, a in enumerate(z_anc):
            b.mz(a, f"sz_r{r}_{k}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": "f2_qec_ldpc_bb_r3_144q", "code": "[[72,12,6]] BB"})


def _build_f2_qec_surf_d15_r3_449q() -> LinearMapCircuit:
    return _build_qec_surface_syndrome(15, 3, "f2_qec_surf_d15_r3_449q")


def _build_f2_open_dissipative_trotter_1024q() -> LinearMapCircuit:
    """512-qubit spin chain + 512 reset/discarded bath ancillas = 1,024 peak qubits (2 Trotter-bath cycles)."""
    n_sys = 512
    b = _LMBuilder()
    sys = b.add_inputs(n_sys, "s")
    bath = [b.pz(f"b0_{i}") for i in range(n_sys)]
    for cycle in range(2):
        # Brick-wall ZZ + X Trotter step
        for start in (0, 1):
            for i in range(start, n_sys - 1, 2):
                b.rzz(sys[i], sys[i + 1], Fraction(1, 4))
        for w in sys:
            b.x(w, Fraction(1, 4))
        # Local Stinespring amplitude damping into per-site bath ancilla
        for i in range(n_sys):
            b.ry(bath[i], Fraction(1, 8))
            b.cx(sys[i], bath[i])
            b.ry(bath[i], Fraction(-1, 8))
            b.cx(sys[i], bath[i])
            b.cx(bath[i], sys[i])
        if cycle == 0:
            bath = [b.reset_z(bath[i], f"b1_{i}") for i in range(n_sys)]
        else:
            for e in bath:
                b.discard(e)
    return b.build(regime="cptp", metadata={"benchmark": "f2_open_dissipative_trotter_1024q"})


# ===========================================================================
# 5. Family 3 - Dynamic Feedforward & Measurement-Based Uncomputation (14 Circuits)
# ===========================================================================

def _build_semiclassical_qft(n: int, name: str, max_dist: Optional[int] = None) -> LinearMapCircuit:
    """Exact Griffiths-Niu (1996) Semiclassical QFT with dynamic classically-controlled Z rotations."""
    b = _LMBuilder()
    qs = b.add_inputs(n, "q")
    limit = n if max_dist is None else max_dist
    meas_bits: List[str] = []
    for j in range(n):
        lo = max(0, j - limit)
        for i in range(lo, j):
            k = j - i
            phase = Fraction(1, 1 << k)
            b.z(qs[j], phase, cond=AffineBit(0, frozenset({meas_bits[i]})))
        b.h(qs[j])
        mb = b.mz(qs[j], f"m_{j}", expose=True)
        meas_bits.append(mb)
    return b.build(regime="cptp", metadata={"benchmark": name, "n": n})


def _build_f3_semiclassical_qft_4q() -> LinearMapCircuit:
    return _build_semiclassical_qft(4, "f3_semiclassical_qft_4q")


def _build_f3_semiclassical_qft_6q() -> LinearMapCircuit:
    return _build_semiclassical_qft(6, "f3_semiclassical_qft_6q")


def _build_f3_iqpe_4q() -> LinearMapCircuit:
    """3 system qubits + 1 reused phase ancilla (4 peak qubits), 4-bit Iterative QPE with feedback."""
    b = _LMBuilder()
    sys = b.add_inputs(3, "s")
    n_rounds = 4
    measured: Dict[int, str] = {}
    # LSB-first iterative phase estimation for diagonal Ising eigenphase U = prod Z_i(phi_i) CZ
    base_phases = [Fraction(1, 8), Fraction(3, 16), Fraction(5, 16)]
    for k in range(n_rounds - 1, -1, -1):
        anc = b.pz(f"anc_{k}")
        b.h(anc)
        power = 1 << k
        # Controlled-U^(2^k)
        for s_w, bp in zip(sys, base_phases):
            b.cphase(anc, s_w, (bp * power) % 2)
        # Adaptive Griffiths-Niu phase feedback from previously measured less-significant bits
        for r in range(k + 1, n_rounds):
            b.z(anc, -Fraction(1, 1 << (r - k)), cond=AffineBit(0, frozenset({measured[r]})))
        b.h(anc)
        measured[k] = b.mz(anc, f"b_{k}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": "f3_iqpe_4q", "precision_bits": n_rounds})


def _build_f3_dyn_ghz_constdepth_7q() -> LinearMapCircuit:
    """Exact Baumer et al. (PRX Quantum 2024) constant-depth GHZ_4 on 4 data + 3 bridge ancillas (7q)."""
    n_data = 4
    b = _LMBuilder()
    data = [b.pz(f"d{i}") for i in range(n_data)]
    anc = [b.pz(f"a{i}") for i in range(n_data - 1)]
    for d_w in data:
        b.h(d_w)
    for j in range(n_data - 1):
        b.cx(data[j], anc[j])
    for j in range(n_data - 1):
        b.cx(data[j + 1], anc[j])
    mbits = [b.mz(anc[j], f"m_{j}", expose=False) for j in range(n_data - 1)]
    # Exact Pauli-X parity corrections -> Choi matrix == |GHZ_4><GHZ_4| identically!
    for k in range(1, n_data):
        b.x(data[k], Fraction(0), bits=frozenset(mbits[:k]))
    return b.build(regime="cptp", metadata={"benchmark": "f3_dyn_ghz_constdepth_7q", "target_state": "GHZ_4"})


def _build_dyn_longrange_cnot(n_total: int, name: str) -> LinearMapCircuit:
    """Exact Baumer et al. (PRX Quantum 2024) constant-depth long-range CNOT across an n_total-qubit 1D chain.

    n_total must be even >= 4: 2 endpoints (control, target) + (n_total - 2) Bell-chain ancillas.
    Exact 2Q depth = 2; exact Choi matrix == CNOT(ctrl, targ) channel!
    """
    if n_total < 4 or n_total % 2 != 0:
        raise ValueError(f"Expected even n_total >= 4, got {n_total}")
    k = (n_total - 2) // 2
    b = _LMBuilder()
    ctrl = b.add_input("ctrl")
    targ = b.add_input("targ")
    anc = [b.pz(f"a{i}") for i in range(2 * k)]
    # Layer 1: Prepare k Bell pairs on (anc[2j], anc[2j+1])
    for j in range(k):
        b.h(anc[2 * j])
    for j in range(k):
        b.cx(anc[2 * j], anc[2 * j + 1])
    # Layer 2: Link ctrl -> pair 0 -> ... -> pair k-1 -> targ (all disjoint, 2Q depth 1!)
    b.cx(ctrl, anc[0])
    for j in range(k - 1):
        b.cx(anc[2 * j + 1], anc[2 * j + 2])
    b.cx(anc[2 * k - 1], targ)
    # Measure odd positions (anc[2j]) in Z-basis and even positions (anc[2j+1]) in X-basis
    z_bits = [b.mz(anc[2 * j], f"z_{j}", expose=False) for j in range(k)]
    x_bits = [b.mx(anc[2 * j + 1], f"x_{j}", expose=False) for j in range(k)]
    # Constant-depth Pauli corrections
    b.z(ctrl, Fraction(0), bits=frozenset(x_bits))
    b.x(targ, Fraction(0), bits=frozenset(z_bits))
    return b.build(
        regime="cptp",
        outputs=(ctrl, targ),
        metadata={"benchmark": name, "chain_length": n_total},
    )


def _build_f3_dyn_longrange_cnot_6q() -> LinearMapCircuit:
    return _build_dyn_longrange_cnot(6, "f3_dyn_longrange_cnot_6q")


def _build_f3_mbu_gidney_toffoli_7q() -> LinearMapCircuit:
    """Exact 4-control Toffoli (C^4 X) on 5 data + 2 ancillas (7q) via Gidney 4-T temp-AND + 0-T MBU."""
    b = _LMBuilder()
    ctrls = b.add_inputs(4, "c")
    targ = b.add_input("targ")
    a0 = b.pz("a0")
    a1 = b.pz("a1")
    # Forward 4-T temporary-AND cascade
    b.gidney_temp_and(ctrls[0], ctrls[1], a0)
    b.gidney_temp_and(a0, ctrls[2], a1)
    # Target Toffoli
    b.toffoli(a1, ctrls[3], targ)
    # 0-T Measurement-Based Uncomputation (MX + cond-CZ)
    b.gidney_mbu_uncompute(a0, ctrls[2], a1, "m_a1")
    b.gidney_mbu_uncompute(ctrls[0], ctrls[1], a0, "m_a0")
    return b.build(
        regime="cptp",
        outputs=tuple(ctrls) + (targ,),
        metadata={"benchmark": "f3_mbu_gidney_toffoli_7q", "target_unitary": "C4X"},
    )


def _build_f3_clifford_t_pauli_ff_6q() -> LinearMapCircuit:
    """4 data + 2 teleportation/magic-state ancillas (6q): exact T-injection (cond-S) + Bell teleportation (Pauli FF)."""
    b = _LMBuilder()
    d = b.add_inputs(4, "d")
    # Layer 1: Clifford entangling layer
    b.h(d[0])
    b.cx(d[0], d[1])
    b.cx(d[2], d[3])
    # Parallel magic-state T-gate teleportation on d[0] and d[1] (peak = 4 + 2 = 6)
    m0 = b.px("t_anc0", Fraction(1, 4))
    m1 = b.px("t_anc1", Fraction(1, 4))
    b.cx(d[0], m0)
    b.cx(d[1], m1)
    bm0 = b.mz(m0, "mt0", expose=False)
    bm1 = b.mz(m1, "mt1", expose=False)
    b.s(d[0], cond=AffineBit(0, frozenset({bm0})))
    b.s(d[1], cond=AffineBit(0, frozenset({bm1})))
    # Bell-state teleportation of d[2] with Pauli X/Z feedforward (reusing the 2 freed ancillas -> peak = 6)
    e0 = b.pz("bell0")
    e1 = b.pz("bell1")
    b.h(e0)
    b.cx(e0, e1)
    b.cx(d[2], e0)
    b.h(d[2])
    bx = b.mz(d[2], "tel_x", expose=False)
    bz = b.mz(e0, "tel_z", expose=False)
    b.x(e1, Fraction(0), bits=frozenset({bz}))
    b.z(e1, Fraction(0), bits=frozenset({bx}))
    d[2] = e1
    # Layer 2: Clifford + second round of T-injection on d[2], d[3]
    b.cx(d[1], d[2])
    b.cz(d[0], d[3])
    m2 = b.px("t_anc2", Fraction(1, 4))
    m3 = b.px("t_anc3", Fraction(1, 4))
    b.cx(d[2], m2)
    b.cx(d[3], m3)
    bm2 = b.mz(m2, "mt2", expose=False)
    bm3 = b.mz(m3, "mt3", expose=False)
    b.s(d[2], cond=AffineBit(0, frozenset({bm2})))
    b.s(d[3], cond=AffineBit(0, frozenset({bm3})))
    b.cx(d[0], d[1])
    b.h(d[0])
    return b.build(regime="cptp", outputs=tuple(d), metadata={"benchmark": "f3_clifford_t_pauli_ff_6q"})


def _build_f3_semiclassical_qft_32q() -> LinearMapCircuit:
    return _build_semiclassical_qft(32, "f3_semiclassical_qft_32q")


def _build_f3_semiclassical_qft_512q() -> LinearMapCircuit:
    return _build_semiclassical_qft(512, "f3_semiclassical_qft_512q", max_dist=10)


def _build_f3_iqpe_256q() -> LinearMapCircuit:
    """255 system qubits + 1 reused phase ancilla = 256 peak qubits, 8-bit Iterative QPE with feedback."""
    n_sys = 255
    n_rounds = 8
    b = _LMBuilder()
    sys = b.add_inputs(n_sys, "s")
    measured: Dict[int, str] = {}
    for k in range(n_rounds - 1, -1, -1):
        anc = b.pz(f"anc_{k}")
        b.h(anc)
        power = 1 << k
        # Controlled diagonal Hamiltonian phase across all 255 system qubits (strided per round for fast O(n) scaling)
        stride = 1 if k == 0 else 2
        for i in range(k % stride, n_sys, stride):
            bp = Fraction(1 + (i % 7), 16)
            p = (bp * power) % 2
            if p != 0:
                b.cphase(anc, sys[i], p)
        for r in range(k + 1, n_rounds):
            b.z(anc, -Fraction(1, 1 << (r - k)), cond=AffineBit(0, frozenset({measured[r]})))
        b.h(anc)
        measured[k] = b.mz(anc, f"b_{k}", expose=True)
    return b.build(regime="cptp", metadata={"benchmark": "f3_iqpe_256q", "precision_bits": n_rounds})


def _build_f3_mbu_gidney_adder_128q() -> LinearMapCircuit:
    """Exact Gidney (2018) 43-bit modular ripple-carry adder: 86 data + 42 MBU carry ancillas = 128 peak qubits."""
    n_bits = 43
    b = _LMBuilder()
    a = b.add_inputs(n_bits, "a")
    y = b.add_inputs(n_bits, "b")
    carries: List[str] = []
    # Carry c_1 = a_0 & b_0
    c1 = b.pz("c_1")
    b.gidney_temp_and(a[0], y[0], c1)
    carries.append(c1)
    # Forward carry ripple c_{i+1} = MAJ(c_i, a_i, b_i) for i = 1 .. n_bits - 2
    for i in range(1, n_bits - 1):
        ci = carries[-1]
        b.cx(ci, a[i])
        b.cx(ci, y[i])
        c_next = b.pz(f"c_{i + 1}")
        b.gidney_temp_and(a[i], y[i], c_next)
        b.cx(ci, c_next)
        carries.append(c_next)
    # Top sum bit i = n_bits - 1
    b.cx(carries[-1], y[n_bits - 1])
    b.cx(a[n_bits - 1], y[n_bits - 1])
    # Reverse 0-T MBU carry uncomputation
    for i in range(n_bits - 2, 0, -1):
        c_next = carries.pop()
        ci = carries[-1]
        b.cx(ci, c_next)
        b.gidney_mbu_uncompute(a[i], y[i], c_next, f"mc_{i + 1}")
        b.cx(ci, a[i])
        b.cx(a[i], y[i])
    # Bottom bit i = 0
    c1_wire = carries.pop()
    b.gidney_mbu_uncompute(a[0], y[0], c1_wire, "mc_1")
    b.cx(a[0], y[0])
    return b.build(
        regime="cptp",
        outputs=tuple(a) + tuple(y),
        metadata={"benchmark": "f3_mbu_gidney_adder_128q", "bits": n_bits},
    )


def _build_f3_clifford_t_pauli_ff_128q() -> LinearMapCircuit:
    """64 data + 64 magic-state/teleportation ancillas = 128 peak qubits, 2 parallel T-injection + teleport layers."""
    n = 64
    b = _LMBuilder()
    d = b.add_inputs(n, "d")
    for layer in range(2):
        # Clifford brick-wall entangling layer
        for i in range(layer % 2, n - 1, 2):
            b.cx(d[i], d[i + 1])
        for i in range(0, n, 2):
            b.h(d[i])
        # 64 parallel magic-state T-gate injections (peak = 64 + 64 = 128)
        t_ancs = [b.px(f"t_l{layer}_{i}", Fraction(1, 4)) for i in range(n)]
        for i in range(n):
            b.cx(d[i], t_ancs[i])
        mbits = [b.mz(t_ancs[i], f"mt_l{layer}_{i}", expose=False) for i in range(n)]
        for i in range(n):
            b.s(d[i], cond=AffineBit(0, frozenset({mbits[i]})))
        # 32 parallel Bell-state Pauli-feedforward teleportations (uses 64 ancillas -> peak = 128)
        e0s = [b.pz(f"e0_l{layer}_{k}") for k in range(n // 2)]
        e1s = [b.pz(f"e1_l{layer}_{k}") for k in range(n // 2)]
        for k in range(n // 2):
            b.h(e0s[k])
            b.cx(e0s[k], e1s[k])
            q_idx = 2 * k + (layer % 2)
            b.cx(d[q_idx], e0s[k])
            b.h(d[q_idx])
            bx = b.mz(d[q_idx], f"tx_l{layer}_{k}", expose=False)
            bz = b.mz(e0s[k], f"tz_l{layer}_{k}", expose=False)
            b.x(e1s[k], Fraction(0), bits=frozenset({bz}))
            b.z(e1s[k], Fraction(0), bits=frozenset({bx}))
            d[q_idx] = e1s[k]
    return b.build(regime="cptp", outputs=tuple(d), metadata={"benchmark": "f3_clifford_t_pauli_ff_128q"})


def _build_f3_dyn_longrange_cnot_256q() -> LinearMapCircuit:
    return _build_dyn_longrange_cnot(256, "f3_dyn_longrange_cnot_256q")


def _build_f3_dyn_ghz_constdepth_1024q() -> LinearMapCircuit:
    """Exact Baumer constant-depth GHZ_769 on 769 data + 255 bridge ancillas = 1,024 peak qubits (2Q depth 4)."""
    # Block 0 has 4 qubits; blocks 1..255 have 3 qubits each -> 4 + 255*3 = 769 data qubits + 255 bridge ancillas = 1024!
    n_blocks = 256
    b = _LMBuilder()
    blocks: List[List[str]] = []
    q_idx = 0
    for blk in range(n_blocks):
        sz = 4 if blk == 0 else 3
        ws = [b.pz(f"d{q_idx + j}") for j in range(sz)]
        q_idx += sz
        blocks.append(ws)
    anc = [b.pz(f"a{k}") for k in range(n_blocks - 1)]

    # Prepare local constant-depth GHZ states on every block (2Q depth = 2)
    b.h(blocks[0][0])
    b.cx(blocks[0][0], blocks[0][1])
    b.cx(blocks[0][0], blocks[0][2])
    b.cx(blocks[0][1], blocks[0][3])
    for blk in range(1, n_blocks):
        w0, w1, w2 = blocks[blk]
        b.h(w0)
        b.cx(w0, w1)
        b.cx(w1, w2)

    # Fuse adjacent blocks via 255 parallel parity-bridge ancillas (2Q depth = 2 -> total 2Q depth = 4!)
    for k in range(n_blocks - 1):
        b.cx(blocks[k][-1], anc[k])
    for k in range(n_blocks - 1):
        b.cx(blocks[k + 1][0], anc[k])
    mbits = [b.mz(anc[k], f"m_{k}", expose=False) for k in range(n_blocks - 1)]

    # Constant-depth Pauli-X parity corrections across blocks 1..255
    prefix_bits: List[str] = []
    for blk in range(1, n_blocks):
        prefix_bits.append(mbits[blk - 1])
        fset = frozenset(prefix_bits)
        for w in blocks[blk]:
            b.x(w, Fraction(0), bits=fset)

    all_data = tuple(w for blk in blocks for w in blk)
    return b.build(
        regime="cptp",
        outputs=all_data,
        metadata={"benchmark": "f3_dyn_ghz_constdepth_1024q", "target_state": "GHZ_769"},
    )


# ===========================================================================
# 6. Family 4 - Non-Unitary Post-Selected Linear Maps (12 Circuits)
# ===========================================================================

def _build_lcu_tfim_1d(n_sys: int, name: str) -> LinearMapCircuit:
    """Exact LCU (PREP - SELECT - PREP^dagger) block encoding of periodic 1D TFIM on n_sys qubits.

    2*n_sys exact Pauli terms: n_sys X_i terms (anc[0]=0) + n_sys Z_i Z_{i+1} terms (anc[0]=1).
    Uses m = ceil(log2(2*n_sys)) LCU ancillas and ZERO extra workspace ancillas -> peak = n_sys + m!
    """
    if n_sys < 2:
        raise ValueError("n_sys must be >= 2 for periodic 1D TFIM LCU")
    m = int(math.ceil(math.log2(2 * n_sys)))
    b = _LMBuilder()
    sys = b.add_inputs(n_sys, "s")
    anc = [b.pz(f"a{i}") for i in range(m)]

    # PREP: Ry(pi/3) on anc[0] weights X vs ZZ coupling (g != 1), uniform H on site-index ancillas
    b.ry(anc[0], Fraction(1, 3))
    for w in anc[1:]:
        b.h(w)

    # SELECT: two mutually commuting sweeps (X-sweep for anc[0]=0, ZZ-sweep for anc[0]=1)
    x_terms = [(i, [("X", sys[i])]) for i in range(n_sys)]
    zz_terms = [((1 << (m - 1)) | i, [("Z", sys[i]), ("Z", sys[(i + 1) % n_sys])]) for i in range(n_sys)]
    _emit_lcu_select_commuting_sweep(b, anc, sys, x_terms)
    _emit_lcu_select_commuting_sweep(b, anc, sys, zz_terms)

    # PREP^dagger + POST_Z(0)
    for w in anc[1:]:
        b.h(w)
    b.ry(anc[0], Fraction(-1, 3))
    for w in anc:
        b.post_z(w, Fraction(0))

    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": name, "model": "1D_TFIM", "n_sys": n_sys, "n_anc": m},
    )


def _build_f4_lcu_tfim_4q() -> LinearMapCircuit:
    return _build_lcu_tfim_1d(4, "f4_lcu_tfim_4q")


def _build_f4_lcu_heisenberg_4q() -> LinearMapCircuit:
    """Exact 4-qubit periodic Heisenberg XXZ + field LCU block encoding (4 sys + 4 LCU ancillas = 8q)."""
    n_sys = 4
    m = 4
    b = _LMBuilder()
    sys = b.add_inputs(n_sys, "s")
    anc = [b.pz(f"a{i}") for i in range(m)]
    # PREP: non-uniform weights via Ry on a0, a1 and uniform H on site index a2, a3
    b.ry(anc[0], Fraction(1, 3))
    b.ry(anc[1], Fraction(2, 5))
    b.h(anc[2])
    b.h(anc[3])

    # 16 terms: 0..3 XX, 4..7 YY, 8..11 ZZ, 12..15 Z
    xx_terms = [(i, [("X", sys[i]), ("X", sys[(i + 1) % 4])]) for i in range(4)]
    yy_terms = [(4 + i, [("Y", sys[i]), ("Y", sys[(i + 1) % 4])]) for i in range(4)]
    zz_terms = [(8 + i, [("Z", sys[i]), ("Z", sys[(i + 1) % 4])]) for i in range(4)]
    z_terms = [(12 + i, [("Z", sys[i])]) for i in range(4)]
    for sweep in (xx_terms, yy_terms, zz_terms, z_terms):
        _emit_lcu_select_commuting_sweep(b, anc, sys, sweep)

    # PREP^dagger + POST_Z(0)
    b.h(anc[3])
    b.h(anc[2])
    b.ry(anc[1], Fraction(-2, 5))
    b.ry(anc[0], Fraction(-1, 3))
    for w in anc:
        b.post_z(w, Fraction(0))
    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": "f4_lcu_heisenberg_4q", "model": "Heisenberg_4q"},
    )


def _build_f4_lcu_hubbard_4q() -> LinearMapCircuit:
    """Exact 2-site (4 spin-orbital) half-filled Jordan-Wigner Fermi-Hubbard LCU (4 sys + 3 anc = 7q)."""
    b = _LMBuilder()
    sys = b.add_inputs(4, "s")  # (0up, 0down, 1up, 1down)
    anc = [b.pz(f"a{i}") for i in range(3)]

    # PREP: a0 separates hopping (a0=0, sign -t/2) from Coulomb+potential (a0=1, sign +U/4)
    b.ry(anc[0], Fraction(1, 3))
    b.h(anc[1])
    b.h(anc[2])
    # Apply relative minus sign on a0=0 hopping branch: X(a0) Z(a0) X(a0)
    b.x(anc[0])
    b.z(anc[0])
    b.x(anc[0])

    # 4 JW hopping terms (a0=0) + 2 on-site Hubbard ZZ terms + 2 staggered potential terms (a0=1)
    hop_terms = [
        (0, [("X", sys[0]), ("Z", sys[1]), ("X", sys[2])]),
        (1, [("Y", sys[0]), ("Z", sys[1]), ("Y", sys[2])]),
        (2, [("X", sys[1]), ("Z", sys[2]), ("X", sys[3])]),
        (3, [("Y", sys[1]), ("Z", sys[2]), ("Y", sys[3])]),
    ]
    coulomb_terms = [
        (4, [("Z", sys[0]), ("Z", sys[1])]),
        (5, [("Z", sys[2]), ("Z", sys[3])]),
        (6, [("Z", sys[0])]),
        (7, [("Z", sys[2])]),
    ]
    _emit_lcu_select_commuting_sweep(b, anc, sys, hop_terms)
    _emit_lcu_select_commuting_sweep(b, anc, sys, coulomb_terms)

    # PREP^dagger + POST_Z(0)
    b.h(anc[2])
    b.h(anc[1])
    b.ry(anc[0], Fraction(-1, 3))
    for w in anc:
        b.post_z(w, Fraction(0))
    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": "f4_lcu_hubbard_4q", "model": "Fermi_Hubbard_2site"},
    )


def _build_f4_msd_15to1_bk_15q() -> LinearMapCircuit:
    """Exact Bravyi-Kitaev (2005) 15-to-1 Magic State Distillation on [[15,1,3]] Reed-Muller (0->1, 15q)."""
    hx, _, lx = _rm15_hx_hz()
    q_log, enc_gates = _build_css_encoder_ops(hx, lx, 15)
    b = _LMBuilder()
    # Prepare 15 raw |T^dagger> magic states: PX(7/4) = (|0> + e^{-i*pi/4}|1>)/sqrt(2)
    qs = [b.px(f"q{i}", Fraction(7, 4)) for i in range(15)]
    # Apply exact Reed-Muller decoder E^dagger (reverse of unitary encoder gates, all self-adjoint H/CX!)
    for gkind, u, v in reversed(enc_gates):
        if gkind == "H":
            b.h(qs[u])
        else:
            b.cx(qs[u], qs[v])
    # Post-select all 14 syndrome/stabilizer qubits on <0| -> surviving q_log is exact 2^{-5}|T>!
    for i in range(15):
        if i != q_log:
            b.post_z(qs[i], Fraction(0))
    return b.build(
        regime="postselect",
        outputs=(qs[q_log],),
        metadata={"benchmark": "f4_msd_15to1_bk_15q", "protocol": "Bravyi-Kitaev 15-to-1"},
    )


def _build_f4_ite_chebyshev_proj_6q() -> LinearMapCircuit:
    """4 system + 2 QSP/LCU ancillas = 6q Imaginary-Time Chebyshev Spectral Projector (2 QSP steps)."""
    b = _LMBuilder()
    sys = b.add_inputs(4, "s")
    anc = [b.pz("a0"), b.pz("a1")]

    # 2-step QSP / Chebyshev filter over 4-term Ising block encoding
    qsp_angles = (Fraction(1, 4), Fraction(3, 8))
    terms = [
        (0, [("Z", sys[0]), ("Z", sys[1])]),
        (1, [("Z", sys[1]), ("Z", sys[2])]),
        (2, [("Z", sys[2]), ("Z", sys[3])]),
        (3, [("X", sys[0]), ("X", sys[1]), ("X", sys[2]), ("X", sys[3])]),
    ]
    for phi in qsp_angles:
        b.h(anc[0])
        b.h(anc[1])
        _emit_lcu_select_commuting_sweep(b, anc, sys, terms)
        b.h(anc[1])
        b.h(anc[0])
        # QSP reflection phase rotation around |00>
        b.x(anc[0])
        b.x(anc[1])
        b.cphase(anc[0], anc[1], phi)
        b.x(anc[0])
        b.x(anc[1])
    b.post_z(anc[0], Fraction(0))
    b.post_z(anc[1], Fraction(0))
    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": "f4_ite_chebyshev_proj_6q", "qsp_steps": 2},
    )


def _build_f4_mbqc_pattern_4to2_6q() -> LinearMapCircuit:
    """4->2 post-selected MBQC brickwork cluster pattern on 6 peak qubits with non-Clifford XY angles."""
    b = _LMBuilder()
    ins = b.add_inputs(4, "in")
    outs = [b.px("out0", Fraction(0)), b.px("out1", Fraction(0))]
    # Brickwork cluster graph entanglement
    for u, v in (
        (ins[0], ins[1]),
        (ins[1], ins[2]),
        (ins[2], ins[3]),
        (ins[0], outs[0]),
        (ins[1], outs[0]),
        (ins[2], outs[1]),
        (ins[3], outs[1]),
        (outs[0], outs[1]),
    ):
        b.cz(u, v)
    # Post-select input nodes in XY-plane at non-Clifford angles
    angles = (Fraction(1, 4), Fraction(3, 4), Fraction(1, 8), Fraction(5, 8))
    for w, ang in zip(ins, angles):
        b.post_x(w, ang)
    return b.build(
        regime="postselect",
        outputs=tuple(outs),
        metadata={"benchmark": "f4_mbqc_pattern_4to2_6q"},
    )


def _build_f4_lcu_tfim_16q() -> LinearMapCircuit:
    return _build_lcu_tfim_1d(16, "f4_lcu_tfim_16q")


def _build_f4_lcu_heisenberg_32q() -> LinearMapCircuit:
    """32-qubit periodic 1D Heisenberg LCU block encoding (32 sys + 7 LCU ancillas = 39 peak qubits)."""
    n_sys = 32
    m = 7
    b = _LMBuilder()
    sys = b.add_inputs(n_sys, "s")
    anc = [b.pz(f"a{i}") for i in range(m)]
    b.ry(anc[0], Fraction(1, 3))
    b.ry(anc[1], Fraction(2, 5))
    for w in anc[2:]:
        b.h(w)

    # 32 XX + 32 YY + 32 ZZ + 32 Z = 128 exact Pauli terms (7 ancillas)
    xx_terms = [(i, [("X", sys[i]), ("X", sys[(i + 1) % n_sys])]) for i in range(n_sys)]
    yy_terms = [(32 + i, [("Y", sys[i]), ("Y", sys[(i + 1) % n_sys])]) for i in range(n_sys)]
    zz_terms = [(64 + i, [("Z", sys[i]), ("Z", sys[(i + 1) % n_sys])]) for i in range(n_sys)]
    z_terms = [(96 + i, [("Z", sys[i])]) for i in range(n_sys)]
    for sweep in (xx_terms, yy_terms, zz_terms, z_terms):
        _emit_lcu_select_commuting_sweep(b, anc, sys, sweep)

    for w in anc[2:]:
        b.h(w)
    b.ry(anc[1], Fraction(-2, 5))
    b.ry(anc[0], Fraction(-1, 3))
    for w in anc:
        b.post_z(w, Fraction(0))
    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": "f4_lcu_heisenberg_32q", "n_sys": 32, "n_anc": 7},
    )


def _build_f4_lcu_hubbard_32q() -> LinearMapCircuit:
    """16-site (32 spin-orbital) Jordan-Wigner Fermi-Hubbard LCU (32 sys + 6 LCU ancillas = 38q)."""
    n_sites = 16
    n_sys = 32
    m = 6
    b = _LMBuilder()
    sys = b.add_inputs(n_sys, "s")
    anc = [b.pz(f"a{i}") for i in range(m)]

    b.ry(anc[0], Fraction(1, 3))
    for w in anc[1:]:
        b.h(w)
    b.x(anc[0])
    b.z(anc[0])
    b.x(anc[0])

    # 30 XX-hopping terms (15 spin-up + 15 spin-down) + 16 YY-hopping + 16 on-site ZZ = 62 terms <= 64
    # Split into mutually commuting sweeps!
    hop_xx_up = [(s, [("X", sys[2 * s]), ("Z", sys[2 * s + 1]), ("X", sys[2 * s + 2])]) for s in range(15)]
    hop_xx_dn = [(16 + s, [("X", sys[2 * s + 1]), ("Z", sys[2 * s + 2]), ("X", sys[2 * s + 3])]) for s in range(15)]
    hop_yy_up = [(32 + s, [("Y", sys[2 * s]), ("Z", sys[2 * s + 1]), ("Y", sys[2 * s + 2])]) for s in range(15)]
    coulomb_zz = [(48 + s, [("Z", sys[2 * s]), ("Z", sys[2 * s + 1])]) for s in range(n_sites)]
    for sweep in (hop_xx_up, hop_xx_dn, hop_yy_up, coulomb_zz):
        _emit_lcu_select_commuting_sweep(b, anc, sys, sweep)

    for w in anc[1:]:
        b.h(w)
    b.ry(anc[0], Fraction(-1, 3))
    for w in anc:
        b.post_z(w, Fraction(0))
    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": "f4_lcu_hubbard_32q", "sites": 16, "n_sys": 32, "n_anc": 6},
    )


def _build_f4_ite_hhl_proj_64q() -> LinearMapCircuit:
    """64 system + 4 QSP/LCU ancillas = 68q Imaginary-Time / HHL Chebyshev Spectral Projector."""
    n_sys = 64
    m = 4
    b = _LMBuilder()
    sys = b.add_inputs(n_sys, "s")
    anc = [b.pz(f"a{i}") for i in range(m)]

    # 16 banded sparse Pauli terms (8 commuting multi-bond ZZ layers + 8 commuting X layers)
    zz_terms = [
        (k, [("Z", sys[8 * k + j]) for j in range(0, 8, 2)] + [("Z", sys[8 * k + j + 1]) for j in range(0, 8, 2)])
        for k in range(8)
    ]
    x_terms = [(8 + k, [("X", sys[8 * k + j]) for j in range(4)]) for k in range(8)]

    for phi in (Fraction(1, 4), Fraction(3, 8)):
        for w in anc:
            b.h(w)
        _emit_lcu_select_commuting_sweep(b, anc, sys, zz_terms)
        _emit_lcu_select_commuting_sweep(b, anc, sys, x_terms)
        for w in anc:
            b.h(w)
        for w in anc:
            b.x(w)
        b.mc_z_gray(anc)
        b.z(anc[0], phi)
        for w in anc:
            b.x(w)

    for w in anc:
        b.post_z(w, Fraction(0))
    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": "f4_ite_hhl_proj_64q", "n_sys": 64, "n_anc": 4},
    )


def _build_f4_lcu_tfim2d_64q() -> LinearMapCircuit:
    """8x8 2D TFIM LCU block encoding (64 system + 8 LCU ancillas = 72 peak qubits, 176 exact Pauli terms)."""
    b = _LMBuilder()
    sys = b.add_inputs(64, "s")
    anc = [b.pz(f"a{i}") for i in range(8)]

    b.ry(anc[0], Fraction(1, 3))
    for w in anc[1:]:
        b.h(w)

    # 64 X_i terms (0..63) + 56 horizontal ZZ edges (64..119) + 56 vertical ZZ edges (128..183)
    x_terms = [(i, [("X", sys[i])]) for i in range(64)]
    zz_h: List[Tuple[int, List[Tuple[str, str]]]] = []
    idx_h = 64
    for r in range(8):
        for c in range(7):
            u = r * 8 + c
            zz_h.append((idx_h, [("Z", sys[u]), ("Z", sys[u + 1])]))
            idx_h += 1
    zz_v: List[Tuple[int, List[Tuple[str, str]]]] = []
    idx_v = 128
    for r in range(7):
        for c in range(8):
            u = r * 8 + c
            zz_v.append((idx_v, [("Z", sys[u]), ("Z", sys[u + 8])]))
            idx_v += 1

    _emit_lcu_select_commuting_sweep(b, anc, sys, x_terms)
    _emit_lcu_select_commuting_sweep(b, anc, sys, zz_h)
    _emit_lcu_select_commuting_sweep(b, anc, sys, zz_v)

    for w in anc[1:]:
        b.h(w)
    b.ry(anc[0], Fraction(-1, 3))
    for w in anc:
        b.post_z(w, Fraction(0))
    return b.build(
        regime="postselect",
        outputs=tuple(sys),
        metadata={"benchmark": "f4_lcu_tfim2d_64q", "grid": "8x8", "terms": 176},
    )


def _build_f4_lcu_tfim_256q() -> LinearMapCircuit:
    return _build_lcu_tfim_1d(256, "f4_lcu_tfim_256q")


# ===========================================================================
# 7. Family 5 - Active Measurement-Assisted Dynamic Depth Compression (12 Circuits)
# ===========================================================================

def _build_cnot_fanout(n: int, name: str) -> LinearMapCircuit:
    b = _LMBuilder()
    qs = b.add_inputs(n, "q")
    for t in range(1, n):
        b.cx(qs[0], qs[t])
    return b.build(regime="dynamic_unitary", metadata={"benchmark": name, "n": n})


def _build_parity_network(n: int, name: str) -> LinearMapCircuit:
    if n < 2:
        raise ValueError("n must be >= 2 for parity network")
    b = _LMBuilder()
    qs = b.add_inputs(n, "q")
    # Global Z^{\otimes n} parity-phase gadget (depth 2n-2)
    for i in range(n - 1):
        b.cx(qs[i], qs[i + 1])
    b.t(qs[n - 1])
    for i in range(n - 2, -1, -1):
        b.cx(qs[i], qs[i + 1])
    # Second reversed / split parity-phase layer
    if n <= 16:
        for i in range(n - 1, 0, -1):
            b.cx(qs[i], qs[i - 1])
        b.z(qs[0], Fraction(3, 4))
        for i in range(1, n):
            b.cx(qs[i], qs[i - 1])
    else:
        mid = n // 2
        for seg in (qs[:mid], qs[mid:]):
            for i in range(len(seg) - 1):
                b.cx(seg[i], seg[i + 1])
            b.z(seg[-1], Fraction(3, 4))
            for i in range(len(seg) - 2, -1, -1):
                b.cx(seg[i], seg[i + 1])
    return b.build(regime="dynamic_unitary", metadata={"benchmark": name, "n": n})


def _build_ghz_unitary(n: int, name: str) -> LinearMapCircuit:
    if n < 1:
        raise ValueError("n must be >= 1 for GHZ unitary")
    b = _LMBuilder()
    qs = b.add_inputs(n, "q")
    b.h(qs[0])
    for i in range(n - 1):
        b.cx(qs[i], qs[i + 1])
    return b.build(regime="dynamic_unitary", metadata={"benchmark": name, "n": n})


def _build_commuting_pauli_gadgets(n: int, name: str) -> LinearMapCircuit:
    """Layer of mutually commuting high-weight Pauli gadgets (Z^n, X^n, and even-weight Z subset)."""
    b = _LMBuilder()
    qs = b.add_inputs(n, "q")
    b.pauli_gadget([("Z", w) for w in qs], Fraction(1, 4))
    b.pauli_gadget([("X", w) for w in qs], Fraction(1, 4))
    sub = [qs[i] for i in range(0, n, 2)]
    if len(sub) % 2 == 1:
        sub = sub[:-1]
    b.pauli_gadget([("Z", w) for w in sub], Fraction(3, 8))
    return b.build(regime="dynamic_unitary", metadata={"benchmark": name, "n": n})


def _build_f5_stabilizer_prep_block_8q() -> LinearMapCircuit:
    """8->8 pure unitary high-depth Clifford stabilizer encoding block."""
    b = _LMBuilder()
    qs = b.add_inputs(8, "q")
    for i in range(0, 8, 2):
        b.h(qs[i])
    for i in range(7):
        b.cx(qs[i], qs[i + 1])
    for i in range(1, 8, 2):
        b.s(qs[i])
    for i in range(6, -1, -1):
        b.cz(qs[i + 1], qs[i])
    for t in range(1, 8):
        b.cx(qs[0], qs[t])
    return b.build(regime="dynamic_unitary", metadata={"benchmark": "f5_stabilizer_prep_block_8q"})


def _build_shallow_qft_block(n: int, name: str, max_dist: Optional[int] = None) -> LinearMapCircuit:
    """Pure unitary QFT / log-truncated QFT controlled-phase block (high CNOT fanout depth)."""
    b = _LMBuilder()
    qs = b.add_inputs(n, "q")
    limit = n if max_dist is None else max_dist
    for i in range(n):
        b.h(qs[i])
        upper = min(n, i + limit)
        for j in range(i + 1, upper):
            k = j - i + 1
            denom = min(1 << (k - 1), 64)
            b.cphase(qs[i], qs[j], Fraction(1, denom))
    return b.build(regime="dynamic_unitary", metadata={"benchmark": name, "n": n})


def _build_f5_cnot_fanout_8q() -> LinearMapCircuit:
    return _build_cnot_fanout(8, "f5_cnot_fanout_8q")


def _build_f5_parity_network_8q() -> LinearMapCircuit:
    return _build_parity_network(8, "f5_parity_network_8q")


def _build_f5_ghz_unitary_8q() -> LinearMapCircuit:
    return _build_ghz_unitary(8, "f5_ghz_unitary_8q")


def _build_f5_pauli_gadget_commuting_6q() -> LinearMapCircuit:
    return _build_commuting_pauli_gadgets(6, "f5_pauli_gadget_commuting_6q")


def _build_f5_shallow_qft_block_6q() -> LinearMapCircuit:
    return _build_shallow_qft_block(6, "f5_shallow_qft_block_6q")


def _build_f5_cnot_fanout_64q() -> LinearMapCircuit:
    return _build_cnot_fanout(64, "f5_cnot_fanout_64q")


def _build_f5_pauli_gadget_commuting_64q() -> LinearMapCircuit:
    return _build_commuting_pauli_gadgets(64, "f5_pauli_gadget_commuting_64q")


def _build_f5_shallow_qft_block_64q() -> LinearMapCircuit:
    return _build_shallow_qft_block(64, "f5_shallow_qft_block_64q", max_dist=8)


def _build_f5_parity_network_128q() -> LinearMapCircuit:
    return _build_parity_network(128, "f5_parity_network_128q")


def _build_f5_cnot_fanout_512q() -> LinearMapCircuit:
    return _build_cnot_fanout(512, "f5_cnot_fanout_512q")


def _build_f5_ghz_unitary_1024q() -> LinearMapCircuit:
    return _build_ghz_unitary(1024, "f5_ghz_unitary_1024q")


# ===========================================================================
# 8. Canonical 64-Circuit Suite Registry & Public API
# ===========================================================================

_BENCHMARK_REGISTRY: Tuple[Tuple[str, str, str, int, Callable[[], LinearMapCircuit], str], ...] = (
    # --- Family 1: State Preparation & Isometries (14 circuits, 5q..1,024q) ---
    ("f1_sp_w_6q", "F1_isometry", "isometry", 6, _build_f1_sp_w_6q, "0->6 Qiskit StatePreparation of |W_6>"),
    ("f1_sp_dicke_6q", "F1_isometry", "isometry", 6, _build_f1_sp_dicke_6q, "0->6 Qiskit StatePreparation of Dicke |D_6^3>"),
    ("f1_sp_aklt_6q", "F1_isometry", "isometry", 6, _build_f1_sp_aklt_6q, "0->6 Qiskit StatePreparation of 6q AKLT MPS ground state"),
    ("f1_sp_chem_sparse_8q", "F1_isometry", "isometry", 8, _build_f1_sp_chem_sparse_8q, "0->8 Qiskit StatePreparation of 16-determinant sparse CI chemistry state"),
    ("f1_qec_enc_513_5q", "F1_isometry", "isometry", 5, _build_f1_qec_enc_513_5q, "1->5 [[5,1,3]] Laflamme five-qubit encoder with 4 |0> ancillas"),
    ("f1_qec_enc_steane_7q", "F1_isometry", "isometry", 7, _build_f1_qec_enc_steane_7q, "1->7 [[7,1,3]] Steane CSS encoder with 6 |0> ancillas"),
    ("f1_anc_toffoli_ladder_10q", "F1_isometry", "isometry", 10, _build_f1_anc_toffoli_ladder_10q, "4->10 4-bit clean-ancilla Toffoli/AND cascade"),
    ("f1_qec_enc_rm15_15q", "F1_isometry", "isometry", 15, _build_f1_qec_enc_rm15_15q, "1->15 [[15,1,3]] Reed-Muller transversal-T CSS encoder"),
    ("f1_qec_enc_surf_d5_25q", "F1_isometry", "isometry", 25, _build_f1_qec_enc_surf_d5_25q, "1->25 rotated surface code d=5 stabilizer encoder"),
    ("f1_qec_enc_surf_d7_49q", "F1_isometry", "isometry", 49, _build_f1_qec_enc_surf_d7_49q, "1->49 rotated surface code d=7 stabilizer encoder"),
    ("f1_cluster2d_prep_64q", "F1_isometry", "isometry", 64, _build_f1_cluster2d_prep_64q, "0->64 8x8 2D Cluster state from stabilizer-generator circuit"),
    ("f1_anc_cuccaro_adder_129q", "F1_isometry", "isometry", 129, _build_f1_anc_cuccaro_adder_129q, "65->129 64-bit Cuccaro ripple-carry adder with clean |0> ancillas"),
    ("f1_anc_toffoli_ladder_512q", "F1_isometry", "isometry", 512, _build_f1_anc_toffoli_ladder_512q, "256->512 256-bit clean-ancilla Toffoli ladder"),
    ("f1_ghz_stabilizer_1024q", "F1_isometry", "isometry", 1024, _build_f1_ghz_stabilizer_1024q, "0->1024 1,024-qubit GHZ stabilizer state prep"),

    # --- Family 2: Mid-Circuit Measurement, Reset & Discard, NO Feedforward (12 circuits, 5q..1,024q) ---
    ("f2_qec_rep_d3_r2_5q", "F2_cptp", "cptp", 5, _build_f2_qec_rep_d3_r2_5q, "Distance-3 repetition code, 2 rounds of syndrome extraction (5q)"),
    ("f2_qec_steane_synd_r1_8q", "F2_cptp", "cptp", 8, _build_f2_qec_steane_synd_r1_8q, "[[7,1,3]] Steane code, 1 round of 6 stabilizer checks via 1 reused ancilla (8q)"),
    ("f2_qubit_reuse_bv_6q", "F2_cptp", "cptp", 6, _build_f2_qubit_reuse_bv_6q, "10-bit Bernstein-Vazirani via mid-circuit measure + qubit reuse (6q)"),
    ("f2_open_stinespring_ampdamp_6q", "F2_cptp", "cptp", 6, _build_f2_open_stinespring_ampdamp_6q, "3q system + 3q discarded Stinespring amplitude-damping channel (6q)"),
    ("f2_open_thermal_bath_vqe_6q", "F2_cptp", "cptp", 6, _build_f2_open_thermal_bath_vqe_6q, "4q VQE system + 2q reset/discarded thermal bath cooling cycles (6q)"),
    ("f2_diag_before_meas_reset_6q", "F2_cptp", "cptp", 6, _build_f2_diag_before_meas_reset_6q, "6q circuit with initial RESET_Z on |0> and diagonal Z/CZ/RZZ before MZ"),
    ("f2_qec_surf_d3_r3_17q", "F2_cptp", "cptp", 17, _build_f2_qec_surf_d3_r3_17q, "Rotated surface code d=3, 3 rounds of syndrome extraction (17q)"),
    ("f2_qec_surf_d5_r5_49q", "F2_cptp", "cptp", 49, _build_f2_qec_surf_d5_r5_49q, "Rotated surface code d=5, 5 rounds of syndrome extraction (49q)"),
    ("f2_qec_rep_d65_r4_129q", "F2_cptp", "cptp", 129, _build_f2_qec_rep_d65_r4_129q, "Distance-65 repetition code, 4 rounds of syndrome extraction (129q)"),
    ("f2_qec_ldpc_bb_r3_144q", "F2_cptp", "cptp", 144, _build_f2_qec_ldpc_bb_r3_144q, "IBM [[72,12,6]] Bivariate Bicycle qLDPC code, 3 rounds of checks (144q)"),
    ("f2_qec_surf_d15_r3_449q", "F2_cptp", "cptp", 449, _build_f2_qec_surf_d15_r3_449q, "Rotated surface code d=15, 3 rounds of syndrome extraction (449q)"),
    ("f2_open_dissipative_trotter_1024q", "F2_cptp", "cptp", 1024, _build_f2_open_dissipative_trotter_1024q, "512q spin chain + 512q reset/discarded bath Trotter-dissipation cycles (1024q)"),

    # --- Family 3: Dynamic Feedforward & Measurement-Based Uncomputation (14 circuits, 4q..1,024q) ---
    ("f3_semiclassical_qft_4q", "F3_feedforward", "cptp", 4, _build_f3_semiclassical_qft_4q, "4q Griffiths-Niu semiclassical QFT with classically-controlled phase feedback"),
    ("f3_semiclassical_qft_6q", "F3_feedforward", "cptp", 6, _build_f3_semiclassical_qft_6q, "6q Griffiths-Niu semiclassical QFT with classically-controlled phase feedback"),
    ("f3_iqpe_4q", "F3_feedforward", "cptp", 4, _build_f3_iqpe_4q, "4-bit Iterative QPE on 3 system qubits + 1 reused feedback ancilla (4q)"),
    ("f3_dyn_ghz_constdepth_7q", "F3_feedforward", "cptp", 7, _build_f3_dyn_ghz_constdepth_7q, "Baumer constant-depth GHZ_4 state prep with Pauli-X parity feedforward (7q)"),
    ("f3_dyn_longrange_cnot_6q", "F3_feedforward", "cptp", 6, _build_f3_dyn_longrange_cnot_6q, "Baumer constant-depth long-range CNOT across 6q 1D Bell chain"),
    ("f3_mbu_gidney_toffoli_7q", "F3_feedforward", "cptp", 7, _build_f3_mbu_gidney_toffoli_7q, "C^4 X via Gidney 4-T temporary-AND + 0-T measurement-based uncomputation (7q)"),
    ("f3_clifford_t_pauli_ff_6q", "F3_feedforward", "cptp", 6, _build_f3_clifford_t_pauli_ff_6q, "4q Clifford+T via magic-state T-injection (cond-S) + Bell teleportation (6q)"),
    ("f3_semiclassical_qft_32q", "F3_feedforward", "cptp", 32, _build_f3_semiclassical_qft_32q, "32q exact Griffiths-Niu semiclassical QFT with phase feedforward"),
    ("f3_semiclassical_qft_512q", "F3_feedforward", "cptp", 512, _build_f3_semiclassical_qft_512q, "512q log-truncated Griffiths-Niu semiclassical QFT with phase feedforward"),
    ("f3_iqpe_256q", "F3_feedforward", "cptp", 256, _build_f3_iqpe_256q, "8-bit Iterative QPE on 255 system qubits + 1 reused feedback ancilla (256q)"),
    ("f3_mbu_gidney_adder_128q", "F3_feedforward", "cptp", 128, _build_f3_mbu_gidney_adder_128q, "Gidney 43-bit modular ripple-carry adder with 42 MBU carry ancillas (128q)"),
    ("f3_clifford_t_pauli_ff_128q", "F3_feedforward", "cptp", 128, _build_f3_clifford_t_pauli_ff_128q, "64q Clifford+T with 64 parallel magic-state T-injections + Bell teleportations (128q)"),
    ("f3_dyn_longrange_cnot_256q", "F3_feedforward", "cptp", 256, _build_f3_dyn_longrange_cnot_256q, "Baumer constant-depth long-range CNOT across 256q 1D Bell chain"),
    ("f3_dyn_ghz_constdepth_1024q", "F3_feedforward", "cptp", 1024, _build_f3_dyn_ghz_constdepth_1024q, "Baumer constant-depth GHZ_769 prep with 255 bridge ancillas (1024q)"),

    # --- Family 4: Non-Unitary Post-Selected Linear Maps (12 circuits, 6q..265q) ---
    ("f4_lcu_tfim_4q", "F4_postselect", "postselect", 7, _build_f4_lcu_tfim_4q, "4q periodic 1D TFIM LCU block encoding PREP-SELECT-PREP^dagger (7q)"),
    ("f4_lcu_heisenberg_4q", "F4_postselect", "postselect", 8, _build_f4_lcu_heisenberg_4q, "4q periodic Heisenberg XXZ+field LCU block encoding (8q)"),
    ("f4_lcu_hubbard_4q", "F4_postselect", "postselect", 7, _build_f4_lcu_hubbard_4q, "2-site (4q) half-filled Jordan-Wigner Fermi-Hubbard LCU block encoding (7q)"),
    ("f4_msd_15to1_bk_15q", "F4_postselect", "postselect", 15, _build_f4_msd_15to1_bk_15q, "Bravyi-Kitaev 15-to-1 magic-state distillation via [[15,1,3]] Reed-Muller (15q)"),
    ("f4_ite_chebyshev_proj_6q", "F4_postselect", "postselect", 6, _build_f4_ite_chebyshev_proj_6q, "4q Imaginary-Time Chebyshev QSP spectral projector with 2 post-selected ancillas (6q)"),
    ("f4_mbqc_pattern_4to2_6q", "F4_postselect", "postselect", 6, _build_f4_mbqc_pattern_4to2_6q, "4->2 post-selected MBQC brickwork cluster pattern with XY angles (6q)"),
    ("f4_lcu_tfim_16q", "F4_postselect", "postselect", 21, _build_f4_lcu_tfim_16q, "16q periodic 1D TFIM LCU block encoding PREP-SELECT-PREP^dagger (21q)"),
    ("f4_lcu_heisenberg_32q", "F4_postselect", "postselect", 39, _build_f4_lcu_heisenberg_32q, "32q periodic 1D Heisenberg LCU block encoding (39q)"),
    ("f4_lcu_hubbard_32q", "F4_postselect", "postselect", 38, _build_f4_lcu_hubbard_32q, "16-site (32q) Jordan-Wigner Fermi-Hubbard LCU block encoding (38q)"),
    ("f4_ite_hhl_proj_64q", "F4_postselect", "postselect", 68, _build_f4_ite_hhl_proj_64q, "64q Imaginary-Time / HHL Chebyshev spectral projector (68q)"),
    ("f4_lcu_tfim2d_64q", "F4_postselect", "postselect", 72, _build_f4_lcu_tfim2d_64q, "8x8 (64q) 2D TFIM LCU block encoding with 176 Pauli terms (72q)"),
    ("f4_lcu_tfim_256q", "F4_postselect", "postselect", 265, _build_f4_lcu_tfim_256q, "256q periodic 1D TFIM LCU block encoding with 512 Pauli terms (265q)"),

    # --- Family 5: Unitary References / Optional Active Dynamic Depth Compression (12 circuits, 6q..1,024q) ---
    ("f5_cnot_fanout_8q", "F5_dynamic_depth", "dynamic_unitary", 8, _build_f5_cnot_fanout_8q, "8q unitary CNOT fanout ladder (depth 7 -> O(1) dynamic target)"),
    ("f5_parity_network_8q", "F5_dynamic_depth", "dynamic_unitary", 8, _build_f5_parity_network_8q, "8q unitary multi-qubit parity-phase network"),
    ("f5_ghz_unitary_8q", "F5_dynamic_depth", "dynamic_unitary", 8, _build_f5_ghz_unitary_8q, "8q unitary linear-depth GHZ staircase"),
    ("f5_pauli_gadget_commuting_6q", "F5_dynamic_depth", "dynamic_unitary", 6, _build_f5_pauli_gadget_commuting_6q, "6q mutually commuting high-weight Pauli gadget layer"),
    ("f5_stabilizer_prep_block_8q", "F5_dynamic_depth", "dynamic_unitary", 8, _build_f5_stabilizer_prep_block_8q, "8q high-depth Clifford stabilizer encoding block"),
    ("f5_shallow_qft_block_6q", "F5_dynamic_depth", "dynamic_unitary", 6, _build_f5_shallow_qft_block_6q, "6q unitary QFT controlled-phase fanout block"),
    ("f5_cnot_fanout_64q", "F5_dynamic_depth", "dynamic_unitary", 64, _build_f5_cnot_fanout_64q, "64q unitary CNOT fanout ladder (depth 63 -> O(1) dynamic target)"),
    ("f5_pauli_gadget_commuting_64q", "F5_dynamic_depth", "dynamic_unitary", 64, _build_f5_pauli_gadget_commuting_64q, "64q mutually commuting global Pauli gadget layer"),
    ("f5_shallow_qft_block_64q", "F5_dynamic_depth", "dynamic_unitary", 64, _build_f5_shallow_qft_block_64q, "64q log-truncated unitary QFT controlled-phase block"),
    ("f5_parity_network_128q", "F5_dynamic_depth", "dynamic_unitary", 128, _build_f5_parity_network_128q, "128q unitary multi-qubit parity-phase network"),
    ("f5_cnot_fanout_512q", "F5_dynamic_depth", "dynamic_unitary", 512, _build_f5_cnot_fanout_512q, "512q unitary CNOT fanout ladder (depth 511 -> O(1) dynamic target)"),
    ("f5_ghz_unitary_1024q", "F5_dynamic_depth", "dynamic_unitary", 1024, _build_f5_ghz_unitary_1024q, "1024q unitary linear-depth GHZ staircase"),
)


def list_linear_map_benchmarks(
    family: Optional[str] = None,
    max_qubits: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return metadata for the 64 linear-map benchmarks without building circuits."""
    fam_prefix = family.upper() if family else None
    out: List[Dict[str, Any]] = []
    for name, item_family, regime, qubits, _builder_fn, desc in _BENCHMARK_REGISTRY:
        if fam_prefix and not item_family.upper().startswith(fam_prefix):
            continue
        if max_qubits is not None and qubits > max_qubits:
            continue
        out.append(
            {
                "name": name,
                "family": item_family,
                "regime": regime,
                "qubits": qubits,
                "description": desc,
            }
        )
    return out


def build_linear_map_benchmark(name: str) -> Dict[str, Any]:
    """Build a single named benchmark from the 64-circuit linear-map suite."""
    for item_name, family, regime, qubits, builder_fn, desc in _BENCHMARK_REGISTRY:
        if item_name == name:
            return {
                "name": item_name,
                "family": family,
                "regime": regime,
                "qubits": qubits,
                "circuit": builder_fn(),
                "description": desc,
            }
    raise KeyError(f"Unknown linear-map benchmark {name!r}")


def build_linear_map_suite(
    family: Optional[str] = None,
    names: Optional[Sequence[str]] = None,
    max_qubits: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build the unified 64-circuit general linear-map benchmark suite.

    Args:
        family: Optional family prefix filter (e.g., `"F1"`, `"F5"`).
        names: Optional collection of exact benchmark names to build lazily.
        max_qubits: Optional upper bound on circuit qubit count (e.g., `15`).

    Returns:
        List of dicts, each containing:
          `{"name", "family", "regime", "qubits", "circuit", "description"}`.
    """
    fam_prefix = family.upper() if family else None
    name_filter = set(names) if names is not None else None
    suite: List[Dict[str, Any]] = []
    for name, item_family, regime, qubits, builder_fn, desc in _BENCHMARK_REGISTRY:
        if fam_prefix and not item_family.upper().startswith(fam_prefix):
            continue
        if max_qubits is not None and qubits > max_qubits:
            continue
        if name_filter is not None and name not in name_filter:
            continue
        circ = builder_fn()
        suite.append(
            {
                "name": name,
                "family": item_family,
                "regime": regime,
                "qubits": qubits,
                "circuit": circ,
                "description": desc,
            }
        )
    return suite
