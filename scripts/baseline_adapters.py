#!/usr/bin/env python3
"""Exact external compiler adapters and native-basis canonicalizers used in the LuWu paper.

This standalone module reproduces the exact programmatic wrappers, phase-snapping rules,
exact 2x2 TKET single-qubit canonicalization, and exact linear-time NAM-to-native
post-folding pass used to benchmark external unitary compilers in:
  - Main text Fig. 2 and Fig. 3
  - Technical Appendix Tables S1, S2, S3, S5, S7 and Fig. S2

All external compiler outputs are converted back to PyZX ``Circuit`` objects over the
common native basic gate set ``{H, X, Z, S, Sdg, T, Tdg, SX, Rz, Rx, CX, CZ}`` so every
optimizer is scored by the identical gate-count and depth evaluator.

See ``docs/BASELINE_CONFIGS.md`` and Appendix G (Table S7) of ``docs/Technical_Appendix.pdf``
for full versions, commits, CLI flags, threading pins, and search budgets.
"""
from __future__ import annotations

import cmath
from fractions import Fraction
import math
from typing import List, Optional

import pyzx as zx

# Exact target basis lists used for Qiskit 1.4.5 optimization_level=3.
# Omitting "rx" from QISKIT_BASIC_BASIS avoids Qiskit's Optimize1qGatesDecomposition
# choosing the continuous ZXZ Euler basis (which inflates non-Clifford rotations on
# Trotter/chemistry circuits by >30,000 gates) while preserving H, S, T, SX, and Rz.
QISKIT_NISQ_BASIS: List[str] = ["cx", "cz", "rz", "sx", "x"]
QISKIT_BASIC_BASIS: List[str] = [
    "cx", "cz", "h", "s", "sdg", "t", "tdg", "x", "z", "sx", "rz",
]


# ---------------------------------------------------------------------------
# 1. Exact Phase Snapping, TKET 2x2 1Q Canonicalization, and O(N) NAM Folding
# ---------------------------------------------------------------------------

def snap_phase_multiple_of_pi(
    val_in_pi: float,
    tol: float = 1e-10,
    zero_tol: float = 1e-12,
) -> Fraction:
    """Snap floating-point multiples of pi (in half-turns) to exact Fractions without
    truncating small continuous rotations (e.g., QFT / QPE angles down to 1e-12 * pi).

    Only phases within ``zero_tol`` (default 1e-12 half-turns = 1e-12*pi rad) of
    0 (mod 2*pi) are zeroed; non-zero angles within ``tol`` (default 1e-10 half-turns)
    of k*pi/d for standard denominators are snapped exactly; all other angles are
    preserved with denominator up to 10^12 so small rotations are never zeroed or
    misclassified as Clifford gates.
    """
    v = val_in_pi % 2.0
    if abs(v) < zero_tol or abs(v - 2.0) < zero_tol:
        return Fraction(0, 1)
    for denom in (1, 2, 4, 8, 16, 32, 64, 128, 3, 6, 12, 24):
        num = round(v * denom)
        if num == 0 or num == 2 * denom:
            continue
        if abs(v - (num / denom)) < tol:
            return Fraction(int(num) % (2 * denom), denom)
    frac = Fraction(v).limit_denominator(10**12)
    if frac == 0 or frac == 2:
        frac = Fraction(v).limit_denominator(10**14)
    return frac % 2


def _emit_z_gate(c: zx.Circuit, q: int, p: Fraction) -> None:
    p = p % 2
    if p == 0:
        return
    if p == 1:
        c.add_gate("Z", q)
    elif p == Fraction(1, 2):
        c.add_gate("S", q)
    elif p == Fraction(3, 2):
        c.add_gate("S", q, adjoint=True)
    elif p == Fraction(1, 4):
        c.add_gate("T", q)
    elif p == Fraction(7, 4):
        c.add_gate("T", q, adjoint=True)
    else:
        c.add_gate("ZPhase", q, phase=p)


def _emit_x_gate(c: zx.Circuit, q: int, p: Fraction) -> None:
    p = p % 2
    if p == 0:
        return
    if p == 1:
        c.add_gate("NOT", q)
    else:
        c.add_gate("XPhase", q, phase=p)


def _emit_1q_zx_euler(c: zx.Circuit, q: int, alpha_pi: float, beta_pi: float, gamma_pi: float) -> None:
    """Emit minimal native PyZX 1Q gates for Rz(alpha*pi) * Rx(beta*pi) * Rz(gamma*pi)
    (execution order: Rz(gamma*pi) -> Rx(beta*pi) -> Rz(alpha*pi)).

    Explicitly recognizes exact 0-, 1-, and 2-gate native sequences (I, Rz, Rx, H,
    H-Rz, Rz-H, Rz-Rx, Rx-Rz) up to global phase using linear matrix-norm checks
    (tolerance 1e-11, avoiding quadratic trace-overlap angle dropping) so TKET TK1/U3
    fusion neither expands 1/2-gate native blocks nor fabricates spurious T gates.
    """
    tol = 1e-11
    inv_s2 = math.sqrt(0.5)
    H_MAT = ((complex(inv_s2, 0.0), complex(inv_s2, 0.0)), (complex(inv_s2, 0.0), complex(-inv_s2, 0.0)))

    def _rz(a: float):
        e = cmath.exp(-0.5j * a * math.pi)
        return ((e, 0.0j), (0.0j, e.conjugate()))

    def _rx(b: float):
        cs = math.cos(0.5 * b * math.pi)
        sn = -1.0j * math.sin(0.5 * b * math.pi)
        return ((complex(cs, 0.0), sn), (sn, complex(cs, 0.0)))

    def _mm(A, B):
        return (
            (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
            (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
        )

    def _proj_frob_dist(A, B) -> float:
        ov = (
            A[0][0] * B[0][0].conjugate()
            + A[0][1] * B[0][1].conjugate()
            + A[1][0] * B[1][0].conjugate()
            + A[1][1] * B[1][1].conjugate()
        )
        mag = abs(ov)
        if mag < 1e-15:
            return 2.0
        ph = ov / mag
        d2 = (
            abs(A[0][0] - ph * B[0][0]) ** 2
            + abs(A[0][1] - ph * B[0][1]) ** 2
            + abs(A[1][0] - ph * B[1][0]) ** 2
            + abs(A[1][1] - ph * B[1][1]) ** 2
        )
        return math.sqrt(d2)

    def _extract_pure_z(M) -> Optional[Fraction]:
        if abs(M[0][1]) < tol and abs(M[1][0]) < tol:
            ratio = M[1][1] / M[0][0]
            return snap_phase_multiple_of_pi(cmath.phase(ratio) / math.pi)
        return None

    def _extract_pure_x(M) -> Optional[Fraction]:
        if abs(M[0][0] - M[1][1]) < tol and abs(M[0][1] - M[1][0]) < tol:
            lam_plus = M[0][0] + M[0][1]
            lam_minus = M[0][0] - M[0][1]
            return snap_phase_multiple_of_pi(cmath.phase(lam_minus / lam_plus) / math.pi)
        return None

    U = _mm(_rz(alpha_pi), _mm(_rx(beta_pi), _rz(gamma_pi)))

    # 1. 0/1-gate pure Z rotation (including Identity)
    pz = _extract_pure_z(U)
    if pz is not None:
        _emit_z_gate(c, q, pz)
        return

    # 2. 1-gate pure X rotation
    px = _extract_pure_x(U)
    if px is not None:
        _emit_x_gate(c, q, px)
        return

    # 3. 1-gate Hadamard (linear projective Frobenius distance, immune to O(delta^2) trace collapse)
    if _proj_frob_dist(U, H_MAT) < tol:
        c.add_gate("HAD", q)
        return

    # 4. 2-gate H -> Z(p)  [U = Rz(p) * H  <=>  U * H = Rz(p)]
    pz_rh = _extract_pure_z(_mm(U, H_MAT))
    if pz_rh is not None:
        c.add_gate("HAD", q)
        _emit_z_gate(c, q, pz_rh)
        return

    # 5. 2-gate Z(p) -> H  [U = H * Rz(p)  <=>  H * U = Rz(p)]
    pz_lh = _extract_pure_z(_mm(H_MAT, U))
    if pz_lh is not None:
        _emit_z_gate(c, q, pz_lh)
        c.add_gate("HAD", q)
        return

    # 6. 2-gate Z(p) -> X(q)  [U = Rx(q) * Rz(p)]
    # Includes beta == 1 shifted-gauge cases (e.g., Y = Z->X, S->X) with zero spurious T gates.
    if abs(U[0][0]) < tol and abs(U[1][1]) < tol:
        # Pure anti-diagonal: X * Rz(p) with U01 / U10 = exp(i * p * pi)
        p = snap_phase_multiple_of_pi(cmath.phase(U[0][1] / U[1][0]) / math.pi)
        _emit_z_gate(c, q, p)
        c.add_gate("NOT", q)
        return
    if abs(U[0][0]) >= tol and abs(U[1][0]) >= tol:
        r_diag = U[1][1] / U[0][0]
        r_off_zx = U[0][1] / U[1][0]
        if abs(r_diag - r_off_zx) < tol:
            p_raw = cmath.phase(r_diag) / math.pi
            px2 = _extract_pure_x(_mm(U, _rz(-p_raw)))
            if px2 is not None:
                _emit_z_gate(c, q, snap_phase_multiple_of_pi(p_raw))
                _emit_x_gate(c, q, px2)
                return
        # 7. 2-gate X(q) -> Z(p)  [U = Rz(p) * Rx(q)]
        r_off_xz = U[1][0] / U[0][1] if abs(U[0][1]) >= tol else 0.0j
        if abs(r_diag - r_off_xz) < tol:
            p_raw = cmath.phase(r_diag) / math.pi
            px2 = _extract_pure_x(_mm(_rz(-p_raw), U))
            if px2 is not None:
                _emit_x_gate(c, q, px2)
                _emit_z_gate(c, q, snap_phase_multiple_of_pi(p_raw))
                return

    # 8. General 3-gate Euler fallback
    pg = snap_phase_multiple_of_pi(gamma_pi)
    pb = snap_phase_multiple_of_pi(beta_pi)
    pa = snap_phase_multiple_of_pi(alpha_pi)
    _emit_z_gate(c, q, pg)
    _emit_x_gate(c, q, pb)
    _emit_z_gate(c, q, pa)


def fold_nam_to_native_basic(c: zx.Circuit) -> zx.Circuit:
    """Exact local post-folding pass reversing NAM basis expansion:
      - Multi-gate Hadamard sandwiches H(q) - op_1 - ... - op_r - H(q) where every
        interior op on wire q is Z/Rz(q), X/Rx(q), CNOT(*, q) (target==q), or CZ(*, q)
      - Adjacent H-H -> I cancellation
      - Adjacent Z-rotation merging (e.g., T * T -> S) and adjacent X-rotation merging
    Used for multi-gate NAM post-folding on VOQC, Feynman -O2, and Random-60 Feynman -O3
    (see docs/BASELINE_CONFIGS.md and Appendix G Table S7 for single-gate vs. unfolded splits).
    """
    gates = list(c.to_basic_gates().gates)
    n = c.qubits

    def _is_h(g) -> bool:
        return getattr(g, "name", type(g).__name__).upper() == "HAD"

    def _is_zrot(g) -> bool:
        return getattr(g, "name", type(g).__name__).upper() in ("ZPHASE", "T", "S", "Z")

    def _is_xrot(g) -> bool:
        return getattr(g, "name", type(g).__name__).upper() in ("NOT", "X", "XPHASE")

    def _is_cx(g) -> bool:
        return getattr(g, "name", type(g).__name__).upper() in ("CNOT", "CX")

    def _is_cz(g) -> bool:
        return getattr(g, "name", type(g).__name__).upper() == "CZ"

    def _make_z_gate(q: int, p: Fraction):
        p = p % 2
        if p == 0:
            return None
        if p == 1:
            return zx.gates.Z(q)
        if p == Fraction(1, 2):
            return zx.gates.S(q)
        if p == Fraction(3, 2):
            return zx.gates.S(q, adjoint=True)
        if p == Fraction(1, 4):
            return zx.gates.T(q)
        if p == Fraction(7, 4):
            return zx.gates.T(q, adjoint=True)
        return zx.gates.ZPhase(q, phase=p)

    def _make_x_gate(q: int, p: Fraction):
        p = p % 2
        if p == 0:
            return None
        if p == 1:
            return zx.gates.NOT(q)
        return zx.gates.XPhase(q, phase=p)

    def _gate_qubits(g):
        return (g.control, g.target) if hasattr(g, "control") else (g.target,)

    changed = True
    while changed:
        changed = False
        m = len(gates)
        alive = [True] * m
        touched_2q = set()
        q_pos: List[List[int]] = [[] for _ in range(n)]
        for i, g in enumerate(gates):
            for q in _gate_qubits(g):
                q_pos[q].append(i)

        for q in range(n):
            seq = q_pos[q]
            k = 0
            L = len(seq)
            while k < L:
                i0 = seq[k]
                if not alive[i0]:
                    k += 1
                    continue
                if _is_zrot(gates[i0]) and k + 1 < L:
                    i1 = seq[k + 1]
                    if alive[i1] and _is_zrot(gates[i1]):
                        p = (Fraction(gates[i0].phase) + Fraction(gates[i1].phase)) % 2
                        alive[i1] = False
                        ng = _make_z_gate(q, p)
                        if ng is None:
                            alive[i0] = False
                        else:
                            gates[i0] = ng
                        changed = True
                        k += 2
                        continue
                if _is_xrot(gates[i0]) and k + 1 < L:
                    i1 = seq[k + 1]
                    if alive[i1] and _is_xrot(gates[i1]):
                        p = (Fraction(gates[i0].phase) + Fraction(gates[i1].phase)) % 2
                        alive[i1] = False
                        ng = _make_x_gate(q, p)
                        if ng is None:
                            alive[i0] = False
                        else:
                            gates[i0] = ng
                        changed = True
                        k += 2
                        continue
                if not _is_h(gates[i0]):
                    k += 1
                    continue
                if k + 1 < L:
                    i1 = seq[k + 1]
                    if alive[i1] and _is_h(gates[i1]):
                        alive[i0] = False
                        alive[i1] = False
                        changed = True
                        k += 2
                        continue
                # Generalized multi-gate sandwich: H(q) - [op_1 ... op_r] - H(q)
                r = k + 1
                while r < L:
                    ir = seq[r]
                    if not alive[ir]:
                        r += 1
                        continue
                    gr = gates[ir]
                    if _is_h(gr):
                        break
                    if _is_zrot(gr) or _is_xrot(gr):
                        r += 1
                        continue
                    if ir not in touched_2q and ((_is_cx(gr) and gr.target == q) or _is_cz(gr)):
                        r += 1
                        continue
                    r = -1
                    break
                if r >= k + 2 and r < L and alive[seq[r]] and _is_h(gates[seq[r]]):
                    alive[i0] = False
                    alive[seq[r]] = False
                    for j in range(k + 1, r):
                        ij = seq[j]
                        if not alive[ij]:
                            continue
                        gj = gates[ij]
                        if _is_zrot(gj):
                            ng = _make_x_gate(q, Fraction(gj.phase) % 2)
                            if ng is None:
                                alive[ij] = False
                            else:
                                gates[ij] = ng
                        elif _is_xrot(gj):
                            ng = _make_z_gate(q, Fraction(gj.phase) % 2)
                            if ng is None:
                                alive[ij] = False
                            else:
                                gates[ij] = ng
                        elif _is_cx(gj) and gj.target == q:
                            gates[ij] = zx.gates.CZ(gj.control, q)
                            touched_2q.add(ij)
                        elif _is_cz(gj):
                            other = gj.control if gj.target == q else gj.target
                            gates[ij] = zx.gates.CNOT(other, q)
                            touched_2q.add(ij)
                    changed = True
                    k = r + 1
                    continue
                k += 1
        if changed:
            gates = [g for g, ok in zip(gates, alive) if ok]

    out = zx.Circuit(n)
    out.gates = gates
    return out.to_basic_gates()


# ---------------------------------------------------------------------------
# 2. Qiskit 1.4.5 Adapters (optimization_level=3, seed_transpiler=42)
# ---------------------------------------------------------------------------

def pyzx_to_qiskit(c: zx.Circuit):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(c.qubits)
    for g in c.to_basic_gates().gates:
        gname = getattr(g, "name", type(g).__name__).upper()
        if gname == "HAD":
            qc.h(g.target)
        elif gname in ("CNOT", "CX"):
            qc.cx(g.control, g.target)
        elif gname == "CZ":
            qc.cz(g.control, g.target)
        elif gname == "SWAP":
            qc.swap(g.control, g.target)
        elif gname in ("ZPHASE", "T", "S", "Z"):
            p = Fraction(g.phase) % 2
            if p == 0:
                continue
            elif p == 1:
                qc.z(g.target)
            elif p == Fraction(1, 2):
                qc.s(g.target)
            elif p == Fraction(3, 2):
                qc.sdg(g.target)
            elif p == Fraction(1, 4):
                qc.t(g.target)
            elif p == Fraction(7, 4):
                qc.tdg(g.target)
            else:
                qc.rz(float(p) * math.pi, g.target)
        elif gname in ("XPHASE", "NOT", "X"):
            p = Fraction(g.phase) % 2
            if p == 0:
                continue
            elif p == 1:
                qc.x(g.target)
            elif p == Fraction(1, 2):
                qc.sx(g.target)
            else:
                qc.rx(float(p) * math.pi, g.target)
        else:
            raise ValueError(f"Unsupported PyZX gate for Qiskit conversion: {g}")
    return qc


def qiskit_to_pyzx(qc) -> zx.Circuit:
    c = zx.Circuit(qc.num_qubits)
    q_index = {bit: idx for idx, bit in enumerate(qc.qubits)}

    for inst in qc.data:
        op = inst.operation
        name = op.name.lower()
        qs = [q_index[b] for b in inst.qubits]
        if name in ("id", "barrier", "delay"):
            continue
        elif name == "h":
            c.add_gate("HAD", qs[0])
        elif name == "x":
            c.add_gate("NOT", qs[0])
        elif name == "z":
            c.add_gate("Z", qs[0])
        elif name == "y":
            c.add_gate("Z", qs[0])
            c.add_gate("NOT", qs[0])
        elif name == "s":
            c.add_gate("S", qs[0])
        elif name == "sdg":
            c.add_gate("S", qs[0], adjoint=True)
        elif name == "t":
            c.add_gate("T", qs[0])
        elif name == "tdg":
            c.add_gate("T", qs[0], adjoint=True)
        elif name == "sx":
            c.add_gate("XPhase", qs[0], phase=Fraction(1, 2))
        elif name == "sxdg":
            c.add_gate("XPhase", qs[0], phase=Fraction(3, 2))
        elif name in ("rz", "p", "u1"):
            p = snap_phase_multiple_of_pi(float(op.params[0]) / math.pi)
            if p != 0:
                c.add_gate("ZPhase", qs[0], phase=p)
        elif name == "rx":
            p = snap_phase_multiple_of_pi(float(op.params[0]) / math.pi)
            if p != 0:
                c.add_gate("XPhase", qs[0], phase=p)
        elif name == "ry":
            p = snap_phase_multiple_of_pi(float(op.params[0]) / math.pi)
            if p != 0:
                c.add_gate("S", qs[0], adjoint=True)
                c.add_gate("XPhase", qs[0], phase=p)
                c.add_gate("S", qs[0])
        elif name in ("u", "u3"):
            theta, phi, lam = (float(x) for x in op.params)
            _emit_1q_zx_euler(c, qs[0], phi / math.pi + 0.5, theta / math.pi, lam / math.pi - 0.5)
        elif name in ("cx", "cnot"):
            c.add_gate("CNOT", qs[0], qs[1])
        elif name == "cz":
            c.add_gate("CZ", qs[0], qs[1])
        elif name == "swap":
            c.add_gate("SWAP", qs[0], qs[1])
        else:
            raise ValueError(f"Unsupported Qiskit op {name!r}")
    return c


def run_qiskit_level3_nisq(circuit: zx.Circuit, seed: int = 42) -> zx.Circuit:
    """Qiskit 1.4.5 optimization_level=3 targeting NISQ basis (all-to-all)."""
    from qiskit import transpile

    qc = pyzx_to_qiskit(circuit)
    out = transpile(qc, basis_gates=QISKIT_NISQ_BASIS, optimization_level=3, seed_transpiler=seed)
    return qiskit_to_pyzx(out)


def run_qiskit_level3_basic_basis(circuit: zx.Circuit, seed: int = 42) -> zx.Circuit:
    """Qiskit 1.4.5 optimization_level=3 targeting input-preserving BasicBasis (Fig. 2, Table S3)."""
    from qiskit import transpile

    qc = pyzx_to_qiskit(circuit)
    out = transpile(qc, basis_gates=QISKIT_BASIC_BASIS, optimization_level=3, seed_transpiler=seed)
    return qiskit_to_pyzx(out)


# ---------------------------------------------------------------------------
# 3. Quantinuum TKET (`pytket` 1.22.0) Adapters
# ---------------------------------------------------------------------------

def pyzx_to_tket(c: zx.Circuit):
    from pytket import Circuit as TkCircuit

    tkc = TkCircuit(c.qubits)
    for g in c.to_basic_gates().gates:
        gname = getattr(g, "name", type(g).__name__).upper()
        if gname == "HAD":
            tkc.H(g.target)
        elif gname in ("CNOT", "CX"):
            tkc.CX(g.control, g.target)
        elif gname == "CZ":
            tkc.CZ(g.control, g.target)
        elif gname == "SWAP":
            tkc.SWAP(g.control, g.target)
        elif gname in ("ZPHASE", "T", "S", "Z"):
            p = Fraction(g.phase) % 2
            if p == 0:
                continue
            elif p == 1:
                tkc.Z(g.target)
            elif p == Fraction(1, 2):
                tkc.S(g.target)
            elif p == Fraction(3, 2):
                tkc.Sdg(g.target)
            elif p == Fraction(1, 4):
                tkc.T(g.target)
            elif p == Fraction(7, 4):
                tkc.Tdg(g.target)
            else:
                tkc.Rz(float(p), g.target)
        elif gname in ("XPHASE", "NOT", "X"):
            p = Fraction(g.phase) % 2
            if p == 0:
                continue
            elif p == 1:
                tkc.X(g.target)
            elif p == Fraction(1, 2):
                tkc.SX(g.target)
            else:
                tkc.Rx(float(p), g.target)
        else:
            raise ValueError(f"Unsupported PyZX gate for TKET conversion: {g}")
    return tkc


def tket_to_pyzx(tkc) -> zx.Circuit:
    from pytket.circuit import OpType

    tkc = tkc.copy()
    tkc.replace_implicit_wire_swaps()

    c = zx.Circuit(tkc.n_qubits)
    q_map = {q: idx for idx, q in enumerate(tkc.qubits)}

    for cmd in tkc.get_commands():
        op = cmd.op
        oty = op.type
        qs = [q_map[q] for q in cmd.qubits]
        params = list(op.params)  # pytket half-turns (multiples of pi)

        if oty in (OpType.noop, OpType.Barrier):
            continue
        elif oty == OpType.H:
            c.add_gate("HAD", qs[0])
        elif oty == OpType.X:
            c.add_gate("NOT", qs[0])
        elif oty == OpType.Z:
            c.add_gate("Z", qs[0])
        elif oty == OpType.Y:
            c.add_gate("Z", qs[0])
            c.add_gate("NOT", qs[0])
        elif oty == OpType.S:
            c.add_gate("S", qs[0])
        elif oty == OpType.Sdg:
            c.add_gate("S", qs[0], adjoint=True)
        elif oty == OpType.T:
            c.add_gate("T", qs[0])
        elif oty == OpType.Tdg:
            c.add_gate("T", qs[0], adjoint=True)
        elif oty in (OpType.SX, OpType.V):
            c.add_gate("XPhase", qs[0], phase=Fraction(1, 2))
        elif oty in (OpType.SXdg, OpType.Vdg):
            c.add_gate("XPhase", qs[0], phase=Fraction(3, 2))
        elif oty in (OpType.Rz, OpType.U1):
            p = snap_phase_multiple_of_pi(float(params[0]))
            if p != 0:
                c.add_gate("ZPhase", qs[0], phase=p)
        elif oty == OpType.Rx:
            p = snap_phase_multiple_of_pi(float(params[0]))
            if p != 0:
                c.add_gate("XPhase", qs[0], phase=p)
        elif oty == OpType.Ry:
            p = snap_phase_multiple_of_pi(float(params[0]))
            if p != 0:
                c.add_gate("S", qs[0], adjoint=True)
                c.add_gate("XPhase", qs[0], phase=p)
                c.add_gate("S", qs[0])
        elif oty == OpType.TK1:
            alpha, beta, gamma = (float(x) for x in params)
            _emit_1q_zx_euler(c, qs[0], alpha, beta, gamma)
        elif oty == OpType.U3:
            theta, phi, lam = (float(x) for x in params)
            _emit_1q_zx_euler(c, qs[0], phi + 0.5, theta, lam - 0.5)
        elif oty == OpType.CX:
            c.add_gate("CNOT", qs[0], qs[1])
        elif oty == OpType.CZ:
            c.add_gate("CZ", qs[0], qs[1])
        elif oty == OpType.SWAP:
            c.add_gate("SWAP", qs[0], qs[1])
        else:
            raise ValueError(f"Unsupported TKET OpType {oty}")
    return c


def run_tket_full_peephole(circuit: zx.Circuit, allow_swaps: bool = False) -> zx.Circuit:
    """pytket 1.22.0 FullPeepholeOptimise (allow_swaps=False for fixed-wire-order unitary
    scoring without 3-CNOT wire-swap penalties) + RemoveRedundancies + exact 1Q canonicalization."""
    from pytket.passes import FullPeepholeOptimise, RemoveRedundancies

    tkc = pyzx_to_tket(circuit)
    FullPeepholeOptimise(allow_swaps=allow_swaps).apply(tkc)
    RemoveRedundancies().apply(tkc)
    tkc.replace_implicit_wire_swaps()
    return tket_to_pyzx(tkc)


# ---------------------------------------------------------------------------
# 4. PyZX 0.10.0 and QuiZX 0.3.0 Baselines & Composed Pipelines
# ---------------------------------------------------------------------------

def run_pyzx_teleport_reduce(circuit: zx.Circuit, basic_opt: bool = True) -> zx.Circuit:
    """PyZX 0.10.0 teleport_reduce, optionally followed by basic_optimization (default True)."""
    g = circuit.to_graph()
    g = zx.teleport_reduce(g)
    c_out = zx.Circuit.from_graph(g)
    return zx.optimize.basic_optimization(c_out.to_basic_gates()) if basic_opt else c_out.to_basic_gates()


def run_pyzx_teleport_then_tket(circuit: zx.Circuit, allow_swaps: bool = False) -> zx.Circuit:
    """Standard composed PyZX-TP -> TKET pipeline (retaining PyZX basic_optimization, Fig. 3)."""
    c_tp = run_pyzx_teleport_reduce(circuit, basic_opt=True)
    return run_tket_full_peephole(c_tp, allow_swaps=allow_swaps)


def run_pyzx_teleport_raw_then_tket(circuit: zx.Circuit, allow_swaps: bool = False) -> zx.Circuit:
    """Composed PyZX-T* -> TKET pipeline (without PyZX basic_optimization, Appendix D.1)."""
    c_tp = run_pyzx_teleport_reduce(circuit, basic_opt=False)
    return run_tket_full_peephole(c_tp, allow_swaps=allow_swaps)


def run_pyzx_full_reduce_plus_basic_opt(circuit: zx.Circuit) -> zx.Circuit:
    """PyZX 0.10.0 full_reduce + extract_circuit (defaults) + basic_optimization."""
    g = circuit.to_graph()
    zx.full_reduce(g)
    g.normalize()
    ext = zx.extract_circuit(g.copy())
    return zx.optimize.basic_optimization(ext.to_basic_gates())


def run_pyzx_todd_full_optimize(circuit: zx.Circuit) -> zx.Circuit:
    """PyZX 0.10.0 full_optimize (phase-block + TODD; Clifford+T circuits only)."""
    return zx.optimize.full_optimize(circuit.copy().to_basic_gates(), quiet=True)


def run_quizx_full_simp_basic_opt(circuit: zx.Circuit) -> zx.Circuit:
    """QuiZX 0.3.0 Rust full_simp + extract_circuit + PyZX basic_optimization."""
    import quizx  # type: ignore

    g = circuit.to_graph(backend="quizx-vec")
    quizx.full_simp(g)
    c_ext = quizx.extract_circuit(g)
    return zx.optimize.basic_optimization(c_ext.to_basic_gates())
