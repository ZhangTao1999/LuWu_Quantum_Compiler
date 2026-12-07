"""Standalone deterministic generators for scalable unitary benchmark circuits.

Includes parametric families matching the paper's scaling and structured suites:
  - Cuccaro MAJ/UMA ripple-carry adders (`build_cuccaro_adder`, 2n+2 qubits)
  - V-chain multi-control Toffoli / MCX cascades (`build_tof_n`, 2n-1 qubits)
  - Barenco recursive Toffoli (`build_barenco_tof`, 2n-1 qubits)
  - Pauli-Trotter ZZ + XX + 3-body Jordan-Wigner simulation (`build_pauli_trotter`)
  - Log-truncated Approximate QFT (`build_approx_qft`)
  - QAOA MaxCut ring-plus-chords ansatz (`build_qaoa_ring_chords`)
  - Classic Clifford+T arithmetic (`build_mod5_4`, `build_vbe_adder_3`)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import random
from typing import List, Optional

import pyzx as zx


@dataclass
class UnitaryBenchmark:
    name: str
    family: str
    circuit: zx.Circuit


def _add_toffoli(c: zx.Circuit, ctrl1: int, ctrl2: int, targ: int) -> None:
    """Standard 7-T, 6-CNOT Clifford+T Toffoli decomposition."""
    c.add_gate("HAD", targ)
    c.add_gate("CNOT", ctrl2, targ)
    c.add_gate("ZPhase", targ, phase=Fraction(-1, 4))
    c.add_gate("CNOT", ctrl1, targ)
    c.add_gate("ZPhase", targ, phase=Fraction(1, 4))
    c.add_gate("CNOT", ctrl2, targ)
    c.add_gate("ZPhase", targ, phase=Fraction(-1, 4))
    c.add_gate("CNOT", ctrl1, targ)
    c.add_gate("ZPhase", ctrl2, phase=Fraction(1, 4))
    c.add_gate("ZPhase", targ, phase=Fraction(1, 4))
    c.add_gate("HAD", targ)
    c.add_gate("CNOT", ctrl1, ctrl2)
    c.add_gate("ZPhase", ctrl1, phase=Fraction(1, 4))
    c.add_gate("ZPhase", ctrl2, phase=Fraction(-1, 4))
    c.add_gate("CNOT", ctrl1, ctrl2)


def build_mod5_4() -> zx.Circuit:
    """Synthetic 5-qubit mod5_4 Clifford+T benchmark (67 basic gates via 4 standard Toffolis;
    Nam's canonical benchmark file in results/exp17_g33_mod5_4_trace.json has 63 basic gates, depth 48)."""
    c = zx.Circuit(5)
    c.add_gate("XPhase", 4, phase=Fraction(1, 1))
    c.add_gate("HAD", 4)
    _add_toffoli(c, 0, 3, 4)
    _add_toffoli(c, 2, 3, 4)
    c.add_gate("CNOT", 3, 4)
    _add_toffoli(c, 1, 2, 4)
    c.add_gate("CNOT", 2, 4)
    _add_toffoli(c, 0, 1, 4)
    c.add_gate("CNOT", 1, 4)
    c.add_gate("CNOT", 0, 4)
    c.add_gate("HAD", 4)
    return c.to_basic_gates()


def build_vbe_adder_3() -> zx.Circuit:
    """10-qubit Vedral-Barenco-Ekert 3-bit quantum ripple-carry adder."""
    c = zx.Circuit(10)

    def carry(ci: int, a: int, b: int, co: int) -> None:
        _add_toffoli(c, a, b, co)
        c.add_gate("CNOT", a, b)
        _add_toffoli(c, ci, b, co)

    def carry_dg(ci: int, a: int, b: int, co: int) -> None:
        _add_toffoli(c, ci, b, co)
        c.add_gate("CNOT", a, b)
        _add_toffoli(c, a, b, co)

    def sum_gate(ci: int, a: int, b: int) -> None:
        c.add_gate("CNOT", a, b)
        c.add_gate("CNOT", ci, b)

    carry(0, 1, 2, 3)
    carry(3, 4, 5, 6)
    carry(6, 7, 8, 9)
    c.add_gate("CNOT", 7, 8)
    sum_gate(6, 7, 8)
    carry_dg(3, 4, 5, 6)
    sum_gate(3, 4, 5)
    carry_dg(0, 1, 2, 3)
    sum_gate(0, 1, 2)
    return c.to_basic_gates()


def build_cuccaro_adder(n_bits: int) -> zx.Circuit:
    """Cuccaro et al. ripple-carry MAJ/UMA adder on 2*n_bits + 2 qubits."""
    if n_bits < 1:
        raise ValueError("n_bits must be >= 1")
    n_qubits = 2 * n_bits + 2
    c = zx.Circuit(n_qubits)

    def maj(x: int, y: int, z: int) -> None:
        c.add_gate("CNOT", z, y)
        c.add_gate("CNOT", z, x)
        _add_toffoli(c, x, y, z)

    def uma(x: int, y: int, z: int) -> None:
        _add_toffoli(c, x, y, z)
        c.add_gate("CNOT", z, x)
        c.add_gate("CNOT", x, y)

    maj(0, 1, 2)
    for i in range(1, n_bits):
        maj(2 * i, 2 * i + 1, 2 * i + 2)
    c.add_gate("CNOT", 2 * n_bits, 2 * n_bits + 1)
    for i in range(n_bits - 1, 0, -1):
        uma(2 * i, 2 * i + 1, 2 * i + 2)
    uma(0, 1, 2)
    return c.to_basic_gates()


def build_tof_n(n_controls: int) -> zx.Circuit:
    """V-chain multi-control Toffoli (MCX) on 2*n_controls - 1 qubits."""
    if n_controls < 2:
        raise ValueError("n_controls must be >= 2")
    n_qubits = 2 * n_controls - 1
    c = zx.Circuit(n_qubits)
    target = n_qubits - 1
    if n_controls == 2:
        _add_toffoli(c, 0, 1, 2)
        return c.to_basic_gates()

    _add_toffoli(c, 0, 1, n_controls)
    for i in range(2, n_controls - 1):
        _add_toffoli(c, i, n_controls + i - 2, n_controls + i - 1)
    _add_toffoli(c, n_controls - 1, 2 * n_controls - 3, target)
    for i in range(n_controls - 2, 1, -1):
        _add_toffoli(c, i, n_controls + i - 2, n_controls + i - 1)
    _add_toffoli(c, 0, 1, n_controls)
    return c.to_basic_gates()


def build_barenco_tof(n_controls: int) -> zx.Circuit:
    """Barenco double-V-chain Toffoli on 2*n_controls - 1 qubits."""
    if n_controls < 3:
        raise ValueError("n_controls must be >= 3")
    n_qubits = 2 * n_controls - 1
    c = zx.Circuit(n_qubits)
    target = n_qubits - 1
    for _ in range(2):
        _add_toffoli(c, n_controls - 1, 2 * n_controls - 3, target)
        for i in range(n_controls - 2, 1, -1):
            _add_toffoli(c, i, n_controls + i - 2, n_controls + i - 1)
        _add_toffoli(c, 0, 1, n_controls)
        for i in range(2, n_controls - 1):
            _add_toffoli(c, i, n_controls + i - 2, n_controls + i - 1)
    return c.to_basic_gates()


def build_pauli_trotter(n_qubits: int, steps: int = 2) -> zx.Circuit:
    """Multi-qubit Pauli-string Trotter simulation circuit (ZZ + XX + 3-body ZXZ)."""
    if n_qubits < 2:
        raise ValueError("n_qubits must be >= 2")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    c = zx.Circuit(n_qubits)
    for _ in range(steps):
        angle = Fraction(1, 4)
        for i in range(n_qubits - 1):
            c.add_gate("CNOT", i, i + 1)
            c.add_gate("ZPhase", i + 1, phase=angle)
            c.add_gate("CNOT", i, i + 1)
            c.add_gate("HAD", i)
            c.add_gate("HAD", i + 1)
            c.add_gate("CNOT", i, i + 1)
            c.add_gate("ZPhase", i + 1, phase=angle)
            c.add_gate("CNOT", i, i + 1)
            c.add_gate("HAD", i)
            c.add_gate("HAD", i + 1)
        for i in range(n_qubits - 2):
            c.add_gate("HAD", i + 1)
            c.add_gate("CNOT", i, i + 1)
            c.add_gate("CNOT", i + 1, i + 2)
            c.add_gate("ZPhase", i + 2, phase=angle)
            c.add_gate("CNOT", i + 1, i + 2)
            c.add_gate("CNOT", i, i + 1)
            c.add_gate("HAD", i + 1)
    return c.to_basic_gates()


def build_approx_qft(n_qubits: int, max_dist: Optional[int] = None) -> zx.Circuit:
    """Log-truncated Approximate QFT with O(n log n) controlled-phase rotations."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    if max_dist is None:
        max_dist = max(4, int(math.ceil(math.log2(max(2, n_qubits)))))
    elif max_dist <= 0:
        raise ValueError("max_dist must be >= 1")
    c = zx.Circuit(n_qubits)
    for i in range(n_qubits):
        c.add_gate("HAD", i)
        upper = min(n_qubits, i + max_dist)
        for j in range(i + 1, upper):
            k = j - i + 1
            denom = min(2 ** (k - 1), 64)
            theta = Fraction(1, 2 * denom)
            c.add_gate("ZPhase", i, phase=theta)
            c.add_gate("ZPhase", j, phase=theta)
            c.add_gate("CNOT", i, j)
            c.add_gate("ZPhase", j, phase=-theta)
            c.add_gate("CNOT", i, j)
    for i in range(n_qubits // 2):
        j = n_qubits - 1 - i
        c.add_gate("CNOT", i, j)
        c.add_gate("CNOT", j, i)
        c.add_gate("CNOT", i, j)
    return c.to_basic_gates()


def build_qaoa_ring_chords(n_qubits: int, layers: int = 2) -> zx.Circuit:
    """QAOA MaxCut ansatz on a ring-plus-chords graph."""
    if n_qubits < 4:
        raise ValueError("n_qubits must be >= 4")
    if layers < 1:
        raise ValueError("layers must be >= 1")
    c = zx.Circuit(n_qubits)
    edges = [(i, (i + 1) % n_qubits) for i in range(n_qubits)]
    for i in range(0, n_qubits // 2):
        edges.append((i, (i + n_qubits // 2) % n_qubits))
    for q in range(n_qubits):
        c.add_gate("HAD", q)
    for layer in range(layers):
        gamma = Fraction(1, 4) if layer % 2 == 0 else Fraction(3, 8)
        beta = Fraction(1, 4) if layer % 2 == 0 else Fraction(1, 8)
        for u, v in edges:
            c.add_gate("CNOT", u, v)
            c.add_gate("ZPhase", v, phase=gamma)
            c.add_gate("CNOT", u, v)
        for q in range(n_qubits):
            c.add_gate("XPhase", q, phase=beta)
    return c.to_basic_gates()


def build_qft(n_qubits: int, truncate_denom: int = 16) -> zx.Circuit:
    """Exact or denominator-capped QFT circuit on `n_qubits`."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    if truncate_denom < 1:
        raise ValueError("truncate_denom must be >= 1")
    c = zx.Circuit(n_qubits)
    for i in range(n_qubits):
        c.add_gate("HAD", i)
        for j in range(i + 1, n_qubits):
            k = j - i + 1
            denom = min(2 ** (k - 1), truncate_denom)
            theta = Fraction(1, 2 * denom)
            c.add_gate("ZPhase", i, phase=theta)
            c.add_gate("ZPhase", j, phase=theta)
            c.add_gate("CNOT", i, j)
            c.add_gate("ZPhase", j, phase=-theta)
            c.add_gate("CNOT", i, j)
    for i in range(n_qubits // 2):
        j = n_qubits - 1 - i
        c.add_gate("CNOT", i, j)
        c.add_gate("CNOT", j, i)
        c.add_gate("CNOT", i, j)
    return c.to_basic_gates()


def build_mqt_ghz(n_qubits: int) -> zx.Circuit:
    """Synthetic GHZ state preparation using CZ + H decomposition."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    c = zx.Circuit(n_qubits)
    c.add_gate("HAD", 0)
    for i in range(n_qubits - 1):
        c.add_gate("HAD", i + 1)
        c.add_gate("CZ", i, i + 1)
        c.add_gate("HAD", i + 1)
    return c.to_basic_gates()


def build_mqt_graphstate_ring_chords(n_qubits: int) -> zx.Circuit:
    """Synthetic GraphState circuit on a ring-plus-chords graph with H-CX-H CZ expansion."""
    if n_qubits < 4:
        raise ValueError("n_qubits must be >= 4")
    c = zx.Circuit(n_qubits)
    for q in range(n_qubits):
        c.add_gate("HAD", q)
    for i in range(n_qubits):
        j = (i + 1) % n_qubits
        c.add_gate("HAD", j)
        c.add_gate("CNOT", i, j)
        c.add_gate("HAD", j)
    for i in range(0, n_qubits // 2, 2):
        j = (i + n_qubits // 2) % n_qubits
        c.add_gate("HAD", j)
        c.add_gate("CNOT", i, j)
        c.add_gate("HAD", j)
    return c.to_basic_gates()


def build_mqt_bv(n_qubits: int) -> zx.Circuit:
    """Synthetic Bernstein-Vazirani circuit on `n_qubits`."""
    if n_qubits < 2:
        raise ValueError("n_qubits must be >= 2")
    c = zx.Circuit(n_qubits)
    anc = n_qubits - 1
    c.add_gate("NOT", anc)
    for q in range(n_qubits):
        c.add_gate("HAD", q)
    for q in range(n_qubits - 1):
        if (q * 3 + 1) % 2 == 1:
            c.add_gate("CNOT", q, anc)
        else:
            c.add_gate("CNOT", q, anc)
            c.add_gate("CNOT", q, anc)
    for q in range(n_qubits - 1):
        c.add_gate("HAD", q)
    return c.to_basic_gates()


def build_mqt_dj(n_qubits: int) -> zx.Circuit:
    """Synthetic Deutsch-Jozsa balanced oracle circuit on `n_qubits`."""
    if n_qubits < 2:
        raise ValueError("n_qubits must be >= 2")
    c = zx.Circuit(n_qubits)
    anc = n_qubits - 1
    c.add_gate("NOT", anc)
    for q in range(n_qubits):
        c.add_gate("HAD", q)
    for q in range(n_qubits - 1):
        if q % 2 == 0:
            c.add_gate("NOT", q)
        c.add_gate("CNOT", q, anc)
        if q % 2 == 0:
            c.add_gate("NOT", q)
    for q in range(n_qubits - 1):
        c.add_gate("HAD", q)
    return c.to_basic_gates()


def build_mqt_qpe_exact(n_qubits: int) -> zx.Circuit:
    """Synthetic Quantum Phase Estimation (n_qubits-1 counting qubits + 1 eigenstate qubit)."""
    if n_qubits < 2:
        raise ValueError("n_qubits must be >= 2")
    c = zx.Circuit(n_qubits)
    psi = n_qubits - 1
    c.add_gate("NOT", psi)
    n_cnt = n_qubits - 1
    for q in range(n_cnt):
        c.add_gate("HAD", q)
        denom = min(32, 2 ** ((q % 5) + 1))
        theta = Fraction(1, denom)
        c.add_gate("ZPhase", q, phase=theta)
        c.add_gate("ZPhase", psi, phase=theta)
        c.add_gate("CNOT", q, psi)
        c.add_gate("ZPhase", psi, phase=-theta)
        c.add_gate("CNOT", q, psi)
    for i in range(n_cnt // 2):
        j = n_cnt - 1 - i
        c.add_gate("CNOT", i, j)
        c.add_gate("CNOT", j, i)
        c.add_gate("CNOT", i, j)
    for i in range(n_cnt - 1, -1, -1):
        for j in range(n_cnt - 1, i, -1):
            denom = min(32, 2 ** (j - i + 1))
            theta = Fraction(-1, 2 * denom)
            c.add_gate("ZPhase", i, phase=theta)
            c.add_gate("ZPhase", j, phase=theta)
            c.add_gate("CNOT", i, j)
            c.add_gate("ZPhase", j, phase=-theta)
            c.add_gate("CNOT", i, j)
        c.add_gate("HAD", i)
    return c.to_basic_gates()


def build_gf2_mult_circuit(m: int) -> zx.Circuit:
    """Schoolbook GF(2^m) modular multiplication circuit on 3m qubits (N = Theta(m^2))."""
    if m < 1:
        raise ValueError("m must be >= 1")
    c = zx.Circuit(3 * m)
    for i in range(m):
        for j in range(m):
            k = (i + j) % m
            _add_toffoli(c, i, m + j, 2 * m + k)
    return c.to_basic_gates()


def build_4body_chemistry_n4(n_orb: int, seed: int = 42) -> zx.Circuit:
    """Synthetic Jordan-Wigner two-body electronic-structure parity-gadget circuit
    on `n_orb` qubits (N = Theta(n^4)), matching Fig. 4(a) and Table S6 exactly
    (366 to 83,715 basic gates for n_orb = 6..20).
    """
    if n_orb < 4:
        raise ValueError("n_orb must be >= 4")
    rng = random.Random(seed + n_orb)
    c = zx.Circuit(n_orb)
    # 1-body on-site Z and hopping terms (O(n^2))
    for p in range(n_orb):
        c.add_gate("ZPhase", p, phase=Fraction(rng.randint(1, 7), 8))
        for q in range(p + 1, n_orb):
            ang = Fraction(rng.randint(1, 15), 16)
            c.add_gate("HAD", p)
            c.add_gate("HAD", q)
            c.add_gate("CNOT", p, q)
            c.add_gate("ZPhase", q, phase=ang)
            c.add_gate("CNOT", p, q)
            c.add_gate("HAD", p)
            c.add_gate("HAD", q)
    # 2-body four-orbital double-excitation parity ladders exp(-i * theta * X_p Y_q X_r X_s)
    for p in range(n_orb):
        for q in range(p + 1, n_orb):
            for r in range(q + 1, n_orb):
                for s in range(r + 1, n_orb):
                    ang = Fraction(rng.randint(1, 31), 32)
                    c.add_gate("HAD", p)
                    c.add_gate("S", q, adjoint=True)
                    c.add_gate("HAD", q)
                    c.add_gate("HAD", r)
                    c.add_gate("HAD", s)
                    c.add_gate("CNOT", p, q)
                    c.add_gate("CNOT", q, r)
                    c.add_gate("CNOT", r, s)
                    c.add_gate("ZPhase", s, phase=ang)
                    c.add_gate("CNOT", r, s)
                    c.add_gate("CNOT", q, r)
                    c.add_gate("CNOT", p, q)
                    c.add_gate("HAD", s)
                    c.add_gate("HAD", r)
                    c.add_gate("HAD", q)
                    c.add_gate("S", q)
                    c.add_gate("HAD", p)
    return c.to_basic_gates()


def get_demo_unitary_suite() -> List[UnitaryBenchmark]:
    """Compact suite of small + medium scalable circuits suitable for quick local runs."""
    return [
        UnitaryBenchmark("mod5_4", "arithmetic", build_mod5_4()),
        UnitaryBenchmark("vbe_adder_3", "arithmetic", build_vbe_adder_3()),
        UnitaryBenchmark("cuccaro_adder_4 (10q)", "adder", build_cuccaro_adder(4)),
        UnitaryBenchmark("cuccaro_adder_32 (66q)", "adder", build_cuccaro_adder(32)),
        UnitaryBenchmark("tof_16 (31q)", "toffoli", build_tof_n(16)),
        UnitaryBenchmark("pauli_trotter_24q", "simulation", build_pauli_trotter(24, steps=2)),
        UnitaryBenchmark("approx_qft_16q", "qft", build_approx_qft(16)),
    ]
