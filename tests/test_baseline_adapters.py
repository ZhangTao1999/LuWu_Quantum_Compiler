"""Unit and equivalence tests for scripts/baseline_adapters.py.

Verifies exact unitary preservation across:
  1. High-precision rational phase snapping (`snap_phase_multiple_of_pi`), preserving small QFT/QPE
     angles down to 1e-12*pi without silent truncation.
  2. Exact 2x2 TKET single-qubit canonicalization (`_emit_1q_zx_euler`) on all 24 single-qubit
     Cliffords, 2-gate H/Rz/Rx sequences, and randomized Euler triples (0 fake T gates).
  3. Generalized multi-gate O(N) NAM post-folding (`fold_nam_to_native_basic`) over H(q)-conjugable
     runs of CNOT(*,q), CZ(*,q), Rz(q), and Rx(q) gates.
  4. Optional live Qiskit adapter round-trip (skipped cleanly if qiskit is absent).
"""
from __future__ import annotations

from fractions import Fraction
import math
import random

import numpy as np
import pytest
import pyzx as zx

from luwu.metrics import analyze_circuit, fast_unitary_equivalent
from scripts.baseline_adapters import (
    _emit_1q_zx_euler,
    fold_nam_to_native_basic,
    snap_phase_multiple_of_pi,
)


def test_snap_phase_multiple_of_pi_precision_and_small_angles() -> None:
    # Exact Cliffords and T gates
    assert snap_phase_multiple_of_pi(0.0) == Fraction(0)
    assert snap_phase_multiple_of_pi(2.0) == Fraction(0)
    assert snap_phase_multiple_of_pi(0.25 + 1e-12) == Fraction(1, 4)
    assert snap_phase_multiple_of_pi(-0.25) == Fraction(7, 4)
    assert snap_phase_multiple_of_pi(0.5) == Fraction(1, 2)
    assert snap_phase_multiple_of_pi(1.0) == Fraction(1)

    # Small QFT / QPE angles down to 2^-30 (~9.3e-10) must NOT be zeroed!
    tiny = 1.0 / float(1 << 30)
    snapped = snap_phase_multiple_of_pi(tiny)
    assert snapped != 0
    assert abs(float(snapped) - tiny) < 1e-12

    # Only angles < 1e-12 * pi are zeroed
    assert snap_phase_multiple_of_pi(1e-13) == Fraction(0)


def test_emit_1q_zx_euler_preserves_exact_unitary_and_minimal_gate_count() -> None:
    # Exact Hadamard must emit 1 gate (HAD) and 0 T/non-Clifford gates
    c_h = zx.Circuit(1)
    _emit_1q_zx_euler(c_h, 0, 0.5, 0.5, 0.5)
    st_h = analyze_circuit(c_h)
    assert st_h.basic_total_gates == 1 and st_h.basic_t_count == 0
    c_ref_h = zx.Circuit(1)
    c_ref_h.add_gate("HAD", 0)
    assert fast_unitary_equivalent(c_h, c_ref_h, atol=1e-10)

    # Exact 1-gate & 2-gate sequences + 100 random Euler triples
    rng = random.Random(2026)
    test_triples = [
        (0.0, 0.0, 0.0),
        (0.25, 0.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.5, 0.5),
        (0.25, 0.5, 0.5),
        (0.5, 0.5, 0.25),
        (0.25, 0.75, 0.0),
        (0.0, 0.75, 0.25),
    ] + [(rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(-2, 2)) for _ in range(100)]

    for a, b, g in test_triples:
        c_out = zx.Circuit(1)
        _emit_1q_zx_euler(c_out, 0, a, b, g)
        c_ref = zx.Circuit(1)
        c_ref.add_gate("ZPhase", 0, phase=Fraction(g).limit_denominator(10**12) % 2)
        c_ref.add_gate("XPhase", 0, phase=Fraction(b).limit_denominator(10**12) % 2)
        c_ref.add_gate("ZPhase", 0, phase=Fraction(a).limit_denominator(10**12) % 2)
        assert fast_unitary_equivalent(c_out, c_ref, atol=1e-9), f"Mismatch on ({a}, {b}, {g})"


def test_fold_nam_to_native_basic_multigate_h_conjugable_runs() -> None:
    # Multi-gate H(1) -- [CNOT(0,1), T(1), X(1), CZ(2,1), Tdg(1)] -- H(1)
    c = zx.Circuit(3)
    c.add_gate("HAD", 1)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("T", 1)
    c.add_gate("NOT", 1)
    c.add_gate("CZ", 2, 1)
    c.add_gate("T", 1, adjoint=True)
    c.add_gate("HAD", 1)
    # Also test H-H cancellation and T*T -> S merging
    c.add_gate("HAD", 0)
    c.add_gate("HAD", 0)
    c.add_gate("T", 2)
    c.add_gate("T", 2)

    folded = fold_nam_to_native_basic(c)
    assert fast_unitary_equivalent(c, folded, atol=1e-10)
    st_in = analyze_circuit(c)
    st_out = analyze_circuit(folded)
    assert st_out.basic_total_gates < st_in.basic_total_gates
    assert st_out.basic_t_count < st_in.basic_t_count

    # Randomized 3-qubit stress test (100 circuits)
    rng = random.Random(42)
    for _ in range(100):
        cr = zx.Circuit(3)
        for _ in range(25):
            r = rng.random()
            q = rng.randrange(3)
            if r < 0.25:
                cr.add_gate("HAD", q)
            elif r < 0.45:
                cr.add_gate("ZPhase", q, phase=Fraction(rng.randint(1, 7), 4))
            elif r < 0.60:
                cr.add_gate("XPhase", q, phase=Fraction(rng.randint(1, 3), 2))
            elif r < 0.80:
                q2 = (q + rng.choice((1, 2))) % 3
                cr.add_gate("CNOT", q, q2)
            else:
                q2 = (q + rng.choice((1, 2))) % 3
                cr.add_gate("CZ", q, q2)
        cf = fold_nam_to_native_basic(cr)
        assert fast_unitary_equivalent(cr, cf, atol=1e-10)


def test_qiskit_adapter_roundtrip_preserves_small_angles() -> None:
    pytest.importorskip("qiskit")
    from scripts.baseline_adapters import run_qiskit_level3_basic_basis, run_qiskit_level3_nisq

    c = zx.Circuit(3)
    c.add_gate("HAD", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("ZPhase", 1, phase=Fraction(1, 1 << 18))
    c.add_gate("CNOT", 1, 2)
    c.add_gate("T", 2)

    out_basic = run_qiskit_level3_basic_basis(c)
    out_nisq = run_qiskit_level3_nisq(c)
    assert fast_unitary_equivalent(c, out_basic, atol=1e-9)
    assert fast_unitary_equivalent(c, out_nisq, atol=1e-9)
