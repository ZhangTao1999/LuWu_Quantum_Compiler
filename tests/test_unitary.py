"""Unit tests for the LuWu unitary compiler (G0..G33), D(G, P) == 0 certifier, and exact equivalence."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import pyzx as zx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.scaling_generators import (
    build_approx_qft,
    build_cuccaro_adder,
    build_mod5_4,
    build_pauli_trotter,
    build_tof_n,
)
from luwu import (
    HAS_NATIVE_BACKEND,
    UNITARY_GENERATIONS,
    analyze_circuit,
    compile_unitary,
    evaluate_circuit_likeness,
    fast_unitary_equivalent,
    readout_circuit,
)


def test_generation_registry_matches_paper():
    assert set(UNITARY_GENERATIONS.keys()) == set(range(34))
    assert UNITARY_GENERATIONS[0]["tag"] == "G0"
    assert UNITARY_GENERATIONS[33]["tag"] == "G33"
    assert "LuWu" in UNITARY_GENERATIONS[33]["short"]


@pytest.mark.parametrize(
    "name,builder",
    [
        ("mod5_4", build_mod5_4),
        ("tof_3", lambda: build_tof_n(3)),
        ("cuccaro_2", lambda: build_cuccaro_adder(2)),
        ("pauli_trotter_6q", lambda: build_pauli_trotter(6, steps=1)),
        ("approx_qft_5q", lambda: build_approx_qft(5)),
    ],
)
def test_compile_unitary_exact_and_certified(name, builder):
    circ = builder()
    res = compile_unitary(circ, gen=33)
    assert res["verified"] is True, f"D=0 certification failed on {name}: {res.get('error')}"
    assert res["replay_ok"] is True
    assert res["gen"] == 33
    assert res["gen_tag"] == ("G33" if HAS_NATIVE_BACKEND else "python_fallback")
    out_c = res["circuit"]
    assert isinstance(out_c, zx.Circuit)
    assert out_c.qubits == circ.qubits

    # Independent D(G, P) == 0 check on the compiled circuit graph
    rep = evaluate_circuit_likeness(out_c.to_graph())
    assert rep.is_circuit_like
    assert rep.distance == 0.0
    rc, rrep = readout_circuit(out_c.to_graph())
    assert rc is not None and rrep.is_circuit_like

    # Exact dense unitary equivalence up to global phase
    assert fast_unitary_equivalent(circ, out_c), f"Unitary mismatch on {name}"

    # Metrics should not regress on T count
    s0 = analyze_circuit(circ)
    s1 = analyze_circuit(out_c)
    assert s1.basic_t_count <= s0.basic_t_count


def test_compile_unitary_from_qasm_string():
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
h q[2];
cx q[1],q[2];
tdg q[2];
cx q[0],q[2];
t q[2];
cx q[1],q[2];
tdg q[2];
cx q[0],q[2];
t q[1];
t q[2];
h q[2];
cx q[0],q[1];
t q[0];
tdg q[1];
cx q[0],q[1];
"""
    res = compile_unitary(qasm, gen=33)
    assert res["verified"] is True
    assert fast_unitary_equivalent(zx.Circuit.from_qasm(qasm).to_basic_gates(), res["circuit"])


def test_compile_unitary_invalid_gen_rejected():
    circ = build_mod5_4()
    with pytest.raises(ValueError):
        compile_unitary(circ, gen=34)
    with pytest.raises(ValueError):
        compile_unitary(circ, gen=-1)


def test_medium_circuit_d0_certification():
    circ = build_cuccaro_adder(16)  # 34 qubits
    res = compile_unitary(circ, gen=33)
    assert res["verified"] is True
    assert res["stats"].basic_t_count < res["init_stats"].basic_t_count
    if HAS_NATIVE_BACKEND:
        assert res["backend"] == "cpp11_native"
